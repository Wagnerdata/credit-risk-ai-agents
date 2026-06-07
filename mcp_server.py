"""
Credit Risk MCP Server.

Exposes the credit-risk decisioning stack as MCP tools so any MCP client
(Claude Desktop, Cursor IDE, Continue, etc.) can call them. The point:
the SAME backend you ship behind FastAPI for your web stack is also
callable from an agentic IDE — no extra wrappers.

Transports:
- stdio (default)         → for Claude Desktop / Cursor IDE config
- streamable-http (opt)   → MCP_TRANSPORT=http   for remote/container demos

Tools exposed:
- calcular_pd               quantitative-only PD prediction
- analizar_empresa          full LangGraph workflow incl. HITL routing
- obtener_caso_hitl         read pending human-review cases

Design decisions:
- All tools take a Pydantic input model and return a Pydantic output model.
  This gives clients structured tool definitions automatically (no manual
  JSON schemas).
- Rate-limited per tool with an in-process token bucket. The portfolio
  demo runs against a real Anthropic key — uncapped tool spam in an
  interview demo is embarrassing.
- The MCP server does NOT call Anthropic directly. It calls into the
  existing FastAPI + LangGraph code. One source of truth for business logic.
"""
from __future__ import annotations

import asyncio
import os
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Optional

import requests
from pydantic import BaseModel, Field

from mcp.server.fastmcp import FastMCP

# ── Config ────────────────────────────────────────────────────────────────
API_URL = os.getenv("API_URL", "http://localhost:8001")
RATE_LIMIT_PER_MIN = int(os.getenv("MCP_RATE_LIMIT_PER_MIN", "20"))
TRANSPORT = os.getenv("MCP_TRANSPORT", "stdio")  # stdio | streamable-http

# ── Rate limit (per-tool sliding window) ──────────────────────────────────
_buckets: dict[str, deque[float]] = defaultdict(deque)


def _check_rate(tool: str) -> Optional[str]:
    now = time.monotonic()
    window_start = now - 60.0
    bucket = _buckets[tool]
    while bucket and bucket[0] < window_start:
        bucket.popleft()
    if len(bucket) >= RATE_LIMIT_PER_MIN:
        retry_in = int(60 - (now - bucket[0]))
        return f"Rate limit exceeded for `{tool}`. Retry in ~{retry_in}s."
    bucket.append(now)
    return None


# ── Pydantic schemas (input + output) ─────────────────────────────────────
class CompanyInput(BaseModel):
    company_id: int = Field(..., ge=1, description="SME company identifier in the validation set")


class PDOutput(BaseModel):
    company_id: int
    pd_12m: float = Field(..., description="12-month probability of default")
    pd_12m_pct: str = Field(..., description="Human-readable percentage")
    risk_band: str = Field(..., description="Basel-III aligned band: A | BBB | BB | B | CCC")


class AssessmentOutput(BaseModel):
    company_id: int
    thread_id: str
    paused_for_human_review: bool
    risk_level: Optional[str] = None
    recommendation: Optional[str] = None
    rationale: Optional[str] = None
    red_flags: list[str] = Field(default_factory=list)
    items_to_verify: list[str] = Field(default_factory=list)
    escalation_reason: Optional[str] = None
    final_report: Optional[str] = None


class HITLCase(BaseModel):
    thread_id: str
    company_id: int
    pd_12m: float
    risk_band: str
    escalation_reason: Optional[str]
    age_seconds: float
    agent_recommendation: Optional[str] = None


class HITLOutput(BaseModel):
    pending_count: int
    cases: list[HITLCase]


# ── FastMCP server ────────────────────────────────────────────────────────
mcp = FastMCP(
    "credit-risk",
    instructions=(
        "Credit Risk AI tools. Use `calcular_pd` for a fast quantitative "
        "score, `analizar_empresa` to run the full agentic workflow with "
        "structured reasoning, and `obtener_caso_hitl` to inspect cases "
        "pending human review. All amounts are in EUR; the model targets "
        "Spanish SMEs."
    ),
)


@mcp.tool()
def calcular_pd(input: CompanyInput) -> PDOutput:
    """
    Run the Random Forest PD model for a single SME and return the
    12-month default probability + risk band.

    Use this when you need a fast quantitative signal without the
    LLM-generated rationale. Pairs well with downstream qualitative
    reasoning by the calling agent.
    """
    if (err := _check_rate("calcular_pd")):
        raise RuntimeError(err)
    r = requests.post(f"{API_URL}/calcular_pd", json={"id_empresa": input.company_id}, timeout=15)
    r.raise_for_status()
    data = r.json()
    return PDOutput(
        company_id=data["id_empresa"],
        pd_12m=data["pd_12m"],
        pd_12m_pct=f"{data['pd_12m']*100:.2f}%",
        risk_band=data["banda_score"],
    )


@mcp.tool()
def analizar_empresa(input: CompanyInput) -> AssessmentOutput:
    """
    Run the full LangGraph agentic workflow for a single SME:
    quantitative → financial ratios → LLM orchestrator → (HITL | report).

    Returns a structured RiskAssessment. If the case is flagged for human
    review (PD above threshold, contradictory ratios, or LLM-recommended
    escalation), `paused_for_human_review` is true and the case is enqueued
    to the HITL queue — the caller should NOT treat the recommendation as
    final in that case.
    """
    if (err := _check_rate("analizar_empresa")):
        raise RuntimeError(err)
    r = requests.post(
        f"{API_URL}/trigger_assessment",
        json={"id_empresa": input.company_id},
        timeout=120,
    )
    r.raise_for_status()
    payload = r.json()
    state = payload.get("state") or {}
    assessment = state.get("assessment") or {}

    return AssessmentOutput(
        company_id=input.company_id,
        thread_id=payload["thread_id"],
        paused_for_human_review=payload["paused"],
        risk_level=assessment.get("risk_level"),
        recommendation=assessment.get("recommendation"),
        rationale=assessment.get("rationale"),
        red_flags=assessment.get("red_flags", []) or [],
        items_to_verify=assessment.get("items_to_verify", []) or [],
        escalation_reason=state.get("escalation_reason"),
        final_report=state.get("final_report"),
    )


@mcp.tool()
def obtener_caso_hitl(limit: int = 10) -> HITLOutput:
    """
    Return SME cases currently pending human review, oldest first.
    Useful when you want to triage a queue or surface escalations to
    a human reviewer in an agentic workflow.
    """
    if (err := _check_rate("obtener_caso_hitl")):
        raise RuntimeError(err)
    r = requests.get(f"{API_URL}/hitl_pending", params={"limit": limit}, timeout=15)
    r.raise_for_status()
    raw = r.json()
    cases: list[HITLCase] = []
    now = time.time()
    for c in raw:
        payload = c.get("payload") or {}
        assessment = payload.get("assessment") or {}
        cases.append(HITLCase(
            thread_id=c["thread_id"],
            company_id=c["company_id"],
            pd_12m=c["pd_score"],
            risk_band=c["risk_band"],
            escalation_reason=c.get("escalation_reason"),
            age_seconds=max(0.0, now - c["enqueued_at"]),
            agent_recommendation=assessment.get("recommendation"),
        ))
    return HITLOutput(pending_count=len(cases), cases=cases)


# ── Resources (optional, helpful for context-aware clients) ───────────────
@mcp.resource("credit-risk://risk-bands")
def risk_bands_doc() -> str:
    """Risk band scale used by the model (Basel-III aligned)."""
    return (
        "Risk Band Scale (Basel-III aligned):\n"
        "  A    PD ≤ 0.50%      Investment grade — very low risk\n"
        "  BBB  PD 0.50%-1.50%  Investment grade — low risk\n"
        "  BB   PD 1.50%-3.00%  Speculative — medium risk\n"
        "  B    PD 3.00%-7.00%  Speculative — high risk\n"
        "  CCC  PD > 7.00%      Distressed — very high risk\n"
        "Cases with PD > 5% are routed to human review by default."
    )


# ── Entry point ───────────────────────────────────────────────────────────
def main() -> None:
    if TRANSPORT == "http" or TRANSPORT == "streamable-http":
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
