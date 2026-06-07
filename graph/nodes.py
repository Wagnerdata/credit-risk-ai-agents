"""
LangGraph nodes for the credit-risk workflow.

Flow:
    quantitative ──► financial ──► decision ──► (hitl | report) ──► END

Each node is a pure function `state -> state-delta`. Nodes never read globals
except for the configured Anthropic client and the data files baked into the
container.

Design decisions:
- The orchestrator node uses Anthropic tool-use to force a structured
  RiskAssessment output. We do NOT parse free text. This is what makes the
  output evaluable and auditable.
- HITL node calls `interrupt()`. LangGraph pauses the run and persists the
  checkpoint to Redis. Resume is triggered by the Streamlit UI via the
  /resume_assessment endpoint.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import requests
from anthropic import Anthropic
from langgraph.types import interrupt

from graph.state import CreditState, FinancialRatios, RiskAssessment
from prompts import get_prompt

# ── Config ────────────────────────────────────────────────────────────────
API_BASE = os.getenv("API_URL", "http://localhost:8001")
DATA_DIR = os.getenv("DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "datos"))
HITL_PD_THRESHOLD = float(os.getenv("HITL_PD_THRESHOLD", "0.05"))
MODEL_NAME = os.getenv("ANTHROPIC_MODEL", "claude-opus-4-7")

def _build_anthropic():
    """
    Wrap Anthropic client with LangSmith so token usage + costs land in traces.
    Falls back to bare client if LangSmith is not configured.
    Without the wrapper, the Economics dashboard sees zero tokens for graph runs.
    """
    if not os.getenv("ANTHROPIC_API_KEY"):
        return None
    client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    try:
        from langsmith.wrappers import wrap_anthropic
        return wrap_anthropic(client)
    except Exception:
        return client


_anthropic = _build_anthropic()

try:
    _financials = pd.read_csv(os.path.join(DATA_DIR, "estados_financieros_validacion.csv"))
except FileNotFoundError:
    _financials = pd.DataFrame()


# ── Node 1: quantitative ──────────────────────────────────────────────────
def quantitative_node(state: CreditState) -> dict[str, Any]:
    """Call the FastAPI PD model. Side-effect-free w.r.t. state."""
    cid = state["company_id"]
    resp = requests.post(f"{API_BASE}/calcular_pd", json={"id_empresa": cid}, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    return {
        "pd_score": float(data["pd_12m"]),
        "risk_band": data["banda_score"],
        "confidence": 1.0,  # placeholder; could come from RF proba std across trees
    }


# ── Node 2: financial ratios ──────────────────────────────────────────────
def financial_node(state: CreditState) -> dict[str, Any]:
    cid = state["company_id"]
    df = _financials[_financials["id_empresa"] == cid].sort_values("ano")
    if df.empty:
        return {"financial_ratios": {}, "strengths": [], "weaknesses": ["No financial data available"]}

    last = df.iloc[-1]
    current_assets = last["caja"] + last["cuentas_cobrar"] + last["inventario"]
    current_liab = last["cuentas_pagar"] + 1e-6
    ratios = FinancialRatios(
        ratio_liquidez=current_assets / current_liab,
        ratio_apalancamiento=last["pasivos_totales"] / (last["patrimonio"] + 1e-6),
        margen_ebitda=last["ebitda"] / (last["ingresos"] + 1e-6),
        cobertura_intereses=last["ebitda"] / (last["gastos_intereses"] + 1e-6),
        crecimiento_ingresos=(
            df.iloc[-1]["ingresos"] / (df.iloc[-2]["ingresos"] + 1e-6) - 1
            if len(df) >= 2 else None
        ),
    )

    strengths, weaknesses = [], []
    if ratios.ratio_liquidez >= 1.2: strengths.append("Buena liquidez de corto plazo")
    else: weaknesses.append("Liquidez ajustada")
    if ratios.ratio_apalancamiento <= 3: strengths.append("Apalancamiento razonable")
    else: weaknesses.append("Apalancamiento elevado")
    if ratios.margen_ebitda > 0.10: strengths.append("Margen operativo saludable")
    else: weaknesses.append("Margen operativo reducido")
    if ratios.cobertura_intereses > 3: strengths.append("Buena cobertura de intereses")
    else: weaknesses.append("Cobertura de intereses limitada")

    return {
        "financial_ratios": ratios.model_dump(),
        "strengths": strengths,
        "weaknesses": weaknesses,
    }


# ── Node 3: decision (orchestrator LLM with tool-use) ─────────────────────
_ASSESSMENT_TOOL = {
    "name": "submit_risk_assessment",
    "description": "Submit the structured credit risk assessment for the committee.",
    "input_schema": RiskAssessment.model_json_schema(),
}


def decision_node(state: CreditState) -> dict[str, Any]:
    """
    Calls Claude with the orchestrator prompt + tool-use to force a
    structured RiskAssessment. Then computes needs_human_review from
    multiple signals (PD threshold OR red flags OR explicit escalate rec).
    """
    prompt = get_prompt(state.get("prompt_version"))
    pd_score = state["pd_score"]
    band = state["risk_band"]
    ratios = state.get("financial_ratios", {})
    strengths = state.get("strengths", [])
    weaknesses = state.get("weaknesses", [])

    user_msg = (
        f"company_id: {state['company_id']}\n"
        f"pd_12m: {pd_score:.4f}\n"
        f"risk_band: {band}\n"
        f"ratios: {ratios}\n"
        f"strengths: {strengths}\n"
        f"weaknesses: {weaknesses}\n\n"
        "Llama a submit_risk_assessment con tu evaluación."
    )

    if _anthropic is None:
        # Fallback deterministic assessment when no API key — keeps the graph runnable in CI.
        assessment = RiskAssessment(
            risk_level="high" if pd_score > 0.05 else "moderate" if pd_score > 0.015 else "low",
            rationale=f"PD={pd_score:.4f}, banda={band}. Fallback (sin LLM).",
            red_flags=weaknesses,
            items_to_verify=["Validar estados financieros más recientes"],
            recommendation="escalate_human" if pd_score > 0.05 else "approve",
        )
    else:
        # Prompt caching on the system block — the orchestrator prompt is
        # static across runs, so cache it. Effective once the prompt body
        # crosses the 1024-token minimum for Sonnet/Opus (cache_read price
        # is ~10% of input). The cache_control on the system content block
        # is the canonical Anthropic pattern.
        response = _anthropic.messages.create(
            model=MODEL_NAME,
            max_tokens=1024,
            system=[{
                "type": "text",
                "text": prompt.body,
                "cache_control": {"type": "ephemeral"},
            }],
            tools=[_ASSESSMENT_TOOL],
            tool_choice={"type": "tool", "name": "submit_risk_assessment"},
            messages=[{"role": "user", "content": user_msg}],
        )
        tool_use = next(b for b in response.content if b.type == "tool_use")
        assessment = RiskAssessment.model_validate(tool_use.input)

    needs_review = (
        pd_score > HITL_PD_THRESHOLD
        or assessment.recommendation == "escalate_human"
        or len(assessment.red_flags) >= 3
    )
    reason = (
        f"PD {pd_score:.2%} > umbral {HITL_PD_THRESHOLD:.2%}" if pd_score > HITL_PD_THRESHOLD
        else f"{len(assessment.red_flags)} red flags" if len(assessment.red_flags) >= 3
        else "agente recomienda escalada" if assessment.recommendation == "escalate_human"
        else None
    )

    return {
        "assessment": assessment.model_dump(),
        "needs_human_review": needs_review,
        "escalation_reason": reason,
    }


# ── Node 4: HITL (interrupt) ──────────────────────────────────────────────
def hitl_node(state: CreditState) -> dict[str, Any]:
    """
    Pause the graph. The Streamlit UI reads this interrupt via the Redis
    checkpoint, surfaces the case, and resumes with a HumanDecision dict.
    """
    decision = interrupt({
        "kind": "credit_review",
        "company_id": state["company_id"],
        "pd_score": state["pd_score"],
        "risk_band": state["risk_band"],
        "escalation_reason": state.get("escalation_reason"),
        "assessment": state.get("assessment"),
        "ratios": state.get("financial_ratios", {}),
        "strengths": state.get("strengths", []),
        "weaknesses": state.get("weaknesses", []),
    })
    return {
        "human_decision": decision,
        "decision_at": datetime.now(timezone.utc).isoformat(),
    }


# ── Node 5: report ────────────────────────────────────────────────────────
def report_node(state: CreditState) -> dict[str, Any]:
    assessment = state.get("assessment", {})
    human = state.get("human_decision")
    pd_score = state["pd_score"]
    band = state["risk_band"]

    lines = [
        f"## Informe ejecutivo — empresa {state['company_id']}",
        f"- **PD 12m**: {pd_score:.2%}  |  **Banda**: {band}",
        f"- **Nivel de riesgo**: {assessment.get('risk_level', 'n/a')}",
        f"- **Recomendación del agente**: {assessment.get('recommendation', 'n/a')}",
    ]
    if human:
        lines.append(f"- **Decisión humana**: {human.get('decision')} (revisor: {human.get('reviewer')})")
    lines.append("\n**Diagnóstico**:")
    lines.append(assessment.get("rationale", ""))
    if assessment.get("red_flags"):
        lines.append("\n**Red flags**:")
        lines += [f"- {rf}" for rf in assessment["red_flags"]]
    if assessment.get("items_to_verify"):
        lines.append("\n**Verificaciones pendientes**:")
        lines += [f"- {it}" for it in assessment["items_to_verify"]]

    return {"final_report": "\n".join(lines)}


# ── Conditional edge ──────────────────────────────────────────────────────
def route_after_decision(state: CreditState) -> str:
    return "hitl" if state.get("needs_human_review") else "report"
