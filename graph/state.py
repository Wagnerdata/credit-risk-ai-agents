"""
Typed state for the credit-risk LangGraph workflow.

Design decisions:
- TypedDict (CreditState) is used by LangGraph at runtime for incremental updates.
- Pydantic models (FinancialRatios, RiskAssessment, HumanDecision) are used for
  structured outputs from Claude tool-use and for HITL persistence — they give
  validation + JSON schema for free.
- `needs_human_review` is DERIVED in the decision node from pd_score + ratios.
  It is NOT an input. Storing it as input would let it drift out of sync with
  the underlying signals.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional, TypedDict

from pydantic import BaseModel, Field

HumanDecisionValue = Literal["approve", "reject", "request_more_info"]
RiskBand = Literal["A", "BBB", "BB", "B", "CCC"]
RiskLevel = Literal["low", "moderate", "high", "very_high"]


class FinancialRatios(BaseModel):
    """Subset of ratios the agent reasons about. Mirrors agentes.py logic."""
    ratio_liquidez: float
    ratio_apalancamiento: float
    margen_ebitda: float
    cobertura_intereses: float
    crecimiento_ingresos: Optional[float] = None


class RiskAssessment(BaseModel):
    """Structured output the orchestrator LLM must return (tool-use schema)."""
    risk_level: RiskLevel
    rationale: str = Field(..., description="2-3 sentence justification using actual ratio numbers")
    red_flags: list[str] = Field(default_factory=list)
    items_to_verify: list[str] = Field(default_factory=list, max_length=5)
    recommendation: Literal["approve", "reject", "escalate_human"]


class HumanDecision(BaseModel):
    """Audit record persisted in Redis on every HITL decision."""
    decision: HumanDecisionValue
    reviewer: str
    rationale: Optional[str] = None
    decided_at: datetime = Field(default_factory=datetime.utcnow)


class CreditState(TypedDict, total=False):
    """LangGraph state. `total=False` so partial updates work between nodes."""
    # Identity / tracing
    company_id: int
    run_id: str
    prompt_version: str
    created_at: str

    # Quantitative layer
    pd_score: float
    risk_band: RiskBand
    confidence: float

    # Financial layer
    financial_ratios: dict
    strengths: list[str]
    weaknesses: list[str]

    # Decision layer
    needs_human_review: bool
    escalation_reason: Optional[str]
    assessment: Optional[dict]  # serialized RiskAssessment

    # HITL
    human_decision: Optional[dict]  # serialized HumanDecision
    decision_at: Optional[str]

    # Final
    final_report: str
