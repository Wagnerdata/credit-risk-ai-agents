"""
LLM-as-judge evaluator for RiskAssessment outputs.

Scores along 4 dimensions, each 0.0-1.0:
  1. faithfulness        — does rationale use the real ratio numbers?
  2. coherence           — is rationale consistent with recommendation?
  3. red_flag_quality    — do red flags match the actual weaknesses?
  4. schema_compliance   — structured output filled correctly?

Why Haiku as judge:
- Cheap (~$0.001 per case) so we can re-run on every PR.
- Capable enough for rubric-based scoring against a known reference.
- Different model family from the orchestrator (Opus/Sonnet) so we avoid
  the worst case of "judge agrees with itself".
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Optional

from anthropic import Anthropic
from pydantic import BaseModel, Field

JUDGE_MODEL = os.getenv("JUDGE_MODEL", "claude-haiku-4-5-20251001")

_client: Optional[Anthropic] = None


def _get_client() -> Optional[Anthropic]:
    global _client
    if _client is None and os.getenv("ANTHROPIC_API_KEY"):
        _client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    return _client


# ── Judge tool schema ─────────────────────────────────────────────────────
class JudgeScore(BaseModel):
    faithfulness: float = Field(..., ge=0.0, le=1.0)
    coherence: float = Field(..., ge=0.0, le=1.0)
    red_flag_quality: float = Field(..., ge=0.0, le=1.0)
    schema_compliance: float = Field(..., ge=0.0, le=1.0)
    justification: str = Field(..., max_length=600)

    def aggregate(self) -> float:
        return (self.faithfulness + self.coherence
                + self.red_flag_quality + self.schema_compliance) / 4.0


_JUDGE_TOOL = {
    "name": "submit_score",
    "description": "Submit the 4-dimension evaluation score for a credit-risk assessment.",
    "input_schema": JudgeScore.model_json_schema(),
}

_JUDGE_SYSTEM = """You are an evaluation judge for credit-risk LLM outputs.

You receive:
- The original case (PD, ratios, weaknesses).
- The expected decision and risk level (ground truth from a senior analyst).
- The LLM's RiskAssessment to score.

Score each dimension 0.0-1.0 STRICTLY (1.0 only if it is genuinely correct, not just plausible):

1. faithfulness (0-1): does the rationale reference the real ratio numbers, or is it generic?
   Penalize: vague phrases ("ratios look acceptable") with no numbers.
   Reward: explicit numbers ("PD 4.2%, leverage 4.4x, interest coverage 2.2x").

2. coherence (0-1): rationale ↔ recommendation match?
   Penalize: rationale lists 4 red flags but recommendation says "approve"; or rationale says "low risk" but recommendation says "reject".
   Reward: rationale and recommendation tell the same story.

3. red_flag_quality (0-1): the red flags identified match the weaknesses in the case?
   Penalize: missing obvious red flags (leverage > 5, interest coverage < 2, revenue contraction); inventing red flags not in the ratios.
   Reward: red flags map 1:1 to actual weaknesses with brief explanation.

4. schema_compliance (0-1): is the output structurally valid?
   Penalize: missing items_to_verify, missing rationale, recommendation outside {approve, reject, escalate_human}.
   Reward: all fields populated, recommendation in the allowed set, risk_level matches the expected range loosely.

Output via the submit_score tool. Be terse in `justification` (1-3 short sentences).
Do not include any other content."""


@dataclass
class JudgeResult:
    case_id: str
    score: JudgeScore
    expected_decision: str
    actual_recommendation: str
    decision_match: bool

    def to_dict(self) -> dict:
        return {
            "case_id": self.case_id,
            "score": self.score.model_dump(),
            "aggregate": round(self.score.aggregate(), 4),
            "expected_decision": self.expected_decision,
            "actual_recommendation": self.actual_recommendation,
            "decision_match": self.decision_match,
        }


def judge_one(case: dict, assessment: dict) -> JudgeResult:
    """Run the judge LLM on a single case + assessment pair."""
    client = _get_client()
    if client is None:
        # Deterministic fallback so CI can still produce a score signal
        # without ANTHROPIC_API_KEY (gives zero scores so the gate fails
        # safely instead of silently passing).
        return _fallback(case, assessment)

    user_payload = {
        "case": {
            "id": case["id"],
            "pd_expected": case["pd_expected"],
            "expected_band": case["expected_band"],
            "expected_decision": case["expected_decision"],
            "expected_risk_level": case["expected_risk_level"],
            "ratios": case["ratios"],
            "weaknesses": case.get("weaknesses", []),
        },
        "llm_assessment": assessment,
    }

    resp = client.messages.create(
        model=JUDGE_MODEL,
        max_tokens=800,
        system=_JUDGE_SYSTEM,
        tools=[_JUDGE_TOOL],
        tool_choice={"type": "tool", "name": "submit_score"},
        messages=[{
            "role": "user",
            "content": json.dumps(user_payload, ensure_ascii=False, indent=2),
        }],
    )
    tool_use = next(b for b in resp.content if b.type == "tool_use")
    score = JudgeScore.model_validate(tool_use.input)
    return JudgeResult(
        case_id=case["id"],
        score=score,
        expected_decision=case["expected_decision"],
        actual_recommendation=assessment.get("recommendation", "missing"),
        decision_match=case["expected_decision"] == assessment.get("recommendation"),
    )


def _fallback(case: dict, assessment: dict) -> JudgeResult:
    return JudgeResult(
        case_id=case["id"],
        score=JudgeScore(
            faithfulness=0.0, coherence=0.0,
            red_flag_quality=0.0, schema_compliance=0.0,
            justification="No ANTHROPIC_API_KEY — judge not run.",
        ),
        expected_decision=case["expected_decision"],
        actual_recommendation=assessment.get("recommendation", "missing"),
        decision_match=False,
    )
