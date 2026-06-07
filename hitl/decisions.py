"""
Decision audit log — immutable record of every HITL decision.

Why a separate log:
- The LangGraph checkpoint stores the *current* state. If a case is reviewed
  and later re-opened the original decision can be lost.
- Regulator-grade audit requires an append-only trail: who decided, when, why,
  what was the prompt version, what was the agent's recommendation.
- This log is what feeds Section 2 (Evals) "agent-human concordance" metric.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

import redis

REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
LOG_KEY = "credit-risk:hitl:decisions"          # list (LPUSH for newest-first)
BY_THREAD_KEY = "credit-risk:hitl:decision_by:{thread_id}"


@dataclass
class DecisionRecord:
    thread_id: str
    company_id: int
    decision: str                       # approve | reject | request_more_info
    reviewer: str
    rationale: Optional[str]
    agent_recommendation: Optional[str]
    pd_score: float
    risk_band: str
    prompt_version: str
    decided_at: float = field(default_factory=time.time)

    def agreed_with_agent(self) -> Optional[bool]:
        """True when human approved an agent-approve or rejected an agent-reject."""
        if not self.agent_recommendation:
            return None
        agent = self.agent_recommendation
        if agent == "approve" and self.decision == "approve": return True
        if agent == "reject"  and self.decision == "reject":  return True
        if agent == "escalate_human": return None     # agent deferred — no signal
        return False


class DecisionLog:
    def __init__(self, url: str = REDIS_URL):
        self._r = redis.from_url(url, decode_responses=True)

    def record(self, rec: DecisionRecord) -> None:
        raw = json.dumps(asdict(rec))
        pipe = self._r.pipeline()
        pipe.lpush(LOG_KEY, raw)
        pipe.set(BY_THREAD_KEY.format(thread_id=rec.thread_id), raw)
        pipe.execute()

    def recent(self, limit: int = 100) -> list[DecisionRecord]:
        raws = self._r.lrange(LOG_KEY, 0, limit - 1)
        return [DecisionRecord(**json.loads(r)) for r in raws]

    def get(self, thread_id: str) -> Optional[DecisionRecord]:
        raw = self._r.get(BY_THREAD_KEY.format(thread_id=thread_id))
        return DecisionRecord(**json.loads(raw)) if raw else None

    def concordance_rate(self, limit: int = 200) -> Optional[float]:
        """Fraction of decisions where human agreed with agent (excluding escalates)."""
        records = self.recent(limit=limit)
        signals = [r.agreed_with_agent() for r in records]
        valid = [s for s in signals if s is not None]
        if not valid:
            return None
        return sum(valid) / len(valid)
