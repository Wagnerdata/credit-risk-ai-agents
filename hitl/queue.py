"""
Redis-backed HITL queue.

Two data structures per case:
- credit-risk:hitl:pending           — sorted set (score = created_at epoch)
- credit-risk:hitl:case:<thread_id>  — hash with the full interrupt payload

Why sorted set: lets the UI page through pending cases ordered by oldest first
(SLA-friendly) without scanning hashes.

The LangGraph Redis checkpointer holds the *graph state*. This queue is a
separate, UI-facing index of "what is waiting for a human" — without it the
UI would have to scan every thread to find paused ones.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Any, Optional

import redis

REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
PENDING_KEY = "credit-risk:hitl:pending"
CASE_KEY = "credit-risk:hitl:case:{thread_id}"


@dataclass
class PendingCase:
    thread_id: str
    company_id: int
    pd_score: float
    risk_band: str
    escalation_reason: Optional[str]
    payload: dict          # full interrupt payload (assessment, ratios, etc.)
    enqueued_at: float     # epoch seconds

    def age_seconds(self) -> float:
        return time.time() - self.enqueued_at


class HITLQueue:
    def __init__(self, url: str = REDIS_URL):
        self._r = redis.from_url(url, decode_responses=True)

    # ── writes ────────────────────────────────────────────────────────────
    def enqueue(self, thread_id: str, interrupt_payload: dict) -> PendingCase:
        case = PendingCase(
            thread_id=thread_id,
            company_id=int(interrupt_payload["company_id"]),
            pd_score=float(interrupt_payload["pd_score"]),
            risk_band=str(interrupt_payload["risk_band"]),
            escalation_reason=interrupt_payload.get("escalation_reason"),
            payload=interrupt_payload,
            enqueued_at=time.time(),
        )
        pipe = self._r.pipeline()
        pipe.zadd(PENDING_KEY, {thread_id: case.enqueued_at})
        pipe.set(CASE_KEY.format(thread_id=thread_id), json.dumps(asdict(case)))
        pipe.execute()
        return case

    def remove(self, thread_id: str) -> None:
        pipe = self._r.pipeline()
        pipe.zrem(PENDING_KEY, thread_id)
        pipe.delete(CASE_KEY.format(thread_id=thread_id))
        pipe.execute()

    # ── reads ─────────────────────────────────────────────────────────────
    def list_pending(self, limit: int = 50) -> list[PendingCase]:
        ids = self._r.zrange(PENDING_KEY, 0, limit - 1)
        if not ids:
            return []
        raws = self._r.mget(CASE_KEY.format(thread_id=tid) for tid in ids)
        cases = []
        for raw in raws:
            if raw is None:
                continue
            d = json.loads(raw)
            cases.append(PendingCase(**d))
        return cases

    def get(self, thread_id: str) -> Optional[PendingCase]:
        raw = self._r.get(CASE_KEY.format(thread_id=thread_id))
        if raw is None:
            return None
        return PendingCase(**json.loads(raw))

    def count(self) -> int:
        return int(self._r.zcard(PENDING_KEY))
