"""
Cost & token accounting from LangSmith runs.

Reads `usage_metadata` off each top-level run (and its children), prices it
with the env-configured rates, persists a daily aggregate in Redis (TTL 30d),
and exposes simple projections for the Economics dashboard tab.

Why we do the math here instead of using a third-party cost-tracker:
- LangSmith already collects token counts on every wrapped Anthropic call.
- Prices change quarterly and are model-dependent → keep them as env vars.
- A fintech CTO wants to see the calculation, not a black-box vendor number.

Pricing defaults are Claude Sonnet 4 (USD per 1M tokens). Override per model
via .env (ANTHROPIC_PRICE_INPUT / _OUTPUT / _CACHE_READ / _CACHE_WRITE).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

import redis

from eval.langsmith_metrics import _client, LANGSMITH_PROJECT  # reuse shared client

REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")

# USD per 1M tokens — claude-sonnet-4 defaults
PRICE_INPUT = float(os.getenv("ANTHROPIC_PRICE_INPUT", "3.00"))
PRICE_OUTPUT = float(os.getenv("ANTHROPIC_PRICE_OUTPUT", "15.00"))
PRICE_CACHE_WRITE = float(os.getenv("ANTHROPIC_PRICE_CACHE_WRITE", "3.75"))
PRICE_CACHE_READ = float(os.getenv("ANTHROPIC_PRICE_CACHE_READ", "0.30"))

COST_ALERT_PER_RUN = float(os.getenv("COST_ALERT_PER_RUN", "0.05"))

DAILY_KEY = "credit-risk:economics:daily:{date}"
DAILY_TTL = 60 * 60 * 24 * 30  # 30 days


# ── Token / cost extraction ───────────────────────────────────────────────
@dataclass
class TokenBreakdown:
    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0

    def total(self) -> int:
        return self.input + self.output + self.cache_read + self.cache_write

    @classmethod
    def from_usage(cls, usage: dict) -> "TokenBreakdown":
        """
        Anthropic usage shape via LangSmith wrap_anthropic:
        - input_tokens, output_tokens
        - cache_creation_input_tokens, cache_read_input_tokens
        """
        if not usage:
            return cls()
        return cls(
            input=int(usage.get("input_tokens", 0) or 0),
            output=int(usage.get("output_tokens", 0) or 0),
            cache_read=int(usage.get("cache_read_input_tokens", 0) or 0),
            cache_write=int(usage.get("cache_creation_input_tokens", 0) or 0),
        )


def price(tb: TokenBreakdown) -> float:
    return (
        tb.input * PRICE_INPUT / 1_000_000
        + tb.output * PRICE_OUTPUT / 1_000_000
        + tb.cache_read * PRICE_CACHE_READ / 1_000_000
        + tb.cache_write * PRICE_CACHE_WRITE / 1_000_000
    )


@dataclass
class RunCost:
    run_id: str
    started_at: datetime
    node: str
    tokens: TokenBreakdown
    cost_usd: float

    def to_row(self) -> dict:
        return {
            "run_id": self.run_id[:8],
            "started_at": self.started_at,
            "node": self.node,
            "input": self.tokens.input,
            "output": self.tokens.output,
            "cache_read": self.tokens.cache_read,
            "cache_write": self.tokens.cache_write,
            "cost_usd": round(self.cost_usd, 6),
        }


def _walk_children(client, run, out: list[RunCost]) -> None:
    """Walk a run + its children, extracting token usage from each."""
    usage = getattr(run, "extra", None) or {}
    # Anthropic SDK puts usage on `extra.metadata.usage_metadata` after wrap_anthropic
    metadata = (usage.get("metadata") or {}) if isinstance(usage, dict) else {}
    usage_obj = metadata.get("usage_metadata") or (run.outputs or {}).get("usage") or {}
    if not usage_obj:
        # Some LangSmith versions surface usage on `total_tokens` only
        usage_obj = {
            "input_tokens": getattr(run, "prompt_tokens", 0) or 0,
            "output_tokens": getattr(run, "completion_tokens", 0) or 0,
        }
    tb = TokenBreakdown.from_usage(usage_obj)
    if tb.total() > 0:
        out.append(RunCost(
            run_id=str(run.id),
            started_at=run.start_time,
            node=run.name or "unknown",
            tokens=tb,
            cost_usd=price(tb),
        ))
    # Recurse children — only if the client supports it; cheap-fail if not
    try:
        for child in client.list_runs(parent_run_id=run.id):
            _walk_children(client, child, out)
    except Exception:
        pass


def recent_run_costs(since_hours: int = 168, limit: int = 200) -> list[RunCost]:
    """Pull recent runs and flatten cost contributions per node."""
    client = _client()
    if client is None:
        return []
    start = datetime.now(timezone.utc) - timedelta(hours=since_hours)
    try:
        runs = client.list_runs(
            project_name=LANGSMITH_PROJECT,
            start_time=start,
            execution_order=1,
            limit=limit,
        )
    except Exception:
        return []

    costs: list[RunCost] = []
    for r in runs:
        _walk_children(client, r, costs)
    return costs


# ── Persistence (Redis daily aggregates) ──────────────────────────────────
@dataclass
class DailyAggregate:
    date: str  # YYYY-MM-DD
    runs: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0

    def to_dict(self) -> dict:
        return {
            "date": self.date,
            "runs": self.runs,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "cost_usd": round(self.cost_usd, 6),
        }


def persist_daily(costs: list[RunCost], r: Optional[redis.Redis] = None) -> dict[str, DailyAggregate]:
    r = r or redis.from_url(REDIS_URL, decode_responses=True)
    agg: dict[str, DailyAggregate] = {}
    seen_runs: dict[str, set[str]] = {}
    for c in costs:
        day = c.started_at.strftime("%Y-%m-%d")
        a = agg.setdefault(day, DailyAggregate(date=day))
        seen_runs.setdefault(day, set()).add(c.run_id)
        a.input_tokens += c.tokens.input
        a.output_tokens += c.tokens.output
        a.cache_read_tokens += c.tokens.cache_read
        a.cache_write_tokens += c.tokens.cache_write
        a.cost_usd += c.cost_usd
    for day, a in agg.items():
        a.runs = len(seen_runs[day])
        r.setex(DAILY_KEY.format(date=day), DAILY_TTL, json.dumps(a.to_dict()))
    return agg


def load_history(days: int = 30, r: Optional[redis.Redis] = None) -> list[DailyAggregate]:
    r = r or redis.from_url(REDIS_URL, decode_responses=True)
    today = datetime.now(timezone.utc).date()
    out: list[DailyAggregate] = []
    for i in range(days, -1, -1):
        d = (today - timedelta(days=i)).strftime("%Y-%m-%d")
        raw = r.get(DAILY_KEY.format(date=d))
        if raw:
            out.append(DailyAggregate(**json.loads(raw)))
        else:
            out.append(DailyAggregate(date=d))
    return out


# ── Projections ───────────────────────────────────────────────────────────
def monthly_projection(history: list[DailyAggregate]) -> dict:
    """Average last 7 days, extrapolate to 30."""
    recent = [d for d in history if d.runs > 0][-7:]
    if not recent:
        return {"runs": 0, "cost_usd": 0.0, "based_on_days": 0}
    avg_runs = sum(d.runs for d in recent) / len(recent)
    avg_cost = sum(d.cost_usd for d in recent) / len(recent)
    return {
        "runs": round(avg_runs * 30, 1),
        "cost_usd": round(avg_cost * 30, 4),
        "based_on_days": len(recent),
    }


def caching_savings(costs: list[RunCost]) -> dict:
    """
    Compute how much we saved vs. paying full input price on the cache_read tokens.
    Savings_per_token = PRICE_INPUT - PRICE_CACHE_READ.
    """
    total_cache_read = sum(c.tokens.cache_read for c in costs)
    saved_per_million = max(PRICE_INPUT - PRICE_CACHE_READ, 0)
    saved_usd = total_cache_read * saved_per_million / 1_000_000
    total_input_like = sum(c.tokens.input + c.tokens.cache_read for c in costs)
    cache_hit_rate = (total_cache_read / total_input_like) if total_input_like else 0.0
    return {
        "cache_read_tokens": total_cache_read,
        "saved_usd": round(saved_usd, 4),
        "cache_hit_rate": round(cache_hit_rate, 4),
    }
