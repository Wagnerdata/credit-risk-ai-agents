"""
LangSmith client wrapper — read-only metrics for the Evals tab.

Why a thin wrapper instead of using the SDK directly in the UI:
- Centralizes auth, project name, error handling.
- Lets the UI degrade gracefully when LANGSMITH_API_KEY is missing
  (returns [] instead of crashing).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "credit-risk-v2")
EVAL_DATASET = os.getenv("LANGSMITH_EVAL_DATASET", "credit-risk-golden")


@dataclass
class RunSummary:
    run_id: str
    name: str
    started_at: datetime
    latency_ms: float
    total_tokens: Optional[int]
    total_cost: Optional[float]
    status: str
    inputs: dict
    outputs: dict
    error: Optional[str]


def _client():
    if not os.getenv("LANGSMITH_API_KEY"):
        return None
    try:
        from langsmith import Client
        return Client()
    except Exception:
        return None


def recent_runs(limit: int = 50, since_hours: int = 168) -> list[RunSummary]:
    client = _client()
    if client is None:
        return []
    start = datetime.now(timezone.utc) - timedelta(hours=since_hours)
    try:
        runs = client.list_runs(
            project_name=LANGSMITH_PROJECT,
            start_time=start,
            execution_order=1,  # top-level traces only
            limit=limit,
        )
    except Exception:
        return []

    out: list[RunSummary] = []
    for r in runs:
        latency = 0.0
        if r.end_time and r.start_time:
            latency = (r.end_time - r.start_time).total_seconds() * 1000
        out.append(RunSummary(
            run_id=str(r.id),
            name=r.name or "graph",
            started_at=r.start_time,
            latency_ms=latency,
            total_tokens=getattr(r, "total_tokens", None),
            total_cost=getattr(r, "total_cost", None),
            status=r.status or "unknown",
            inputs=dict(r.inputs or {}),
            outputs=dict(r.outputs or {}),
            error=r.error,
        ))
    return out


def run_summary(run_id: str) -> Optional[RunSummary]:
    client = _client()
    if client is None:
        return None
    try:
        r = client.read_run(run_id)
    except Exception:
        return None
    latency = 0.0
    if r.end_time and r.start_time:
        latency = (r.end_time - r.start_time).total_seconds() * 1000
    return RunSummary(
        run_id=str(r.id),
        name=r.name or "graph",
        started_at=r.start_time,
        latency_ms=latency,
        total_tokens=getattr(r, "total_tokens", None),
        total_cost=getattr(r, "total_cost", None),
        status=r.status or "unknown",
        inputs=dict(r.inputs or {}),
        outputs=dict(r.outputs or {}),
        error=r.error,
    )


def add_to_dataset(run_id: str, dataset_name: str = EVAL_DATASET) -> bool:
    """Promote a production run into the golden eval dataset."""
    client = _client()
    if client is None:
        return False
    try:
        try:
            client.read_dataset(dataset_name=dataset_name)
        except Exception:
            client.create_dataset(dataset_name=dataset_name)
        run = client.read_run(run_id)
        client.create_example(
            inputs=dict(run.inputs or {}),
            outputs=dict(run.outputs or {}),
            dataset_name=dataset_name,
        )
        return True
    except Exception:
        return False
