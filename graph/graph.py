"""
StateGraph wiring + entry points for running and resuming assessments.

Checkpointer: Redis (production). The checkpoint persists state across the
HITL interrupt — without it the graph would forget the case between the
agent run and the human decision.
"""
from __future__ import annotations

import atexit
import contextlib
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from langgraph.graph import END, StateGraph
from langgraph.checkpoint.memory import MemorySaver

from graph.nodes import (
    decision_node,
    financial_node,
    hitl_node,
    quantitative_node,
    report_node,
    route_after_decision,
)
from graph.state import CreditState
from prompts import active_version

log = logging.getLogger("credit-risk.graph")

REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")

# Holds the RedisSaver context manager alive for the lifetime of the worker.
# Without this, `from_conn_string`'s generator could be GC'd and the Redis
# connection closed underneath us. Cleanly closed at interpreter shutdown.
_checkpointer_stack = contextlib.ExitStack()
atexit.register(_checkpointer_stack.close)


def _build_checkpointer():
    """
    Prefer Redis (durable across restarts + HITL pauses). Fall back to
    in-memory only when Redis is unavailable (dev shells, CI).

    The endpoint is sync (FastAPI threadpool) + `graph.invoke()`, so the
    SYNC `RedisSaver` is correct. AsyncRedisSaver would only apply with
    `async def` + `await graph.ainvoke(...)` — mixing async saver with
    sync invoke raises at runtime.

    `from_conn_string` returns a `_GeneratorContextManager` in
    langgraph-checkpoint-redis >= 0.0.5. Passing that directly to
    `graph.compile(checkpointer=...)` fails with
        TypeError: Invalid checkpointer provided. ... Received _GeneratorContextManager.
    We must enter the context to get the real `RedisSaver` instance. We
    register the context on a module-level ExitStack so the connection
    survives for the worker's lifetime and is cleanly closed at shutdown.
    """
    try:
        from langgraph.checkpoint.redis import RedisSaver
    except Exception:
        log.exception("Could not import RedisSaver — falling back to MemorySaver")
        return MemorySaver()

    try:
        result = RedisSaver.from_conn_string(REDIS_URL)
        if isinstance(result, contextlib.AbstractContextManager):
            saver = _checkpointer_stack.enter_context(result)
        else:
            # Older langgraph-checkpoint-redis returned the saver directly.
            saver = result
        if hasattr(saver, "setup"):
            saver.setup()
        log.info(
            "RedisSaver initialised against %s (type=%s)",
            REDIS_URL, type(saver).__name__,
        )
        return saver
    except Exception as e:
        log.exception(
            "RedisSaver init failed (%s: %s) — falling back to MemorySaver. "
            "HITL pauses will NOT survive restarts.",
            type(e).__name__, e,
        )
        return MemorySaver()


_graph_singleton = None


def build_graph():
    """Build (or return cached) compiled StateGraph."""
    global _graph_singleton
    if _graph_singleton is not None:
        return _graph_singleton

    g = StateGraph(CreditState)
    g.add_node("quantitative", quantitative_node)
    g.add_node("financial", financial_node)
    g.add_node("decision", decision_node)
    g.add_node("hitl", hitl_node)
    g.add_node("report", report_node)

    g.set_entry_point("quantitative")
    g.add_edge("quantitative", "financial")
    g.add_edge("financial", "decision")
    g.add_conditional_edges(
        "decision",
        route_after_decision,
        {"hitl": "hitl", "report": "report"},
    )
    g.add_edge("hitl", "report")
    g.add_edge("report", END)

    _graph_singleton = g.compile(checkpointer=_build_checkpointer())
    return _graph_singleton


# ── Public API ────────────────────────────────────────────────────────────
def run_assessment(company_id: int, thread_id: Optional[str] = None) -> dict[str, Any]:
    """
    Start a new assessment. Returns either the final report (state["final_report"])
    or, if the graph paused at HITL, an `interrupt` payload that the UI surfaces.

    The thread_id is the checkpoint key — same id is needed to resume after HITL.
    """
    graph = build_graph()
    thread_id = thread_id or f"company-{company_id}-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}

    initial: CreditState = {
        "company_id": company_id,
        "run_id": thread_id,
        "prompt_version": active_version(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    log.info("graph.invoke start thread_id=%s company_id=%s", thread_id, company_id)
    try:
        result = graph.invoke(initial, config=config)
    except Exception:
        log.exception(
            "graph.invoke crashed thread_id=%s company_id=%s",
            thread_id, company_id,
        )
        raise
    interrupts = _extract_interrupts(graph, config)
    log.info(
        "graph.invoke done thread_id=%s paused=%s",
        thread_id, bool(interrupts),
    )
    return {
        "thread_id": thread_id,
        "state": result,
        "paused": bool(interrupts),
        "interrupt": interrupts[0] if interrupts else None,
    }


def resume_with_decision(thread_id: str, decision: dict[str, Any]) -> dict[str, Any]:
    """
    Resume a paused graph with a HumanDecision dict.
    decision = {"decision": "approve"|"reject"|"request_more_info",
                "reviewer": "...", "rationale": "..."}
    """
    from langgraph.types import Command
    graph = build_graph()
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(Command(resume=decision), config=config)
    return {
        "thread_id": thread_id,
        "state": result,
        "paused": False,
        "interrupt": None,
    }


def _extract_interrupts(graph, config) -> list[dict]:
    """Read the latest checkpoint and return any pending interrupts."""
    try:
        snapshot = graph.get_state(config)
        return [
            (intr.value if hasattr(intr, "value") else intr)
            for intr in (snapshot.tasks[0].interrupts if snapshot.tasks else [])
        ]
    except Exception:
        log.exception("_extract_interrupts failed — returning []")
        return []
