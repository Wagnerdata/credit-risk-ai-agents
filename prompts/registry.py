"""
Prompt registry — single source of truth for the orchestrator system prompt.

Design decisions:
- Prompts live as .md files in this folder AND (optionally) in LangSmith Prompt Hub.
- Local .md is the canonical, auditable version that ships with the container.
  LangSmith Hub is the hot-swap layer for A/B testing without redeploying.
- Active version is selected by env var PROMPT_VERSION (default: latest local).
- No UI editing. Changes go through git PR + CI eval gate.
  This is what makes the registry "regulator-grade": every prompt change is
  reviewable in git history and tied to an eval run.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

PROMPTS_DIR = Path(__file__).parent
LANGSMITH_PROMPT_NAME = os.getenv("LANGSMITH_PROMPT_NAME", "credit-risk-orchestrator")


@dataclass(frozen=True)
class Prompt:
    version: str
    body: str
    source: str  # "local" | "langsmith"


def _load_local(version: str) -> Optional[Prompt]:
    path = PROMPTS_DIR / f"{version}_orchestrator.md"
    if not path.exists():
        return None
    return Prompt(version=version, body=path.read_text(encoding="utf-8"), source="local")


def _load_langsmith(version: str) -> Optional[Prompt]:
    """
    Pull from LangSmith Prompt Hub if API key is set.
    Tag convention: <LANGSMITH_PROMPT_NAME>:<version>  (e.g. credit-risk-orchestrator:v2)
    """
    if not os.getenv("LANGSMITH_API_KEY"):
        return None
    try:
        from langsmith import Client
        client = Client()
        identifier = f"{LANGSMITH_PROMPT_NAME}:{version}"
        prompt_obj = client.pull_prompt(identifier)
        body = getattr(prompt_obj, "template", None) or str(prompt_obj)
        return Prompt(version=version, body=body, source="langsmith")
    except Exception:
        return None


def list_versions() -> list[str]:
    """Local versions found on disk, newest first by lexicographic sort (v1, v2, ...)."""
    versions = sorted(
        p.stem.replace("_orchestrator", "")
        for p in PROMPTS_DIR.glob("v*_orchestrator.md")
    )
    return list(reversed(versions))


def active_version() -> str:
    explicit = os.getenv("PROMPT_VERSION")
    if explicit:
        return explicit
    versions = list_versions()
    if not versions:
        raise FileNotFoundError("No prompt versions found under prompts/")
    return versions[0]


def get_prompt(version: Optional[str] = None) -> Prompt:
    """
    Resolution order: LangSmith Hub (if available) → local .md.
    LangSmith wins when both exist so ops can hot-swap without rebuilds.
    """
    version = version or active_version()
    return _load_langsmith(version) or _load_local(version) or _raise(version)


def _raise(version: str) -> Prompt:
    raise FileNotFoundError(
        f"Prompt version '{version}' not found locally or in LangSmith Hub."
    )
