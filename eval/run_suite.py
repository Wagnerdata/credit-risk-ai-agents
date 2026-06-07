"""
Eval suite runner — golden cases → graph (decision node only) → judge → aggregate.

Why we run the decision_node directly (not the whole graph):
- The graph's quantitative + financial nodes pull from the validation CSV
  and need the FastAPI running. The golden cases ALREADY carry their PD
  and ratios — re-deriving them would just inject noise.
- This keeps the eval pure: same prompt + same inputs → measured output.

Output:
- Console summary (works for `python -m eval.run_suite`)
- JSON report at eval/reports/<timestamp>.json
- Aggregate score returned, used as CI gate signal

Comparison mode:
- `python -m eval.run_suite --compare v1 v2` runs both prompt versions
  and prints a side-by-side delta.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

# Ensure project root on PYTHONPATH when invoked as a script
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.judge import JudgeResult, judge_one
from graph.nodes import decision_node
from prompts import get_prompt

GOLDEN_PATH = Path(os.getenv("EVAL_GOLDEN_PATH", "eval/golden_cases.jsonl"))
REPORTS_DIR = Path("eval/reports")
GATE_THRESHOLD = float(os.getenv("EVAL_GATE_THRESHOLD", "0.75"))


def load_golden() -> list[dict]:
    path = ROOT / GOLDEN_PATH if not GOLDEN_PATH.is_absolute() else GOLDEN_PATH
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _assess_one(case: dict, prompt_version: str) -> dict:
    """Run only the decision_node — golden cases already carry PD + ratios."""
    state = {
        "company_id": case["company_id"],
        "pd_score": case["pd_expected"],
        "risk_band": case["expected_band"],
        "financial_ratios": case["ratios"],
        "strengths": case.get("strengths", []),
        "weaknesses": case.get("weaknesses", []),
        "prompt_version": prompt_version,
    }
    delta = decision_node(state)
    return delta["assessment"]


def run_suite(prompt_version: str | None = None, cases: Iterable[dict] | None = None) -> dict:
    cases = list(cases) if cases is not None else load_golden()
    version = prompt_version or get_prompt().version
    print(f"\n▶ Running eval suite — prompt={version} | cases={len(cases)} | judge={os.getenv('JUDGE_MODEL', 'haiku')}")

    results: list[JudgeResult] = []
    started = time.time()
    for i, case in enumerate(cases, 1):
        try:
            assessment = _assess_one(case, version)
            result = judge_one(case, assessment)
            results.append(result)
            print(f"  [{i:>2}/{len(cases)}] {case['id']:<10}  agg={result.score.aggregate():.3f}  "
                  f"decision={'✓' if result.decision_match else '✗'} ({result.actual_recommendation})")
        except Exception as e:
            print(f"  [{i:>2}/{len(cases)}] {case['id']:<10}  ERROR: {e}")

    elapsed = time.time() - started
    aggregates = [r.score.aggregate() for r in results]
    decision_acc = sum(1 for r in results if r.decision_match) / max(len(results), 1)

    summary = {
        "prompt_version": version,
        "judge_model": os.getenv("JUDGE_MODEL", "claude-haiku-4-5-20251001"),
        "cases": len(cases),
        "scored": len(results),
        "aggregate_mean": round(sum(aggregates) / max(len(aggregates), 1), 4),
        "decision_accuracy": round(decision_acc, 4),
        "elapsed_seconds": round(elapsed, 2),
        "per_case": [r.to_dict() for r in results],
        "ran_at": datetime.now(timezone.utc).isoformat(),
    }
    return summary


def write_report(summary: dict) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    path = REPORTS_DIR / f"{summary['prompt_version']}-{ts}.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def gate_decision(summary: dict, threshold: float = GATE_THRESHOLD) -> tuple[bool, str]:
    score = summary["aggregate_mean"]
    passed = score >= threshold
    msg = (
        f"Aggregate score {score:.3f} "
        f"{'≥' if passed else '<'} threshold {threshold:.2f} → "
        f"{'PASS' if passed else 'FAIL'}"
    )
    return passed, msg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default=None,
                        help="Prompt version to evaluate (default: active version)")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"),
                        help="Run two prompt versions side by side")
    parser.add_argument("--gate", action="store_true",
                        help="Exit non-zero if aggregate < EVAL_GATE_THRESHOLD")
    parser.add_argument("--no-report", action="store_true",
                        help="Skip writing the JSON report file")
    args = parser.parse_args()

    if args.compare:
        a, b = args.compare
        sa, sb = run_suite(a), run_suite(b)
        if not args.no_report:
            write_report(sa); write_report(sb)
        print("\n━━━ Comparison ━━━")
        print(f"  {a}  agg={sa['aggregate_mean']:.3f}  decision_acc={sa['decision_accuracy']:.2%}")
        print(f"  {b}  agg={sb['aggregate_mean']:.3f}  decision_acc={sb['decision_accuracy']:.2%}")
        delta = sb["aggregate_mean"] - sa["aggregate_mean"]
        sign = "+" if delta >= 0 else ""
        print(f"  Δ agg = {sign}{delta:.3f}")
        return 0

    summary = run_suite(args.prompt)
    if not args.no_report:
        path = write_report(summary)
        print(f"\n  Report → {path}")
    print(f"\n  ▸ aggregate_mean   = {summary['aggregate_mean']:.3f}")
    print(f"  ▸ decision_accuracy = {summary['decision_accuracy']:.2%}")

    if args.gate:
        passed, msg = gate_decision(summary)
        print(f"\n  Gate: {msg}")
        return 0 if passed else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
