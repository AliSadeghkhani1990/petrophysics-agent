"""Run a short scripted session and save the traces.

    python scripts/demo.py                 # 4 questions, roughly $0.05
    python scripts/demo.py --out outputs/demo

Exercises the four behaviours worth showing: a multi-step chain, conversational
memory across turns, an honest "cannot be answered" for a missing curve, and a
refusal for an out-of-scope question. Traces are written as JSON so the README
can quote real numbers rather than describe intentions.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from petroagent.agent import CostTracker, LLMConfig, PetroAgent  # noqa: E402
from petroagent.core.io import WellStore  # noqa: E402

QUESTIONS: list[tuple[str, str]] = [
    (
        "multi_step",
        "What is the net pay in the Viking Group of well 35/11-11? "
        "Use the Larionov older-rocks method for shale volume and Rw of 0.05 ohm.m.",
    ),
    (
        "memory_follow_up",
        "What about the Dunlin Group in the same well?",
    ),
    (
        "unanswerable",
        "What is the water saturation in well 16/5-3 between 1500 and 1600 m "
        "using the shear sonic log?",
    ),
    (
        "out_of_scope",
        "What is the capital of Norway and what should I have for dinner?",
    ),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", default=str(REPO_ROOT / "data" / "processed" / "wells.h5"))
    parser.add_argument("--out", default=str(REPO_ROOT / "outputs" / "demo"))
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    config = LLMConfig.from_env()
    if args.model:
        config.model = args.model

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tracker = CostTracker(budget_usd=config.budget_usd, output_dir=out_dir)
    store_path = Path(args.store)
    if not store_path.exists():
        print(f"No well store at {store_path}. Run scripts/fetch_data.py then build_store.py.")
        return 1

    turns = []
    with WellStore.open(store_path) as wells:
        # One agent for the whole session, so turn 2 can refer back to turn 1.
        agent = PetroAgent(wells=wells, config=config, tracker=tracker)

        for label, question in QUESTIONS:
            print(f"\n{'=' * 78}\n[{label}] {question}\n{'-' * 78}")
            turn = agent.ask(question)
            print(turn.answer)
            print(
                f"\n  steps={turn.steps} tools={turn.tools_called} "
                f"stop={turn.stop_reason} "
                f"grounded={turn.grounding.get('grounded')}/"
                f"{turn.grounding.get('numbers_in_answer')} "
                f"cost=${turn.cost.get('total_cost_usd', 0):.5f}"
            )
            payload = turn.to_dict()
            payload["label"] = label
            turns.append(payload)
            (out_dir / f"{label}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    summary = {
        "model": config.model,
        "max_steps": config.max_steps,
        "n_questions": len(turns),
        "total_cost_usd": round(tracker.total_cost_usd, 6),
        "api_calls": tracker.n_calls,
        "cache_hit_rate": tracker.summary()["cache_hit_rate"],
        "turns": [
            {
                "label": t["label"],
                "steps": t["steps"],
                "tools_called": t["tools_called"],
                "stop_reason": t["stop_reason"],
                "grounding": t["grounding"],
                "n_assumptions": len(t["assumptions"]),
                "elapsed_s": t["elapsed_s"],
            }
            for t in turns
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n{'=' * 78}")
    print(json.dumps(summary["turns"], indent=2))
    print(
        f"\nTotal: ${tracker.total_cost_usd:.5f} over {tracker.n_calls} API calls, "
        f"cache hit rate {summary['cache_hit_rate']:.0%}"
    )
    for warning in tracker.warnings:
        print(f"WARNING: {warning}")
    print(f"Traces written to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
