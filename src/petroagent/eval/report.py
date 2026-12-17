"""Turning graded results into a report.

Deliberately plain: pass rates per category, per grader, and a list of every
failure with its reason. No composite "quality score" — a single blended number
hides which of six very different things went wrong, and the whole argument for
six graders is that they fail for different reasons and need different fixes.

The failure list is the most useful part of the output and is therefore not
truncated to a summary. A report that says "83%" without saying which questions
failed cannot be acted on.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from petroagent.eval.questions import CATEGORIES

__all__ = ["summarise", "render_markdown", "write_report"]


def _load(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "results.jsonl"
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate graded questions into the numbers a README can quote."""
    if not records:
        return {"n_questions": 0, "passed": 0, "pass_rate": 0.0, "total_cost_usd": 0.0}

    by_category: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"n": 0, "passed": 0, "cost": 0.0}
    )
    by_grader: dict[str, dict[str, int]] = defaultdict(
        lambda: {"applicable": 0, "passed": 0}
    )

    total_cost = 0.0
    total_steps = 0
    total_time = 0.0
    passed = 0
    failures: list[dict[str, Any]] = []

    for record in records:
        category = record["category"]
        by_category[category]["n"] += 1
        by_category[category]["cost"] += record.get("cost_usd", 0.0)
        total_cost += record.get("cost_usd", 0.0)
        total_steps += record.get("steps", 0)
        total_time += record.get("elapsed_s", 0.0)

        if record["passed"]:
            passed += 1
            by_category[category]["passed"] += 1
        else:
            failures.append(
                {
                    "id": record["question_id"],
                    "category": category,
                    "reasons": record.get("failures", []),
                    "answer": (record.get("answer") or "")[:220],
                }
            )

        for grader in record.get("graders", []):
            if not grader.get("applicable", True):
                continue
            by_grader[grader["grader"]]["applicable"] += 1
            if grader["passed"]:
                by_grader[grader["grader"]]["passed"] += 1

    return {
        "n_questions": len(records),
        "passed": passed,
        "pass_rate": passed / len(records),
        "total_cost_usd": round(total_cost, 5),
        "cost_per_question_usd": round(total_cost / len(records), 5),
        "mean_steps": round(total_steps / len(records), 2),
        "mean_seconds": round(total_time / len(records), 2),
        "by_category": {
            key: {
                "n": value["n"],
                "passed": value["passed"],
                "pass_rate": round(value["passed"] / value["n"], 4) if value["n"] else 0.0,
                "cost_usd": round(value["cost"], 5),
            }
            for key, value in sorted(by_category.items())
        },
        "by_grader": {
            key: {
                "applicable": value["applicable"],
                "passed": value["passed"],
                "pass_rate": round(value["passed"] / value["applicable"], 4)
                if value["applicable"]
                else 0.0,
            }
            for key, value in sorted(by_grader.items())
        },
        "failures": failures,
    }


def render_markdown(summary: dict[str, Any], *, model: str = "", run_id: str = "") -> str:
    """Write the report a human reads and a README quotes."""
    if not summary["n_questions"]:
        return "# Evaluation results\n\nNo graded questions.\n"

    lines = [
        "# Evaluation results",
        "",
        f"**{summary['passed']} / {summary['n_questions']} questions pass "
        f"({summary['pass_rate']:.0%})**",
        "",
        f"- Model: `{model or 'unknown'}`",
        f"- Run: `{run_id or 'unknown'}`",
        f"- Cost: ${summary['total_cost_usd']:.4f} total, "
        f"${summary['cost_per_question_usd']:.4f} per question",
        f"- Effort: {summary['mean_steps']:.1f} steps and "
        f"{summary['mean_seconds']:.1f} s per question on average",
        "",
        "A question passes only if **every applicable grader passes**. That is strict on",
        "purpose: an answer with the right number, from the right tools, that omits the Rw",
        "it assumed is not usable by a petrophysicist, and averaging the graders would let",
        "a strong numeric score hide exactly that.",
        "",
        "## By category",
        "",
        "| Category | What it tests | Pass rate | n |",
        "|---|---|---|---|",
    ]

    for category, stats in summary["by_category"].items():
        lines.append(
            f"| `{category}` | {CATEGORIES.get(category, '')} | "
            f"**{stats['pass_rate']:.0%}** | {stats['n']} |"
        )

    lines += [
        "",
        "## By grader",
        "",
        "Each grader is applied to every question for which it makes sense. A question",
        "with no numeric ground truth is not scored by the numeric grader, and is excluded",
        "from its denominator rather than counted as a pass.",
        "",
        "| Grader | Checks | Pass rate | Applicable to |",
        "|---|---|---|---|",
    ]

    descriptions = {
        "tools": "right tools, right order",
        "numeric": "the number matches ground truth",
        "grounding": "every number traces to a tool output",
        "behaviour": "refused, declined or caveated when it should",
        "validity": "nothing physically impossible reported",
        "cost": "finished within the step and budget caps",
    }
    for grader, stats in summary["by_grader"].items():
        lines.append(
            f"| `{grader}` | {descriptions.get(grader, '')} | "
            f"**{stats['pass_rate']:.0%}** | {stats['applicable']} questions |"
        )

    if summary["failures"]:
        lines += [
            "",
            f"## Failures ({len(summary['failures'])})",
            "",
            "Listed in full rather than summarised. A pass rate without the failures",
            "behind it cannot be acted on.",
            "",
        ]
        for failure in summary["failures"]:
            lines.append(f"### `{failure['id']}` — {failure['category']}")
            for reason in failure["reasons"]:
                lines.append(f"- {reason}")
            if failure["answer"]:
                snippet = failure["answer"].replace("\n", " ").strip()
                lines.append(f"- Answer began: _{snippet}…_")
            lines.append("")

    return "\n".join(lines) + "\n"


def write_report(run_dir: Path, *, model: str = "") -> dict[str, Any]:
    """Summarise a run, write ``report.md`` and ``summary.json``, return the summary."""
    records = _load(run_dir)
    summary = summarise(records)
    summary["model"] = model
    summary["run_id"] = run_dir.name

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "report.md").write_text(
        render_markdown(summary, model=model, run_id=run_dir.name), encoding="utf-8"
    )
    return summary
