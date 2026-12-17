"""Run the question set and score it.

    python -m petroagent.eval.run_eval --subset 5      # cheap, representative
    python -m petroagent.eval.run_eval                 # the held-out set
    python -m petroagent.eval.run_eval --dry-run       # no API calls at all
    python -m petroagent.eval.run_eval --resume RUN_ID # continue an interrupted run

Three properties matter more than the scores themselves.

**Incremental.** Every question is written to disk the moment it is graded. An
interrupted run — credit exhausted, network dropped, laptop closed — keeps
everything already done, and ``--resume`` continues from there. A harness that
loses forty graded questions on the forty-first is one nobody runs twice.

**Cheap to develop against.** ``--dry-run`` replays recorded traces through the
graders with no API calls, so grader bugs are found for free. A grader is code,
and code with no fast test loop is code that stays broken.

**Honest about the split.** Only ``held_out`` questions are reported by default.
The ``train`` split exists for Phase 3 preference collection and must never
appear in a headline number.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

from petroagent.agent import CostTracker, LLMConfig, PetroAgent
from petroagent.agent.llm import BudgetExceeded, CreditExhausted
from petroagent.core.io import WellStore
from petroagent.eval.graders import grade_turn
from petroagent.eval.questions import Question, load_questions, stratified_sample

DEFAULT_STORE = Path("data/processed/wells.h5")
DEFAULT_OUTPUT = Path("outputs/eval")


def run_question(agent: PetroAgent, question: Question) -> dict[str, Any]:
    """Answer one question — possibly over several turns — and return the last turn.

    Memory is reset between questions so each starts clean. Within a multi-turn
    question it is deliberately *not* reset: that is the whole point of the L4
    category, and resetting would test nothing.

    Only the final turn is graded, but every turn is kept in the record, because
    a memory failure is usually visible in what the second turn had to re-derive.
    """
    agent.reset()
    turns: list[dict[str, Any]] = []
    result = None

    for text in question.all_turns:
        result = agent.ask(text)
        turns.append(result.to_dict())

    assert result is not None
    payload = result.to_dict()
    if len(turns) > 1:
        payload["all_turns"] = turns
        # Tools from every turn: a question answered across two turns used all of
        # them, and grading only the last would punish correct decomposition.
        payload["tools_called"] = [t for turn in turns for t in turn["tools_called"]]
        payload["turn_cost_usd"] = sum(t["turn_cost_usd"] for t in turns)
        payload["steps"] = sum(t["steps"] for t in turns)
    return payload


def load_previous(run_dir: Path) -> dict[str, dict[str, Any]]:
    """Read already-graded questions from an interrupted run."""
    path = run_dir / "results.jsonl"
    if not path.exists():
        return {}
    done: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            done[record["question_id"]] = record
    return done


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", default=str(DEFAULT_STORE))
    parser.add_argument("--out", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--run-id", default=None, help="name this run")
    parser.add_argument("--resume", default=None, help="continue the run with this id")
    parser.add_argument(
        "--subset", type=int, default=0,
        help="run only N questions, spread across categories (cheap first pass)",
    )
    parser.add_argument(
        "--split", default="held_out", choices=["held_out", "train", "all"],
        help="which split to run; only held_out belongs in reported results",
    )
    parser.add_argument("--categories", nargs="*", help="restrict to these categories")
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument(
        "--temperature", type=float, default=0.0,
        help=(
            "sampling temperature; 0 for a reproducible run. Pass a higher value "
            "to measure run-to-run variance, or to collect diverse traces for "
            "Phase 3 preference pairs."
        ),
    )
    parser.add_argument(
        "--budget", type=float, default=5.0, help="abort the run above this total USD"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="re-grade the traces of a previous run without calling the API",
    )
    parser.add_argument(
        "--regrade", action="store_true",
        help="like --dry-run, but rewrite results.jsonl and the report with the new grades",
    )
    args = parser.parse_args(argv)

    questions = load_questions(
        split=None if args.split == "all" else args.split,
        categories=args.categories,
    )
    if args.subset:
        questions = stratified_sample(questions, args.subset)

    run_id = args.resume or args.run_id or f"eval_{int(time.time())}"
    run_dir = Path(args.out) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    results_path = run_dir / "results.jsonl"

    replay = args.dry_run or args.regrade
    previous = load_previous(run_dir) if (args.resume or replay) else {}

    if replay:
        return _dry_run(questions, previous, run_dir, write=args.regrade)

    config = LLMConfig.from_env()
    if args.model:
        config.model = args.model
    if args.max_steps:
        config.max_steps = args.max_steps
    config.temperature = args.temperature

    todo = [q for q in questions if q.id not in previous]
    print(f"run {run_id}")
    print(f"  {len(questions)} question(s) in split {args.split!r}")
    if previous:
        print(f"  {len(previous)} already done, {len(todo)} remaining")
    print(
        f"  model {config.model}, max {config.max_steps} steps, "
        f"temperature {config.temperature}, budget ${args.budget:.2f}"
    )
    print("-" * 78)

    tracker = CostTracker(run_id=run_id, output_dir=Path(args.out), budget_usd=args.budget)
    store_path = Path(args.store)
    if not store_path.exists():
        print(f"No well store at {store_path}. Run fetch_data.py then build_store.py.")
        return 1

    stopped_early = None
    with WellStore.open(store_path) as wells:
        agent = PetroAgent(wells=wells, config=config, tracker=tracker)

        for index, question in enumerate(todo, 1):
            try:
                turn = run_question(agent, question)
            except (CreditExhausted, BudgetExceeded) as exc:
                # Everything graded so far is already on disk. Say how to resume
                # rather than losing the run.
                stopped_early = str(exc)
                break

            grade = grade_turn(turn, question.to_dict())
            record = {
                **grade.to_dict(),
                "split": question.split,
                "question": question.all_turns,
                "answer": turn.get("answer", ""),
                "tools_called": turn.get("tools_called", []),
                "steps": turn.get("steps", 0),
                "stop_reason": turn.get("stop_reason", ""),
                "cost_usd": turn.get("turn_cost_usd", 0.0),
                "elapsed_s": turn.get("elapsed_s", 0.0),
                # Recorded explicitly: the behaviour grader needs the values, and
                # reconstructing them from truncated trace warnings loses them.
                "assumptions": turn.get("assumptions", []),
                "grounding": turn.get("grounding", {}),
                "trace": turn.get("trace", []),
            }
            with results_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")

            mark = "PASS" if grade.passed else "FAIL"
            detail = "" if grade.passed else "  <- " + "; ".join(grade.failures())[:110]
            print(
                f"[{index:>3}/{len(todo)}] {mark}  {question.id:<7} "
                f"{question.category:<16} ${turn.get('turn_cost_usd', 0):.4f}{detail}"
            )

    print("-" * 78)
    if stopped_early:
        print(f"STOPPED: {stopped_early}")
        print(f"Resume with:  python -m petroagent.eval.run_eval --resume {run_id}")

    from petroagent.eval.report import write_report

    summary = write_report(run_dir, model=config.model)
    print(f"\n{summary['pass_rate']:.0%} pass rate "
          f"({summary['passed']}/{summary['n_questions']} questions), "
          f"${summary['total_cost_usd']:.4f}")
    print(f"Report: {run_dir / 'report.md'}")
    return 0 if not stopped_early else 2


def _dry_run(
    questions: list[Question],
    previous: dict[str, dict[str, Any]],
    run_dir: Path,
    *,
    write: bool = False,
) -> int:
    """Re-grade recorded traces without touching the API.

    The development loop for the graders themselves. Change a grader, re-run
    this, see instantly whether it now scores the same traces differently — for
    nothing, and without waiting on the network.

    With ``write``, the results file and report are rewritten with the new
    grades. That is legitimate rather than a fudge: five of the six graders are
    pure functions of the answer and the trace, both of which are recorded in
    full. The sixth, grounding, is computed by the agent at run time against the
    tool results it actually saw, and its verdict is replayed rather than
    recomputed — noted in the report so nobody mistakes a re-grade for a re-run.
    """
    if not previous:
        print(
            f"No recorded results in {run_dir} to re-grade.\n"
            "Run the harness once for real, then --dry-run replays it for free."
        )
        return 1

    by_id = {q.id: q for q in questions}
    changed = 0
    regraded = []
    rewritten: list[dict[str, Any]] = []

    for question_id, record in previous.items():
        question = by_id.get(question_id)
        if question is None:
            continue
        turn = {
            "answer": record.get("answer", ""),
            "tools_called": record.get("tools_called", []),
            "steps": record.get("steps", 0),
            "stop_reason": record.get("stop_reason", ""),
            "turn_cost_usd": record.get("cost_usd", 0.0),
            "elapsed_s": record.get("elapsed_s", 0.0),
            "trace": record.get("trace", []),
            "grounding": _grounding_from(record),
            "assumptions": _assumptions_from(record),
        }
        grade = grade_turn(turn, question.to_dict())
        if grade.passed != record.get("passed"):
            changed += 1
            arrow = "FAIL -> PASS" if grade.passed else "PASS -> FAIL"
            print(f"  {question_id}: {arrow}  " + "; ".join(grade.failures())[:100])
        regraded.append({**grade.to_dict(), "answer": record.get("answer", "")})
        rewritten.append({**record, **grade.to_dict()})

    passed = sum(1 for r in regraded if r["passed"])
    print(f"\nre-graded {len(regraded)} recorded question(s) with no API calls")
    print(f"{passed}/{len(regraded)} pass ({passed / max(len(regraded), 1):.0%})")
    print(f"{changed} verdict(s) changed against what was recorded")

    if write:
        results_path = run_dir / "results.jsonl"
        backup = run_dir / "results.pre-regrade.jsonl"
        if not backup.exists():
            backup.write_text(results_path.read_text(encoding="utf-8"), encoding="utf-8")
        with results_path.open("w", encoding="utf-8") as handle:
            for record in rewritten:
                handle.write(json.dumps(record) + "\n")

        from petroagent.eval.report import write_report

        summary = write_report(run_dir)
        print(f"rewrote {results_path} (original kept as {backup.name})")
        print(f"{summary['pass_rate']:.0%} pass rate after re-grade")
    return 0


def _grounding_from(record: dict[str, Any]) -> dict[str, Any]:
    """Grounding is replayed, never recomputed.

    It is the one grader that is not a pure function of the answer and the
    trace: it needs the full tool payloads the agent saw, and the trace stores
    only previews. Replaying the agent's own verdict is the honest option --
    recomputing it from previews would silently measure something narrower.
    """
    if record.get("grounding"):
        return record["grounding"]
    for grader in record.get("graders", []):
        if grader["grader"] == "grounding":
            return grader.get("evidence", {})
    return {}


#: The wording ToolContext.assume() produces:
#:   "assumed rho_matrix = 2.65 g/cm3 (sandstone matrix); state this in your answer"
_ASSUMPTION_PATTERN = re.compile(
    r"assumed (?P<parameter>\w+) = (?P<value>-?[\d.]+(?:[eE][-+]?\d+)?)"
    r"(?: (?P<units>[^\s(]+))? \((?P<reason>[^)]*)\)"
)


def _assumptions_from(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Recover the assumption list for a re-grade.

    Prefers the list recorded with the run. Falls back to parsing it out of the
    trace warnings for records written before that field existed — and parses the
    *value* as well as the name, which the first version did not.

    That omission mattered more than it looks. The behaviour grader accepts an
    assumption as disclosed if either its name or its value appears in the
    answer, and an agent writing "porosity cut-off 0.08" discloses the value, not
    the parameter name `phi_min`. Reconstructing the name alone therefore failed
    five questions on the re-grade that had passed on the run — a difference in
    the harness, reported as a difference in the agent.
    """
    recorded = record.get("assumptions")
    if recorded:
        return list(recorded)

    assumptions: list[dict[str, Any]] = []
    seen: set[str] = set()
    for event in record.get("trace", []):
        for warning in event.get("payload", {}).get("warnings", []):
            match = _ASSUMPTION_PATTERN.search(warning)
            if not match:
                continue
            parameter = match.group("parameter")
            if parameter in seen:
                continue
            seen.add(parameter)
            try:
                value: Any = float(match.group("value"))
            except (TypeError, ValueError):
                value = match.group("value")
            assumptions.append(
                {
                    "parameter": parameter,
                    "value": value,
                    "units": match.group("units") or "",
                    "reason": match.group("reason") or "",
                }
            )
    return assumptions


if __name__ == "__main__":
    sys.exit(main())
