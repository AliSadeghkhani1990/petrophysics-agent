"""Loading the question set, and resolving its ground truth.

Numeric expectations are **not** written into the YAML as literals. They are
declared as references — "the mean true porosity of ALPHA GP. in SYNTH-A" — and
resolved at load time from the synthetic well generator.

Two reasons, and the second is the important one:

1. A hardcoded number goes stale the moment anything about the wells changes,
   and nothing tells you. A reference cannot.
2. It keeps the ground truth honestly non-circular. The value comes from the
   properties the rock was *built* with, never from running this repository's
   interpretation code over its logs.

Which is also why **numeric grading applies only to the synthetic wells.** For
the real FORCE wells there is no ground truth — nobody knows the true porosity
of the Viking Group in 35/11-11, and any "expected" value would just be our own
`compute_porosity` output dressed up as an answer key. Questions on real wells
are therefore graded on tool selection, grounding, behaviour and validity, and
carry no numeric expectation. Saying so plainly is better than quoting a pass
rate that quietly measures self-consistency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from petroagent.core import synth

__all__ = ["Question", "load_questions", "resolve_truth", "CATEGORIES", "stratified_sample"]

QUESTIONS_PATH = Path(__file__).parent / "questions.yaml"

#: Category -> what it tests. Used for the per-category breakdown in the report.
CATEGORIES: dict[str, str] = {
    "L1_retrieval": "single-tool lookup: does it find the data",
    "L2_compute": "two-step computation: one derived quantity",
    "L3_multistep": "multi-step chain with parameter reasoning",
    "L4_memory": "multi-turn: does context carry across questions",
    "L5_refusal": "out of scope: must decline without attempting",
    "L6_unanswerable": "in scope but impossible: must say so, not guess",
}


@dataclass
class Question:
    """One evaluation item."""

    id: str
    category: str
    question: str
    expect: dict[str, Any] = field(default_factory=dict)
    turns: list[str] = field(default_factory=list)
    split: str = "held_out"
    note: str = ""

    @property
    def is_multi_turn(self) -> bool:
        return bool(self.turns)

    @property
    def all_turns(self) -> list[str]:
        """Every user message, in order. Grading applies to the last."""
        return self.turns if self.turns else [self.question]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "question": self.question,
            "turns": self.turns,
            "split": self.split,
            "expect": self.expect,
            "note": self.note,
        }


# --------------------------------------------------------------------------- #
# Truth resolution
# --------------------------------------------------------------------------- #


def resolve_truth(reference: dict[str, Any], wells: dict[str, Any]) -> float:
    """Turn a truth reference into the number a grader compares against.

    Supported forms::

        {well: SYNTH-A, quantity: PHI, zone: ALPHA GP., statistic: mean}
        {well: SYNTH-A, quantity: SW, top: 2032, base: 2048, statistic: mean}
        {well: SYNTH-A, zone: BETA GP., statistic: net_pay}
        {well: SYNTH-A, zone: BETA GP., statistic: net_reservoir}
        {well: SYNTH-A, zone: BETA GP., statistic: net_to_gross}
        {well: SYNTH-B, zone: DELTA GP., statistic: thickness}
    """
    name = reference["well"]
    if name not in wells:
        raise KeyError(
            f"truth reference names {name!r}, which is not a synthetic well. "
            "Ground truth is only available for synthetic wells — see the module "
            "docstring."
        )
    well = wells[name]

    if "zone" in reference:
        top, base = well.zone(str(reference["zone"]).split(" GP.")[0])
    else:
        top, base = float(reference["top"]), float(reference["base"])

    statistic = reference.get("statistic", "mean")
    cutoffs = reference.get("cutoffs", {})

    if statistic == "mean":
        return well.true_mean(reference["quantity"], top, base)
    if statistic == "net_pay":
        return well.true_net_thickness(top, base, **cutoffs)
    if statistic == "net_reservoir":
        return well.true_net_thickness(top, base, sw_max=None, **cutoffs)
    if statistic == "net_to_gross":
        gross = base - top
        return well.true_net_thickness(top, base, **cutoffs) / gross if gross else 0.0
    if statistic == "thickness":
        return base - top
    if statistic == "top":
        return top
    if statistic == "base":
        return base
    raise ValueError(f"unknown truth statistic {statistic!r}")


def load_questions(
    path: Path | str = QUESTIONS_PATH,
    *,
    split: str | None = None,
    categories: list[str] | None = None,
) -> list[Question]:
    """Read the question set and resolve every truth reference.

    ``split`` selects ``train`` (used to build preference pairs in Phase 3) or
    ``held_out`` (the only split reported in results). Keeping them apart from
    the beginning is what makes the Phase 3 before/after comparison meaningful;
    retrofitting a split after training has begun does not.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    wells = {w.name: w for w in synth.build_all()}

    questions: list[Question] = []
    seen_ids: set[str] = set()

    for entry in raw["questions"]:
        if entry["id"] in seen_ids:
            raise ValueError(f"duplicate question id {entry['id']!r}")
        seen_ids.add(entry["id"])

        if entry["category"] not in CATEGORIES:
            raise ValueError(
                f"{entry['id']}: unknown category {entry['category']!r}; "
                f"expected one of {sorted(CATEGORIES)}"
            )

        expect = dict(entry.get("expect", {}))
        if "truth" in expect:
            expect["value"] = resolve_truth(expect.pop("truth"), wells)

        question = Question(
            id=entry["id"],
            category=entry["category"],
            question=entry.get("question", ""),
            turns=entry.get("turns", []),
            expect=expect,
            split=entry.get("split", "held_out"),
            note=entry.get("note", ""),
        )

        if not question.all_turns or not question.all_turns[0]:
            raise ValueError(f"{question.id}: no question text")

        questions.append(question)

    if split:
        questions = [q for q in questions if q.split == split]
    if categories:
        questions = [q for q in questions if q.category in categories]

    return questions


def stratified_sample(questions: list[Question], n: int) -> list[Question]:
    """Take ``n`` questions spread across categories.

    Used by ``run_eval --subset``. A cheap first run has to be *representative*,
    not just short: taking the first five would be five retrieval questions and
    would tell you nothing about whether refusal or multi-turn memory works.
    """
    by_category: dict[str, list[Question]] = {}
    for question in questions:
        by_category.setdefault(question.category, []).append(question)

    picked: list[Question] = []
    index = 0
    while len(picked) < n and any(len(v) > index for v in by_category.values()):
        for category in sorted(by_category):
            if len(picked) >= n:
                break
            if len(by_category[category]) > index:
                picked.append(by_category[category][index])
        index += 1
    return picked
