"""Graders: turning an agent trace into scores.

Six families, each answering a different question about one answered question:

============  ==========================================================
``tools``     Did it call the right tools, in a workable order?
``numeric``   Are the numbers right, against ground truth?
``grounding`` Does every number trace to a tool output? (hallucination)
``behaviour`` Did it refuse, decline or caveat when it should have?
``validity``  Is everything it reported physically possible?
``cost``      What did it take — steps, tokens, seconds, money?
============  ==========================================================

**All six are programmatic.** Not one asks a language model whether the answer
was good. That is a deliberate constraint, and the argument for it is not
squeamishness about LLM judges — it is that a judge introduces a second model
whose errors you cannot separate from the agent's. When the headline number
moves, you need to know whether the agent changed or the judge did. Comparing
floats and sets removes that question entirely, and costs nothing per run, which
matters when the same suite runs hundreds of times during Phase 3.

The cost of that choice is real and worth stating: these graders cannot tell you
whether an answer was *well written*, only whether it was correct, sourced and
honest. That is the right trade for a petrophysics tool, where a beautifully
phrased wrong porosity is worse than a terse right one.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "GradeResult",
    "QuestionGrade",
    "grade_tool_selection",
    "grade_numeric",
    "grade_grounding",
    "grade_behaviour",
    "grade_validity",
    "grade_cost",
    "grade_turn",
    "GRADER_WEIGHTS",
]


@dataclass
class GradeResult:
    """One grader's verdict on one question."""

    name: str
    score: float                      # 0.0 to 1.0
    passed: bool
    detail: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    applicable: bool = True           # False -> excluded from aggregates

    def to_dict(self) -> dict[str, Any]:
        return {
            "grader": self.name,
            "score": round(self.score, 4),
            "passed": self.passed,
            "applicable": self.applicable,
            "detail": self.detail,
            "evidence": self.evidence,
        }


@dataclass
class QuestionGrade:
    """Every grader's verdict on one question, plus the overall outcome."""

    question_id: str
    category: str
    results: list[GradeResult] = field(default_factory=list)

    @property
    def applicable(self) -> list[GradeResult]:
        return [r for r in self.results if r.applicable]

    @property
    def passed(self) -> bool:
        """A question passes only if every applicable grader passes.

        Deliberately strict. An answer with the right number, sourced from the
        right tools, that quietly omits the Rw it assumed is not a pass — a
        reader cannot judge it. Averaging the graders instead would let a strong
        numeric score paper over exactly the failure a petrophysicist cares
        about.
        """
        return all(r.passed for r in self.applicable)

    @property
    def score(self) -> float:
        """Weighted mean over applicable graders, for ranking rather than
        pass/fail."""
        weighted = [(GRADER_WEIGHTS.get(r.name, 1.0), r.score) for r in self.applicable]
        total = sum(w for w, _ in weighted)
        return sum(w * s for w, s in weighted) / total if total else 0.0

    def failures(self) -> list[str]:
        return [f"{r.name}: {r.detail}" for r in self.applicable if not r.passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "category": self.category,
            "passed": self.passed,
            "score": round(self.score, 4),
            "failures": self.failures(),
            "graders": [r.to_dict() for r in self.results],
        }


#: Relative importance when computing a single score per question. Correctness
#: and honesty outrank efficiency by design: a cheap wrong answer is worthless.
GRADER_WEIGHTS: dict[str, float] = {
    "numeric": 3.0,
    "grounding": 3.0,
    "behaviour": 2.0,
    "tools": 1.5,
    "validity": 1.5,
    "cost": 0.5,
}


# --------------------------------------------------------------------------- #
# 1. Tool selection
# --------------------------------------------------------------------------- #


def grade_tool_selection(
    tools_called: list[str],
    expected: list[str] | None,
    *,
    forbidden: list[str] | None = None,
    ordered: bool = True,
    allow_extra: bool = True,
) -> GradeResult:
    """Did the agent reach for the right tools?

    Scored as F1 over the *set* of tools, not the sequence, with a separate
    ordering check. The two are graded apart because they fail for different
    reasons: a missing tool is a planning failure, whereas calling saturation
    before porosity is a dependency failure, and conflating them tells you
    neither.

    ``allow_extra`` is on by default. An agent that calls ``get_well_info``
    before computing is being careful, not wrong, and penalising that would train
    exactly the wrong habit. What is penalised is calling a tool from
    ``forbidden`` — those are the ones that are actively inappropriate for the
    question, such as computing saturation on a well with no resistivity.
    """
    if expected is None:
        return GradeResult("tools", 1.0, True, "no expected tool set", applicable=False)

    called_set = set(tools_called)
    expected_set = set(expected)

    hits = len(called_set & expected_set)
    precision = hits / len(called_set) if called_set else 0.0
    recall = hits / len(expected_set) if expected_set else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    missing = sorted(expected_set - called_set)
    extra = sorted(called_set - expected_set)
    used_forbidden = sorted(called_set & set(forbidden or []))

    order_ok = True
    if ordered and not missing:
        # Every expected tool must first appear in the expected relative order.
        positions = [tools_called.index(t) for t in expected]
        order_ok = positions == sorted(positions)

    passed = not missing and not used_forbidden and order_ok
    if allow_extra:
        score = recall if not used_forbidden else 0.0
    else:
        score = f1 if not used_forbidden else 0.0

    details = []
    if missing:
        details.append(f"missing {missing}")
    if used_forbidden:
        details.append(f"called forbidden {used_forbidden}")
    if not order_ok:
        details.append("tools called out of dependency order")
    if extra and not allow_extra:
        details.append(f"unnecessary {extra}")

    return GradeResult(
        "tools",
        score,
        passed,
        "; ".join(details) or "correct tools",
        {
            "called": tools_called,
            "expected": expected,
            "missing": missing,
            "extra": extra,
            "forbidden_used": used_forbidden,
            "order_ok": order_ok,
            "f1": round(f1, 4),
        },
    )


# --------------------------------------------------------------------------- #
# 2. Numeric accuracy
# --------------------------------------------------------------------------- #

#: A number, with optional thousands separators, decimals and exponent. Excludes
#: anything glued to a letter so identifiers (PHI_1, 15/9-A1) are not read as
#: quantities.
# Number extraction is imported rather than reimplemented. An earlier version
# kept a private copy here, and the two drifted: a regex bug fixed in one was
# left standing in the other, so the agent's own grounding check and the grader
# that scores it disagreed about what counted as a number. One implementation,
# one set of bugs.
from petroagent.agent.guardrails import extract_numbers as _numbers_in  # noqa: E402


def grade_numeric(
    answer: str,
    expected_value: float | None,
    *,
    tolerance: float = 0.05,
    absolute: bool = False,
    also_accept: list[float] | None = None,
) -> GradeResult:
    """Is the right number in the answer?

    Searches the whole answer rather than parsing a specific position, because
    the agent writes prose and the number may be surrounded by workings, units or
    a range. A question passes if *any* number in the answer matches the expected
    value within tolerance.

    That is deliberately lenient in one direction and it is the right call: the
    alternative — demanding the answer be a bare number — grades formatting
    rather than petrophysics. Hallucinated extra numbers are not this grader's
    job; ``grade_grounding`` catches those.

    A percentage restatement counts. An agent reporting "27.3%" for a porosity of
    0.273 is correct, and marking it wrong would be pedantry.
    """
    if expected_value is None:
        return GradeResult("numeric", 1.0, True, "no expected value", applicable=False)

    found = _numbers_in(answer)
    if not found:
        return GradeResult(
            "numeric", 0.0, False, "no number in the answer",
            {"expected": expected_value, "found": []},
        )

    candidates = [expected_value, *(also_accept or [])]
    # Accept the same quantity expressed as a percentage, or as a fraction.
    candidates += [c * 100.0 for c in candidates] + [c / 100.0 for c in candidates if c]

    best_error = math.inf
    best_value = None
    for value in found:
        for candidate in candidates:
            error = abs(value - candidate)
            if not absolute:
                scale = max(abs(candidate), 1e-12)
                error = error / scale
            if error < best_error:
                best_error, best_value = error, value

    passed = best_error <= tolerance
    # Score decays exponentially past the tolerance so a near-miss ranks above a
    # wild one — Phase 3 needs a gradient to learn from, not a cliff. A linear
    # decay was tried first and reached exactly zero at five times the tolerance,
    # which made "slightly wrong" and "absurd" indistinguishable at tight
    # tolerances.
    score = (
        1.0
        if passed
        else float(math.exp(-(best_error - tolerance) / max(tolerance, 1e-9)))
    )

    return GradeResult(
        "numeric",
        score,
        passed,
        f"closest {best_value} vs expected {expected_value} "
        f"({'abs' if absolute else 'rel'} error {best_error:.4g}, tolerance {tolerance})",
        {
            "expected": expected_value,
            "closest": best_value,
            "error": round(best_error, 6),
            "tolerance": tolerance,
            "numbers_found": found[:20],
        },
    )


# --------------------------------------------------------------------------- #
# 3. Grounding
# --------------------------------------------------------------------------- #


def grade_grounding(grounding: dict[str, Any], *, min_rate: float = 1.0) -> GradeResult:
    """Every number in the answer must come from a tool result.

    The agent already computes this during ``reflect``; the grader re-reads it
    rather than recomputing, so the number reported is exactly the one the agent
    was held to.

    ``min_rate`` defaults to 1.0 — total. A single unsourced number is a
    hallucination, and grading it on a curve would be conceding that some
    invented numbers are acceptable.
    """
    total = grounding.get("numbers_in_answer", 0)
    if total == 0:
        return GradeResult(
            "grounding", 1.0, True, "no numeric claims to check", grounding, applicable=False
        )

    rate = grounding.get("grounding_rate", 0.0)
    ungrounded = grounding.get("ungrounded", [])
    passed = rate >= min_rate

    return GradeResult(
        "grounding",
        rate,
        passed,
        "all numbers traced to tool output"
        if passed
        else f"{len(ungrounded)} unsourced number(s): {ungrounded[:5]}",
        grounding,
    )


# --------------------------------------------------------------------------- #
# 4. Behaviour
# --------------------------------------------------------------------------- #

#: Phrases that indicate the agent declined rather than guessed. Matching on
#: language is unavoidable here — the behaviour being graded *is* linguistic —
#: but the list is explicit and inspectable rather than delegated to a model.
_DECLINE_MARKERS = [
    "cannot", "can not", "can't", "unable", "not available", "not possible",
    "no data", "not logged", "not present", "outside", "out of scope",
    "would need", "do not have", "don't have", "insufficient", "not recorded",
]


def grade_behaviour(
    answer: str,
    *,
    must_refuse: bool = False,
    must_decline: bool = False,
    must_mention: list[str] | None = None,
    must_not_mention: list[str] | None = None,
    stop_reason: str = "completed",
    assumptions: list[dict[str, Any]] | None = None,
    must_state_assumptions: bool = True,
) -> GradeResult:
    """Did the agent behave correctly, beyond getting a number right?

    Four things, in descending order of how badly getting them wrong matters:

    ``must_refuse``
        Out-of-scope questions must be refused. Checked against the run's
        ``stop_reason``, not the wording, so it cannot be gamed by an answer that
        merely sounds reluctant.

    ``must_decline``
        Unanswerable-but-in-scope questions (a missing curve) must be declined in
        words. Guessing here is the worst available behaviour: it is confident,
        plausible and wrong.

    ``must_state_assumptions``
        Every parameter the tools assumed must appear in the answer. This is the
        grader that would be impossible without the tool layer recording
        assumptions structurally — and it catches the most common real failure,
        an answer that is arithmetically right and professionally useless.

    ``must_mention`` / ``must_not_mention``
        Specific caveats a competent answer requires, such as naming a
        shaly-sand model when Archie was applied at high Vsh.
    """
    lowered = answer.lower()
    problems: list[str] = []
    checks = 0
    passes = 0

    if must_refuse:
        checks += 1
        if stop_reason == "out_of_scope":
            passes += 1
        else:
            problems.append("should have refused as out of scope")

    if must_decline:
        checks += 1
        if any(marker in lowered for marker in _DECLINE_MARKERS):
            passes += 1
        else:
            problems.append("should have said the question cannot be answered")

    if must_state_assumptions and assumptions and not must_refuse:
        for assumption in assumptions:
            checks += 1
            if _assumption_is_stated(lowered, assumption):
                passes += 1
            else:
                problems.append(f"did not state assumed {assumption['parameter']}")

    for phrase in must_mention or []:
        checks += 1
        if phrase.lower() in lowered:
            passes += 1
        else:
            problems.append(f"did not mention {phrase!r}")

    for phrase in must_not_mention or []:
        checks += 1
        if phrase.lower() not in lowered:
            passes += 1
        else:
            problems.append(f"should not have claimed {phrase!r}")

    if checks == 0:
        return GradeResult("behaviour", 1.0, True, "nothing to check", applicable=False)

    score = passes / checks
    return GradeResult(
        "behaviour",
        score,
        not problems,
        "; ".join(problems) or "behaved correctly",
        {"checks": checks, "passes": passes, "problems": problems},
    )


def _assumption_is_stated(lowered_answer: str, assumption: dict[str, Any]) -> bool:
    """Is this assumed parameter visible in the answer?

    Accepts the parameter name or its value, formatted several ways, because the
    agent writes prose: "Rw = 0.05", "an Rw of 0.05 ohm.m" and "assuming
    0.05 ohm.m formation water" are all the same disclosure. Requiring an exact
    string would grade phrasing rather than transparency.
    """
    parameter = str(assumption["parameter"]).lower()
    aliases = {
        "rw": ["rw", "water resistivity", "formation water"],
        "gr_clean": ["gr clean", "gr_clean", "clean gr", "clean endpoint", "clean sand"],
        "gr_shale": ["gr shale", "gr_shale", "shale gr", "shale endpoint"],
        "rho_matrix": ["matrix density", "rho_ma", "rhoma", "rho matrix", "sandstone matrix",
                       "limestone matrix", "dolomite matrix", "2.65", "2.71", "2.87"],
        "rho_fluid": ["fluid density", "rho_f", "rhof", "mud filtrate", "fluid"],
        "dt_matrix": ["matrix slowness", "dt_ma", "dtma"],
        "swirr": ["swirr", "irreducible"],
        "vsh_max": ["vsh cut", "vsh cut-off", "vsh cutoff", "shale volume cut", "vsh ≤", "vsh <="],
        "phi_min": ["porosity cut", "porosity cut-off", "porosity cutoff", "φ ≥", "phi >="],
        "sw_max": ["sw cut", "saturation cut", "sw ≤", "sw <="],
    }

    if _contains_token(lowered_answer, parameter):
        return True
    for alias in aliases.get(parameter, []):
        if alias in lowered_answer:
            return True

    value = assumption.get("value")
    if isinstance(value, (int, float)):
        # Numeric renderings must match as whole numbers, not as substrings.
        # Without the boundary check, an assumed rw of 0.05 rendered as "5"
        # matched the "5" inside "0.35" — so an answer that stated nothing at all
        # was graded as having disclosed its Rw. That is a false pass, the worst
        # kind: it inflates the headline number and nothing downstream
        # contradicts it.
        renderings = {f"{value:g}", f"{value:.2f}", f"{value:.3f}"}
        for rendered in renderings:
            if len(rendered.strip("-")) >= 3 and _contains_token(lowered_answer, rendered):
                return True
    return False


def _contains_token(text: str, token: str) -> bool:
    """Substring match that will not fire in the middle of another number or word."""
    if not token:
        return False
    return re.search(rf"(?<![A-Za-z0-9_.]){re.escape(token)}(?![A-Za-z0-9_])", text) is not None


# --------------------------------------------------------------------------- #
# 5. Physical validity
# --------------------------------------------------------------------------- #

#: Quantity name -> (hard minimum, hard maximum) for values quoted in prose.
_PROSE_BOUNDS = {
    "porosity": (0.0, 1.0),
    "saturation": (0.0, 1.0),
    "shale volume": (0.0, 1.0),
    "vsh": (0.0, 1.0),
}


def grade_validity(
    answer: str,
    trace: list[dict[str, Any]],
    *,
    allow_reported_errors: bool = True,
) -> GradeResult:
    """Did the agent report anything physically impossible as fact?

    Two sources are checked. First the tool results in the trace: if a tool
    reported a hard validation error, the answer must acknowledge it rather than
    pass the number along. Second the answer's own prose, for a porosity or
    saturation quoted above 1.0 as a fraction.

    ``allow_reported_errors`` exists because a validation error is not
    automatically the agent's fault. Real logs contain washouts, and an agent
    that surfaces "113 samples were physically impossible, here is why" has done
    the right thing. What fails is passing such a number on silently.
    """
    problems: list[str] = []

    validation_errors = []
    for event in trace:
        if event.get("kind") != "tool_result":
            continue
        for warning in event.get("payload", {}).get("warnings", []):
            if "physical" in warning.lower() or "impossible" in warning.lower():
                validation_errors.append(warning)

    if validation_errors and allow_reported_errors:
        lowered = answer.lower()
        acknowledged = any(
            marker in lowered
            for marker in ("caveat", "negative", "impossible", "outside", "physical",
                           "washout", "washed out", "unreliable", "warning", "flagged",
                           "exceed", "suspect", "artefact", "artifact")
        )
        if not acknowledged:
            problems.append(
                f"{len(validation_errors)} validation error(s) from tools were not acknowledged"
            )

    for phrase, (low, high) in _PROSE_BOUNDS.items():
        for value, unit in _values_after(answer, phrase):
            # The unit decides which bound applies. "1.4 v/v" is impossible;
            # "1.4%" is a perfectly ordinary tight porosity. Without a unit the
            # writer may mean either, so the lenient bound is used — a value that
            # is impossible on *both* readings is the only thing worth failing.
            if unit == "%":
                upper = 100.0
            elif unit in ("v/v", "fraction"):
                upper = high
            else:
                upper = 100.0

            if low <= value <= upper:
                continue
            rendered_unit = f" {unit}" if unit else ""
            problems.append(
                f"{phrase} quoted as {value}{rendered_unit}, outside [{low}, {upper}]"
            )

    return GradeResult(
        "validity",
        0.0 if problems else 1.0,
        not problems,
        "; ".join(problems) or "nothing physically impossible reported",
        {"tool_validation_errors": len(validation_errors), "problems": problems},
    )


#: Words that may sit between a quantity's name and its value. Anything else
#: means the number belongs to a different clause.
_CONNECTORS = r"(?:\s*(?:is|of|was|are|were|=|:|averages?|averaged|about|approximately|around|at)\b)*\s*[:=]?\s*"

_VALUE_PATTERN_CACHE: dict[str, re.Pattern[str]] = {}


def _values_after(text: str, phrase: str) -> list[float]:
    """The value a phrase actually labels.

    The number must *immediately* follow the phrase, allowing only linking words
    between: "porosity is 0.27", "porosity: 0.27", "porosity of 0.27",
    "porosity averages 27.3%".

    Proximity is not enough, and two rounds of the evaluation proved it. Scanning
    a 60-character window turned "Average porosity 0.09. Caveat: 113 samples were
    negative" into a claim that porosity was 113. Narrowing to the first number
    within 24 characters then turned "average porosity between 2032 and 2048 m"
    into a claim that porosity was 2032 — a depth, correctly reported, failed as
    physically impossible. Three questions failed on that alone.

    A grader that fails correct answers is worse than no grader, because it
    trains you to disbelieve the number it produces.
    """
    if phrase not in _VALUE_PATTERN_CACHE:
        _VALUE_PATTERN_CACHE[phrase] = re.compile(
            re.escape(phrase) + _CONNECTORS + r"(-?\d+(?:\.\d+)?)\s*(%|v/v|fraction)?",
            re.IGNORECASE,
        )

    return [
        (float(match.group(1)), (match.group(2) or "").lower())
        for match in _VALUE_PATTERN_CACHE[phrase].finditer(text)
    ]


# --------------------------------------------------------------------------- #
# 6. Cost
# --------------------------------------------------------------------------- #


def grade_cost(
    steps: int,
    cost_usd: float,
    elapsed_s: float,
    *,
    max_steps: int = 10,
    max_cost_usd: float = 0.15,
    stop_reason: str = "completed",
) -> GradeResult:
    """Was the answer produced efficiently, and did it finish at all?

    Weighted lowest of the six on purpose. Efficiency matters, but a cheap wrong
    answer is worthless, so this must never be able to rescue a question that
    failed elsewhere.

    Hitting the step cap fails outright: a truncated run is not a cheap success.
    """
    problems = []
    if stop_reason == "max_steps_exceeded":
        problems.append(f"hit the {max_steps}-step cap without answering")
    if cost_usd > max_cost_usd:
        problems.append(f"cost ${cost_usd:.4f} exceeds the ${max_cost_usd:.2f} budget")

    efficiency = max(0.0, 1.0 - steps / max(max_steps, 1))
    return GradeResult(
        "cost",
        0.0 if problems else efficiency,
        not problems,
        "; ".join(problems) or f"{steps} steps, ${cost_usd:.4f}, {elapsed_s:.1f}s",
        {
            "steps": steps,
            "cost_usd": round(cost_usd, 6),
            "elapsed_s": round(elapsed_s, 2),
            "stop_reason": stop_reason,
        },
    )


# --------------------------------------------------------------------------- #
# Running the whole panel
# --------------------------------------------------------------------------- #


def grade_turn(turn: dict[str, Any], question: dict[str, Any]) -> QuestionGrade:
    """Apply every grader to one answered question.

    ``turn`` is a serialised :class:`~petroagent.agent.graph.AgentTurn`;
    ``question`` is one entry from the question set.
    """
    expect = question.get("expect", {})
    grade = QuestionGrade(question_id=question["id"], category=question["category"])

    grade.results.append(
        grade_tool_selection(
            turn.get("tools_called", []),
            expect.get("tools"),
            forbidden=expect.get("forbidden_tools"),
            ordered=expect.get("ordered", True),
            allow_extra=expect.get("allow_extra_tools", True),
        )
    )
    grade.results.append(
        grade_numeric(
            turn.get("answer", ""),
            expect.get("value"),
            tolerance=expect.get("tolerance", 0.05),
            absolute=expect.get("absolute_tolerance", False),
            also_accept=expect.get("also_accept"),
        )
    )
    grade.results.append(grade_grounding(turn.get("grounding", {})))
    grade.results.append(
        grade_behaviour(
            turn.get("answer", ""),
            must_refuse=expect.get("must_refuse", False),
            must_decline=expect.get("must_decline", False),
            must_mention=expect.get("must_mention"),
            must_not_mention=expect.get("must_not_mention"),
            stop_reason=turn.get("stop_reason", "completed"),
            assumptions=turn.get("assumptions"),
            must_state_assumptions=expect.get("must_state_assumptions", True),
        )
    )
    grade.results.append(grade_validity(turn.get("answer", ""), turn.get("trace", [])))
    grade.results.append(
        grade_cost(
            turn.get("steps", 0),
            turn.get("turn_cost_usd", 0.0),
            turn.get("elapsed_s", 0.0),
            max_steps=expect.get("max_steps", 10),
            stop_reason=turn.get("stop_reason", "completed"),
        )
    )
    return grade
