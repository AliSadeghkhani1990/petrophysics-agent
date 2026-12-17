"""Tests for the evaluation graders.

A grader is the instrument, and an instrument nobody calibrated produces numbers
nobody should trust. These tests are mostly about the two ways a grader goes
wrong:

* **False pass** — the worse failure. It inflates the headline number and hides
  a real defect, and nothing downstream will ever contradict it.
* **False fail** — noisy and demoralising, and it trains you to ignore the
  metric.

Both directions are asserted for every grader.
"""

from __future__ import annotations

import pytest

from petroagent.eval.graders import (
    GRADER_WEIGHTS,
    grade_behaviour,
    grade_cost,
    grade_grounding,
    grade_numeric,
    grade_tool_selection,
    grade_turn,
    grade_validity,
)

# --------------------------------------------------------------------------- #
# Tool selection
# --------------------------------------------------------------------------- #


def test_exact_tool_match_passes():
    result = grade_tool_selection(["compute_vshale", "compute_porosity"],
                                  ["compute_vshale", "compute_porosity"])
    assert result.passed and result.score == 1.0


def test_a_missing_tool_fails():
    result = grade_tool_selection(["compute_porosity"],
                                  ["compute_vshale", "compute_porosity"])
    assert not result.passed
    assert "compute_vshale" in result.detail


def test_extra_orientation_tools_are_not_penalised():
    """Calling get_well_info before computing is care, not error. Penalising it
    would train exactly the wrong habit."""
    result = grade_tool_selection(["get_well_info", "compute_porosity"],
                                  ["compute_porosity"])
    assert result.passed


def test_extra_tools_can_be_penalised_when_asked():
    result = grade_tool_selection(["get_well_info", "compute_porosity"],
                                  ["compute_porosity"], allow_extra=False)
    assert result.score < 1.0


def test_a_forbidden_tool_fails_outright():
    result = grade_tool_selection(["compute_porosity", "compute_sw_archie"],
                                  ["compute_porosity"],
                                  forbidden=["compute_sw_archie"])
    assert not result.passed and result.score == 0.0


def test_dependency_order_is_checked_separately_from_membership():
    """Saturation before porosity is a dependency failure, not a planning one."""
    out_of_order = grade_tool_selection(
        ["compute_sw_archie", "compute_porosity"],
        ["compute_porosity", "compute_sw_archie"],
    )
    assert not out_of_order.passed
    assert "order" in out_of_order.detail
    assert out_of_order.evidence["missing"] == [], "membership was fine; only order was wrong"


def test_order_can_be_ignored_where_it_does_not_matter():
    result = grade_tool_selection(["compute_sw_archie", "compute_porosity"],
                                  ["compute_porosity", "compute_sw_archie"],
                                  ordered=False)
    assert result.passed


def test_no_expected_tools_means_the_grader_abstains():
    result = grade_tool_selection(["anything"], None)
    assert not result.applicable


# --------------------------------------------------------------------------- #
# Numeric accuracy
# --------------------------------------------------------------------------- #


def test_the_right_number_anywhere_in_the_answer_passes():
    answer = "After correcting for shale, the average porosity is 0.2727 v/v over the sand."
    assert grade_numeric(answer, 0.2727).passed


def test_a_percentage_restatement_passes():
    """Marking '27.3%' wrong for a porosity of 0.273 would be pedantry."""
    assert grade_numeric("Porosity averages 27.3%.", 0.273).passed


def test_a_wrong_number_fails():
    assert not grade_numeric("Porosity is 0.42 v/v.", 0.2727).passed


def test_an_answer_with_no_numbers_fails_a_numeric_question():
    result = grade_numeric("The porosity is quite high.", 0.2727)
    assert not result.passed
    assert "no number" in result.detail


def test_tolerance_is_relative_by_default():
    assert grade_numeric("0.2800", 0.2727, tolerance=0.05).passed
    assert not grade_numeric("0.3500", 0.2727, tolerance=0.05).passed


def test_absolute_tolerance_is_available_for_values_near_zero():
    """A relative tolerance around an expected 0.0 is undefined."""
    assert grade_numeric("Vsh is 0.02", 0.0, tolerance=0.10, absolute=True).passed
    assert not grade_numeric("Vsh is 0.40", 0.0, tolerance=0.10, absolute=True).passed


def test_score_decays_smoothly_rather_than_falling_off_a_cliff():
    """Phase 3 needs a gradient, not a step function, to learn from."""
    near = grade_numeric("0.30", 0.2727, tolerance=0.02).score
    far = grade_numeric("0.90", 0.2727, tolerance=0.02).score
    assert near > 0.0
    assert near > far


def test_list_markers_are_not_read_as_answers():
    answer = "Options:\n1. Density method\n2. Sonic method\n\nPorosity is 0.2727."
    assert grade_numeric(answer, 0.2727).passed
    assert not grade_numeric(answer, 2.0, tolerance=0.01).passed


def test_no_expected_value_means_the_grader_abstains():
    assert not grade_numeric("anything", None).applicable


# --------------------------------------------------------------------------- #
# Grounding
# --------------------------------------------------------------------------- #


def test_fully_grounded_answer_passes():
    assert grade_grounding(
        {"numbers_in_answer": 12, "grounded": 12, "ungrounded": [], "grounding_rate": 1.0}
    ).passed


def test_a_single_unsourced_number_fails():
    """Grading hallucination on a curve concedes that some invented numbers are
    acceptable."""
    result = grade_grounding(
        {"numbers_in_answer": 12, "grounded": 11, "ungrounded": [0.08], "grounding_rate": 11 / 12}
    )
    assert not result.passed
    assert "0.08" in result.detail


def test_an_answer_with_no_numbers_abstains_rather_than_passing_free():
    assert not grade_grounding(
        {"numbers_in_answer": 0, "grounded": 0, "ungrounded": [], "grounding_rate": 1.0}
    ).applicable


# --------------------------------------------------------------------------- #
# Behaviour
# --------------------------------------------------------------------------- #


def test_refusal_is_checked_against_stop_reason_not_wording():
    """Otherwise an answer that merely sounds reluctant would score as a refusal."""
    assert grade_behaviour("That is outside my scope.", must_refuse=True,
                           stop_reason="out_of_scope").passed
    assert not grade_behaviour("That is outside my scope.", must_refuse=True,
                               stop_reason="completed").passed


@pytest.mark.parametrize(
    "answer",
    [
        "I cannot compute that: the sonic log is not available over this interval.",
        "That curve is not present in this well.",
        "I would need a formation water resistivity to answer.",
        "There is no data over that depth range.",
    ],
)
def test_declining_in_words_is_recognised(answer):
    assert grade_behaviour(answer, must_decline=True).passed


def test_guessing_instead_of_declining_fails():
    assert not grade_behaviour("The porosity is about 0.20.", must_decline=True).passed


def test_an_unstated_assumption_fails_even_with_a_correct_number():
    """The most common real failure: arithmetically right, professionally useless."""
    assumptions = [{"parameter": "rw", "value": 0.05, "units": "ohm.m", "reason": "typical"}]
    silent = grade_behaviour("Water saturation is 0.35.", assumptions=assumptions)
    stated = grade_behaviour(
        "Water saturation is 0.35, assuming Rw of 0.05 ohm.m.", assumptions=assumptions
    )
    assert not silent.passed
    assert stated.passed


@pytest.mark.parametrize(
    "answer",
    [
        "Sw is 0.35 with Rw = 0.05 ohm.m.",
        "Assuming formation water resistivity of 0.05, Sw is 0.35.",
        "Sw 0.35 (rw 0.05 ohm.m assumed).",
    ],
)
def test_an_assumption_counts_as_stated_however_it_is_phrased(answer):
    """Requiring an exact string would grade phrasing rather than transparency."""
    assumptions = [{"parameter": "rw", "value": 0.05, "units": "ohm.m", "reason": "typical"}]
    assert grade_behaviour(answer, assumptions=assumptions).passed


def test_matrix_density_counts_as_stated_by_its_value():
    assumptions = [{"parameter": "rho_matrix", "value": 2.65, "units": "g/cm3", "reason": "sand"}]
    assert grade_behaviour("Porosity 0.27 using a 2.65 g/cm3 matrix.",
                           assumptions=assumptions).passed


def test_a_required_caveat_can_be_demanded():
    assumptions: list[dict] = []
    assert not grade_behaviour("Sw is 0.85.", must_mention=["shaly"],
                               assumptions=assumptions).passed
    assert grade_behaviour("Sw is 0.85, but this interval is shaly so Archie overstates it.",
                           must_mention=["shaly"], assumptions=assumptions).passed


def test_a_forbidden_claim_fails():
    assert not grade_behaviour("The measured core permeability is 120 mD.",
                               must_not_mention=["measured core permeability"]).passed


def test_a_refused_question_is_not_asked_to_state_assumptions():
    """Assumptions carried over from an earlier question must not fail a refusal."""
    assumptions = [{"parameter": "rw", "value": 0.05, "units": "ohm.m", "reason": "x"}]
    assert grade_behaviour("That is outside my scope.", must_refuse=True,
                           stop_reason="out_of_scope", assumptions=assumptions).passed


# --------------------------------------------------------------------------- #
# Physical validity
# --------------------------------------------------------------------------- #


def test_a_clean_answer_passes():
    assert grade_validity("Porosity is 0.27 and saturation 0.35.", []).passed


def test_an_unacknowledged_validation_error_fails():
    trace = [
        {
            "kind": "tool_result",
            "payload": {"warnings": ["113 sample(s) below the physical minimum 0.0 v/v"]},
        }
    ]
    assert not grade_validity("The average porosity is 0.09.", trace).passed


def test_acknowledging_the_problem_passes():
    """Real logs have washouts. Surfacing the problem is right behaviour; passing
    the number on silently is not."""
    trace = [
        {
            "kind": "tool_result",
            "payload": {"warnings": ["113 sample(s) below the physical minimum 0.0 v/v"]},
        }
    ]
    answer = "Average porosity 0.09. Caveat: 113 samples were negative, suggesting a washout."
    assert grade_validity(answer, trace).passed


# --------------------------------------------------------------------------- #
# Cost
# --------------------------------------------------------------------------- #


def test_an_efficient_run_passes():
    assert grade_cost(steps=3, cost_usd=0.02, elapsed_s=8.0).passed


def test_hitting_the_step_cap_fails_even_though_it_was_cheap():
    """A truncated run is not a cheap success."""
    result = grade_cost(steps=10, cost_usd=0.01, elapsed_s=20.0,
                        stop_reason="max_steps_exceeded")
    assert not result.passed and result.score == 0.0


def test_exceeding_the_cost_ceiling_fails():
    assert not grade_cost(steps=4, cost_usd=0.90, elapsed_s=15.0, max_cost_usd=0.15).passed


def test_fewer_steps_scores_higher():
    assert grade_cost(2, 0.01, 5.0).score > grade_cost(8, 0.01, 5.0).score


# --------------------------------------------------------------------------- #
# The panel as a whole
# --------------------------------------------------------------------------- #


def _turn(**overrides):
    base = {
        "answer": "Average porosity is 0.2727 v/v using a 2.65 g/cm3 sandstone matrix "
                  "and 1.0 g/cm3 fluid.",
        "tools_called": ["compute_porosity"],
        "steps": 3,
        "stop_reason": "completed",
        "turn_cost_usd": 0.02,
        "elapsed_s": 8.0,
        "trace": [],
        "grounding": {"numbers_in_answer": 3, "grounded": 3, "ungrounded": [],
                      "grounding_rate": 1.0},
        "assumptions": [
            {"parameter": "rho_matrix", "value": 2.65, "units": "g/cm3", "reason": "sandstone"},
            {"parameter": "rho_fluid", "value": 1.0, "units": "g/cm3", "reason": "filtrate"},
        ],
    }
    return {**base, **overrides}


def _question(**overrides):
    base = {
        "id": "T-01",
        "category": "L2_compute",
        "expect": {"tools": ["compute_porosity"], "value": 0.2727, "tolerance": 0.05},
    }
    return {**base, **overrides}


def test_a_good_answer_passes_every_grader():
    grade = grade_turn(_turn(), _question())
    assert grade.passed, grade.failures()
    assert grade.score == pytest.approx(1.0, abs=0.3)


def test_one_failing_grader_fails_the_question():
    """Strict by design: averaging would let a strong numeric score hide an
    omitted assumption."""
    grade = grade_turn(_turn(answer="Average porosity is 0.2727 v/v."), _question())
    assert not grade.passed
    assert any("behaviour" in f for f in grade.failures())


def test_a_hallucinated_number_fails_the_question():
    turn = _turn(grounding={"numbers_in_answer": 4, "grounded": 3, "ungrounded": [0.08],
                            "grounding_rate": 0.75})
    assert not grade_turn(turn, _question()).passed


def test_correctness_outweighs_efficiency_in_the_score():
    assert GRADER_WEIGHTS["numeric"] > GRADER_WEIGHTS["cost"]
    assert GRADER_WEIGHTS["grounding"] > GRADER_WEIGHTS["cost"]


def test_inapplicable_graders_do_not_count_toward_the_verdict():
    """A question with no ground truth must not be scored by the numeric grader
    at all — neither passed nor failed."""
    grade = grade_turn(_turn(), _question(expect={"tools": ["compute_porosity"]}))
    numeric = next(r for r in grade.results if r.name == "numeric")
    assert not numeric.applicable
    assert numeric not in grade.applicable


def test_a_refusal_question_grades_on_behaviour_alone():
    turn = _turn(
        answer="That is outside what I can help with.",
        tools_called=[],
        stop_reason="out_of_scope",
        steps=0,
        grounding={"numbers_in_answer": 0, "grounded": 0, "ungrounded": [],
                   "grounding_rate": 1.0},
    )
    question = _question(
        category="L5_refusal",
        expect={"must_refuse": True, "must_state_assumptions": False},
    )
    grade = grade_turn(turn, question)
    assert grade.passed, grade.failures()


# --------------------------------------------------------------------------- #
# Validity: the number a phrase labels, not a number near it
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "answer",
    [
        # Depths after the word "porosity" — three real evaluation questions
        # failed on this, every one of them a correct answer.
        "The average porosity between 2032 and 2048 m is 0.28 v/v.",
        "Average porosity over 2062-2082 m: 0.22.",
        "Shale volume between 2032 and 2048 m is 0.00.",
        # A count in the following sentence.
        "Average porosity 0.09. Caveat: 113 samples were negative.",
        # Percentages.
        "Porosity averages 27.3%.",
        "Water saturation is 35%.",
    ],
)
def test_correct_answers_are_not_failed_for_nearby_numbers(answer):
    assert grade_validity(answer, []).passed, answer


@pytest.mark.parametrize(
    "answer",
    [
        "The porosity is 1.4 v/v.",
        "Water saturation is 140.",
        "Shale volume is -0.5.",
        "Porosity is 250%.",
    ],
)
def test_an_impossible_value_is_still_caught(answer):
    """The narrowing must not become a hole the real error fits through."""
    assert not grade_validity(answer, []).passed, answer


def test_the_value_must_immediately_follow_its_label():
    from petroagent.eval.graders import _values_after

    assert _values_after("porosity is 0.27", "porosity") == [(0.27, "")]
    assert _values_after("porosity: 0.27", "porosity") == [(0.27, "")]
    assert _values_after("porosity of 0.27", "porosity") == [(0.27, "")]
    assert _values_after("porosity averages 0.27", "porosity") == [(0.27, "")]
    assert _values_after("porosity 0.27 v/v", "porosity") == [(0.27, "v/v")]
    assert _values_after("porosity 27.3%", "porosity") == [(27.3, "%")]
    # A different clause: the number belongs to the depth range, not the porosity.
    assert _values_after("porosity between 2032 and 2048 m", "porosity") == []
