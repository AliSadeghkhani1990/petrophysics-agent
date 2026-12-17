"""Tests for the tool registry, result envelope and result store.

Most of these are about what happens when the *model* gets something wrong.
A model emitting a malformed tool call is not an exceptional condition, it is
the normal operating regime, and every one of those cases has to come back as a
usable result rather than an exception that ends the run.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from petroagent.core.validate import validate_curve
from petroagent.tools.registry import (
    ResultStore,
    ToolContext,
    ToolError,
    ToolRegistry,
    ToolResult,
    ToolSpec,
    summarise_array,
    tool,
)

SIMPLE_SCHEMA = {
    "type": "object",
    "properties": {
        "well": {"type": "string", "description": "Well name."},
        "top": {"type": "number", "description": "Top depth in metres."},
    },
    "required": ["well"],
}


@pytest.fixture
def registry() -> ToolRegistry:
    reg = ToolRegistry()

    @tool(
        name="echo",
        description="Echo the well name back.",
        parameters=SIMPLE_SCHEMA,
        registry=reg,
    )
    def _echo(well: str, top: float | None = None) -> ToolResult:
        return ToolResult(ok=True, value={"well": well, "top": top})

    return reg


# --------------------------------------------------------------------------- #
# ToolResult envelope
# --------------------------------------------------------------------------- #


def test_successful_result_serialises_value_not_error():
    payload = ToolResult(ok=True, value={"phi": 0.22}, units="v/v").to_dict()
    assert payload["ok"] is True
    assert payload["value"] == {"phi": 0.22}
    assert payload["units"] == "v/v"
    assert "error" not in payload


def test_failed_result_serialises_error_not_value():
    payload = ToolResult.failure("no such well", hint="try list_wells").to_dict()
    assert payload["ok"] is False
    assert payload["error"] == "no such well"
    assert payload["hint"] == "try list_wells"
    assert "value" not in payload


def test_json_keys_are_sorted_for_prompt_cache_stability():
    """Unstable key order changes the cached prefix bytes and silently costs money."""
    result = ToolResult(ok=True, value={"z": 1, "a": 2}, units="v/v")
    text = result.to_json()
    assert text == json.dumps(json.loads(text), sort_keys=True)
    assert text.index('"ok"') < text.index('"units"')


def test_numpy_scalars_are_coerced():
    result = ToolResult(ok=True, value={"n": np.int64(5), "mean": np.float64(0.22)})
    assert json.loads(result.to_json())["value"] == {"n": 5, "mean": 0.22}


def test_non_finite_floats_become_null_not_invalid_json():
    """NaN is not valid JSON; emitting it raw produces a payload the model cannot parse."""
    result = ToolResult(ok=True, value={"mean": np.float64(np.nan)})
    assert json.loads(result.to_json())["value"]["mean"] is None


def test_raw_array_in_a_result_is_refused_loudly():
    """The result_id indirection is a rule, not a convention — enforce it."""
    result = ToolResult(ok=True, value={"curve": np.arange(5.0)})
    with pytest.raises(TypeError, match="ResultStore"):
        result.to_json()


# --------------------------------------------------------------------------- #
# Validation integration
# --------------------------------------------------------------------------- #


def test_validation_warnings_are_duplicated_into_the_flat_list():
    """Structured block for graders, flat list for the model. Both are needed."""
    result = ToolResult(ok=True, value={"phi": 0.45})
    result.add_validation(validate_curve("PHI", [0.45]))
    assert result.ok
    assert result.validation[0]["severity"] == "warning"
    assert any("typical maximum" in w for w in result.warnings)


def test_validation_error_flips_the_result_to_failed():
    result = ToolResult(ok=True, value={"sw": 1.4})
    result.add_validation(validate_curve("SW", [1.4]))
    assert not result.ok
    assert "failed physical validation" in result.error


def test_clean_validation_adds_no_warnings():
    result = ToolResult(ok=True, value={"phi": 0.22})
    result.add_validation(validate_curve("PHI", [0.22]))
    assert result.ok
    assert result.warnings == []


# --------------------------------------------------------------------------- #
# ResultStore
# --------------------------------------------------------------------------- #


def test_result_ids_are_readable_and_sequential_per_quantity():
    store = ResultStore()
    depth = np.arange(10.0)
    a = store.put("PHI", "W1", depth, np.full(10, 0.2), "v/v")
    b = store.put("PHI", "W1", depth, np.full(10, 0.3), "v/v")
    c = store.put("VSH", "W1", depth, np.full(10, 0.1), "v/v")
    assert (a.result_id, b.result_id, c.result_id) == ("PHI_1", "PHI_2", "VSH_1")


def test_stored_curve_round_trips_unchanged():
    store = ResultStore()
    values = np.linspace(0.1, 0.3, 10)
    stored = store.put("PHI", "W1", np.arange(10.0), values, "v/v")
    np.testing.assert_allclose(store.get(stored.result_id).values, values)


def test_unknown_result_id_lists_what_is_available():
    """An agent told what exists recovers; one given a bare KeyError does not."""
    store = ResultStore()
    store.put("PHI", "W1", np.arange(3.0), np.zeros(3), "v/v")
    with pytest.raises(ToolError) as exc:
        store.get("PHI_9")
    assert "PHI_1" in (exc.value.hint or "")


def test_store_rejects_mismatched_depth_and_values():
    store = ResultStore()
    with pytest.raises(ValueError):
        store.put("PHI", "W1", np.arange(10.0), np.zeros(5), "v/v")


def test_describe_gives_the_agent_an_inventory():
    store = ResultStore()
    store.put("PHI", "W1", np.arange(2800.0, 2810.0), np.full(10, 0.2), "v/v")
    (item,) = store.describe()
    assert item["result_id"] == "PHI_1"
    assert item["interval_m"] == [2800.0, 2809.0]
    assert item["n_samples"] == 10


def test_clear_resets_ids():
    store = ResultStore()
    store.put("PHI", "W1", np.arange(3.0), np.zeros(3), "v/v")
    store.clear()
    assert len(store) == 0
    assert store.put("PHI", "W1", np.arange(3.0), np.zeros(3), "v/v").result_id == "PHI_1"


# --------------------------------------------------------------------------- #
# Array summarisation
# --------------------------------------------------------------------------- #


def test_summary_reports_percentiles_not_just_the_mean():
    summary = summarise_array(np.linspace(0.0, 1.0, 101))
    assert summary["p50"] == pytest.approx(0.5)
    assert summary["p10"] == pytest.approx(0.1)
    assert summary["p90"] == pytest.approx(0.9)


def test_summary_excludes_nulls_from_statistics_but_counts_them():
    summary = summarise_array(np.array([0.2, 0.2, np.nan, np.nan]))
    assert summary["n"] == 4
    assert summary["n_valid"] == 2
    assert summary["null_fraction"] == pytest.approx(0.5)
    assert summary["mean"] == pytest.approx(0.2)


def test_summary_of_an_all_null_interval_says_so():
    summary = summarise_array(np.array([np.nan, np.nan]))
    assert summary["n_valid"] == 0
    assert "no finite samples" in summary["note"]


def test_summary_is_json_serialisable():
    json.dumps(summarise_array(np.random.default_rng(0).normal(size=100)))


# --------------------------------------------------------------------------- #
# Schema discipline
# --------------------------------------------------------------------------- #


def test_parameter_without_a_description_is_rejected():
    """The description is the interface. An undescribed parameter is a broken tool."""
    with pytest.raises(ValueError, match="needs a description"):
        ToolSpec(
            name="bad",
            description="...",
            parameters={"type": "object", "properties": {"x": {"type": "number"}}},
            fn=lambda x: ToolResult(ok=True),
        )


def test_required_parameter_must_actually_be_defined():
    with pytest.raises(ValueError, match="not defined"):
        ToolSpec(
            name="bad",
            description="...",
            parameters={
                "type": "object",
                "properties": {"x": {"type": "number", "description": "x"}},
                "required": ["y"],
            },
            fn=lambda x: ToolResult(ok=True),
        )


def test_non_object_schema_is_rejected():
    with pytest.raises(ValueError, match="JSON object schema"):
        ToolSpec(
            name="bad",
            description="...",
            parameters={"type": "array", "properties": {}},
            fn=lambda: ToolResult(ok=True),
        )


def test_duplicate_registration_is_an_error(registry):
    with pytest.raises(ValueError, match="already registered"):
        registry.register(
            ToolSpec(name="echo", description="...", parameters=SIMPLE_SCHEMA, fn=lambda well: None)
        )


# --------------------------------------------------------------------------- #
# Schema export
# --------------------------------------------------------------------------- #


def test_anthropic_schema_shape(registry):
    (schema,) = registry.to_anthropic_schema()
    assert set(schema) == {"name", "description", "input_schema"}
    assert schema["name"] == "echo"


def test_openai_schema_shape(registry):
    (schema,) = registry.to_openai_schema()
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "echo"


def test_schema_export_is_deterministic(registry):
    """Reordering the tool block invalidates the prompt cache on every request."""

    @tool(name="alpha", description="a", parameters=SIMPLE_SCHEMA, registry=registry)
    def _alpha(well: str, top: float | None = None) -> ToolResult:
        return ToolResult(ok=True)

    first = json.dumps(registry.to_anthropic_schema(), sort_keys=True)
    second = json.dumps(registry.to_anthropic_schema(), sort_keys=True)
    assert first == second
    assert [s["name"] for s in registry.to_anthropic_schema()] == ["alpha", "echo"]


# --------------------------------------------------------------------------- #
# Dispatch: the model gets things wrong, and that must not end the run
# --------------------------------------------------------------------------- #


def test_valid_call_dispatches(registry):
    result = registry.call("echo", {"well": "15/9-F-11B", "top": 2800.0})
    assert result.ok
    assert result.value == {"well": "15/9-F-11B", "top": 2800.0}


def test_unknown_tool_returns_a_result_listing_real_tools(registry):
    result = registry.call("compute_porsity", {"well": "W1"})
    assert not result.ok
    assert "echo" in (result.hint or "")


def test_missing_required_argument_is_reported_not_raised(registry):
    result = registry.call("echo", {"top": 2800.0})
    assert not result.ok
    assert "well" in result.error


def test_unexpected_argument_is_reported_with_the_accepted_list(registry):
    result = registry.call("echo", {"well": "W1", "depth_from": 2800.0})
    assert not result.ok
    assert "depth_from" in result.error
    assert "top" in (result.hint or "")


def test_tool_error_inside_a_tool_becomes_a_failed_result(registry):
    @tool(
        name="missing_curve",
        description="Always fails.",
        parameters={"type": "object", "properties": {}},
        registry=registry,
    )
    def _missing() -> ToolResult:
        raise ToolError("curve DTS not present in this well", hint="available: GR, RHOB")

    result = registry.call("missing_curve", {})
    assert not result.ok
    assert "DTS" in result.error
    assert "GR" in (result.hint or "")


def test_a_genuine_bug_is_not_swallowed(registry):
    """A ValueError from inside a tool is a bug, and must not be dressed up as
    an ordinary failed result the agent will happily work around."""

    @tool(
        name="buggy",
        description="Raises a real bug.",
        parameters={"type": "object", "properties": {}},
        registry=registry,
    )
    def _buggy() -> ToolResult:
        raise ValueError("matrix density below fluid density")

    with pytest.raises(ValueError, match="matrix density"):
        registry.call("buggy", {})


def test_context_is_injected_and_not_exposed_to_the_model(registry):
    @tool(
        name="needs_context",
        description="Uses the context.",
        parameters={"type": "object", "properties": {}},
        needs_context=True,
        registry=registry,
    )
    def _needs_context(context: ToolContext) -> ToolResult:
        return ToolResult(ok=True, value={"n_stored": len(context.results)})

    spec = registry.get("needs_context")
    assert "context" not in spec.parameters["properties"], "context must be invisible to the model"

    context = ToolContext(wells=None, results=ResultStore())
    context.results.put("PHI", "W1", np.arange(3.0), np.zeros(3), "v/v")
    assert registry.call("needs_context", {}, context=context).value == {"n_stored": 1}


def test_model_cannot_smuggle_in_a_context_argument(registry):
    """The context carries the data source. A model able to set it could be
    talked into reading a different well than the user asked about."""

    @tool(
        name="context_user",
        description="Uses the context.",
        parameters={"type": "object", "properties": {}},
        needs_context=True,
        registry=registry,
    )
    def _context_user(context: ToolContext) -> ToolResult:
        return ToolResult(ok=True, value={"n_stored": len(context.results)})

    result = registry.call(
        "context_user", {"context": "anything"}, context=ToolContext(wells=None)
    )
    assert not result.ok
    assert "context" in result.error


def test_assumptions_are_recorded_with_a_reason(registry):
    """A parameter the tool chose must be retrievable, not just mentioned once."""
    context = ToolContext(wells=None)
    message = context.assume("rw", 0.05, "typical North Sea brine", "ohm.m")
    assert context.assumptions == [
        {"parameter": "rw", "value": 0.05, "units": "ohm.m", "reason": "typical North Sea brine"}
    ]
    assert "0.05 ohm.m" in message
    assert "state this in your answer" in message
