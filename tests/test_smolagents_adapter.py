"""Tests for the smolagents adapter.

The claim under test is "the tool layer is framework-agnostic", and that claim
is easy to make and easy to be wrong about — the coupling is usually invisible
until something else tries to use it. These tests are the falsification attempt:
generate a smolagents tool set from the registry, run the same computations
through it, and check the answers match what the LangGraph path produces.
"""

from __future__ import annotations

import json

import pytest

from petroagent.adapters.smolagents_tools import _convert_inputs, build_smolagents_tools
from petroagent.core.io import WellStore
from petroagent.tools import REGISTRY, ResultStore, ToolContext

smolagents = pytest.importorskip("smolagents")


@pytest.fixture
def context(store_path):
    with WellStore.open(store_path) as wells:
        yield ToolContext(wells=wells, results=ResultStore())


@pytest.fixture
def tools(context):
    return {tool.name: tool for tool in build_smolagents_tools(context)}


# --------------------------------------------------------------------------- #
# Schema conversion
# --------------------------------------------------------------------------- #


def test_every_registry_tool_becomes_a_smolagents_tool(tools):
    assert set(tools) == set(REGISTRY.names())


def test_descriptions_are_carried_across_unchanged(tools):
    """The description is the interface. If the two surfaces drift, the same
    tool behaves differently depending on which framework called it."""
    for spec in REGISTRY:
        assert tools[spec.name].description == spec.description


def test_required_and_optional_arguments_are_distinguished():
    schema = {
        "type": "object",
        "properties": {
            "well": {"type": "string", "description": "Well name."},
            "top": {"type": "number", "description": "Top depth."},
        },
        "required": ["well"],
    }
    inputs = _convert_inputs(schema)
    assert inputs["well"]["nullable"] is False
    assert inputs["top"]["nullable"] is True


def test_enum_values_move_into_the_description():
    """smolagents has no enum concept, and the model reads the allowed values
    out of the description anyway."""
    schema = {
        "type": "object",
        "properties": {
            "method": {
                "type": "string",
                "enum": ["density", "sonic"],
                "description": "Porosity method.",
            }
        },
    }
    described = _convert_inputs(schema)["method"]["description"]
    assert "density" in described and "sonic" in described


def test_every_generated_input_has_a_type_and_a_description(tools):
    for tool in tools.values():
        for name, field in tool.inputs.items():
            assert field["type"], f"{tool.name}.{name}"
            assert field["description"], f"{tool.name}.{name}"


# --------------------------------------------------------------------------- #
# Execution
# --------------------------------------------------------------------------- #


def test_a_tool_runs_and_returns_the_same_envelope(tools):
    payload = json.loads(tools["list_wells"].forward())
    assert payload["ok"] is True
    assert payload["value"]["n_wells"] == 2


def test_omitted_arguments_do_not_override_tool_defaults(tools):
    """smolagents passes None for every argument the model left out. Forwarding
    those would turn an omitted `method` into None instead of "density" — and
    then eleven tools would each need to handle it."""
    with_none = json.loads(
        tools["compute_porosity"].forward(
            well="15/9-A1", top=2505.0, base=2515.0,
            method=None, lithology=None, rho_matrix=None, rho_fluid=None,
            vsh_result_id=None, phi_shale=None, zone=None,
        )
    )
    assert with_none["ok"] is True
    assert with_none["value"]["method"] == "density"
    assert with_none["value"]["statistics"]["mean"] == pytest.approx(0.27273, abs=1e-4)


def test_the_two_frameworks_compute_the_same_number(tools, context):
    """The actual claim: one tool layer, two bindings, identical results."""
    through_smolagents = json.loads(
        tools["compute_porosity"].forward(well="15/9-A1", top=2505.0, base=2515.0)
    )
    through_registry = REGISTRY.call(
        "compute_porosity",
        {"well": "15/9-A1", "top": 2505.0, "base": 2515.0},
        context=context,
    )
    assert (
        through_smolagents["value"]["statistics"]["mean"]
        == through_registry.value["statistics"]["mean"]
    )


def test_result_ids_chain_across_smolagents_calls(tools):
    first = json.loads(
        tools["compute_porosity"].forward(well="15/9-A1", top=2505.0, base=2515.0)
    )
    second = json.loads(
        tools["compute_sw_archie"].forward(
            phi_result_id=first["value"]["result_id"], rw=0.05
        )
    )
    assert second["ok"] is True
    assert second["value"]["statistics"]["mean"] == pytest.approx(0.1296, abs=1e-3)


def test_a_tool_failure_comes_back_as_data_not_an_exception(tools):
    payload = json.loads(tools["get_well_info"].forward(well="NO-SUCH-WELL"))
    assert payload["ok"] is False
    assert "15/9-A1" in payload["hint"]


def test_assumptions_are_still_recorded_through_this_path(context, tools):
    """The provenance machinery is in the tool layer, not the agent, so it must
    survive a different framework calling it."""
    tools["compute_porosity"].forward(well="15/9-A1", top=2505.0, base=2515.0)
    assert {a["parameter"] for a in context.assumptions} >= {"rho_matrix", "rho_fluid"}


def test_the_generated_tools_pass_smolagents_own_validation(tools):
    """smolagents validates name, description, inputs and output_type on
    construction. Building them at all is the test; this makes it explicit."""
    for tool in tools.values():
        tool.validate_arguments()
