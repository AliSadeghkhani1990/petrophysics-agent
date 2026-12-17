"""Tests for the MCP server.

The important one spawns the server as a subprocess and talks to it over stdio
with a real MCP client — a full handshake, `tools/list` and `tools/call` over the
wire. Calling the handler functions directly would test the adapter but not the
thing that actually breaks: a server that imports fine and then fails to speak
the protocol, or that writes something to stdout and corrupts the stream.

That test is marked ``slow`` because it starts a process. Everything else here
runs in milliseconds against the handlers.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from petroagent.adapters.mcp_server import INSTRUCTIONS, build_server, main
from petroagent.tools import REGISTRY

# --------------------------------------------------------------------------- #
# The manifest
# --------------------------------------------------------------------------- #


def test_describe_prints_a_manifest_without_starting_a_server(capsys):
    assert main(["--describe"]) == 0
    manifest = json.loads(capsys.readouterr().out)

    assert manifest["server"]["name"] == "petroagent"
    assert len(manifest["tools"]) == len(REGISTRY)


def test_the_manifest_carries_the_same_schemas_the_agent_uses(capsys):
    """The point of the framework-agnostic registry: one definition, several
    surfaces. If these ever diverge, an MCP client and the agent are using
    different tools under the same names."""
    main(["--describe"])
    manifest = json.loads(capsys.readouterr().out)

    by_name = {t["name"]: t for t in manifest["tools"]}
    for spec in REGISTRY:
        assert by_name[spec.name]["description"] == spec.description
        assert by_name[spec.name]["inputSchema"] == spec.parameters


def test_instructions_tell_a_client_how_to_sequence_the_tools():
    assert "result_id" in INSTRUCTIONS
    assert "warnings" in INSTRUCTIONS


def test_a_missing_store_fails_on_stderr_not_stdout(capsys, tmp_path):
    """stdout is the protocol channel. Writing a friendly error there corrupts
    the stream, and the client reports a parse error rather than a missing file."""
    assert main(["--store", str(tmp_path / "nope.h5")]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "No well store" in captured.err


# --------------------------------------------------------------------------- #
# The handlers
# --------------------------------------------------------------------------- #


@pytest.fixture
def server_and_store(store_path):
    server, store_cm = build_server(store_path)
    yield server
    store_cm.__exit__(None, None, None)


@pytest.mark.anyio
async def test_list_tools_returns_every_registered_tool(server_and_store):
    handler = server_and_store.get_request_handler("tools/list").handler
    result = await handler(None, None)
    assert {t.name for t in result.tools} == set(REGISTRY.names())


@pytest.mark.anyio
async def test_call_tool_returns_the_envelope_as_json(server_and_store):
    import mcp_types as types

    handler = server_and_store.get_request_handler("tools/call").handler
    result = await handler(
        None, types.CallToolRequestParams(name="list_wells", arguments={})
    )
    assert not result.is_error
    payload = json.loads(result.content[0].text)
    assert payload["ok"] is True
    assert payload["value"]["n_wells"] == 2


@pytest.mark.anyio
async def test_a_failed_tool_is_flagged_as_an_error_but_still_returns_data(server_and_store):
    """is_error tells the client something went wrong; the body still explains
    what, so the client can adapt rather than just report a failure."""
    import mcp_types as types

    handler = server_and_store.get_request_handler("tools/call").handler
    result = await handler(
        None, types.CallToolRequestParams(name="get_well_info", arguments={"well": "NOPE"})
    )
    assert result.is_error
    payload = json.loads(result.content[0].text)
    assert payload["ok"] is False
    assert "15/9-A1" in payload["hint"]


@pytest.mark.anyio
async def test_result_ids_persist_across_calls_in_one_session(server_and_store):
    """The chaining that makes multi-step work possible has to survive the
    protocol boundary, not just work in-process."""
    import mcp_types as types

    handler = server_and_store.get_request_handler("tools/call").handler

    first = await handler(
        None,
        types.CallToolRequestParams(
            name="compute_porosity",
            arguments={"well": "15/9-A1", "top": 2505.0, "base": 2515.0},
        ),
    )
    result_id = json.loads(first.content[0].text)["value"]["result_id"]

    second = await handler(
        None,
        types.CallToolRequestParams(
            name="compute_sw_archie", arguments={"phi_result_id": result_id, "rw": 0.05}
        ),
    )
    payload = json.loads(second.content[0].text)
    assert payload["ok"] is True
    assert payload["value"]["statistics"]["mean"] == pytest.approx(0.1296, abs=1e-3)


# --------------------------------------------------------------------------- #
# Over the wire
# --------------------------------------------------------------------------- #


@pytest.mark.slow
@pytest.mark.anyio
async def test_a_real_client_can_handshake_list_and_call(store_path):
    """The test that would catch a server which imports fine and then cannot
    speak the protocol."""
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "petroagent.adapters.mcp_server", "--store", str(store_path)],
    )

    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()

        listed = await session.list_tools()
        assert {t.name for t in listed.tools} == set(REGISTRY.names())

        called = await session.call_tool("list_wells", {})
        payload = json.loads(called.content[0].text)
        assert payload["ok"] is True
        assert payload["value"]["n_wells"] == 2


@pytest.mark.slow
def test_the_server_writes_nothing_to_stdout_before_the_handshake(store_path):
    """Any stray print corrupts the protocol stream. Start the server, send
    nothing, close its input, and require stdout to be empty."""
    process = subprocess.run(
        [sys.executable, "-m", "petroagent.adapters.mcp_server", "--store", str(store_path)],
        input=b"",
        capture_output=True,
        timeout=60,
    )
    assert process.stdout == b"", f"server wrote to stdout: {process.stdout[:200]!r}"
