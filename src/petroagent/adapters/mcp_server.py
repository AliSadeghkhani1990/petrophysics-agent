"""MCP server: the same eleven tools, over a standard protocol.

What MCP is for
---------------
The tool registry in this project is useful to *this* agent. The Model Context
Protocol makes it useful to any client that speaks it — Claude Desktop, an IDE,
another team's agent — without any of them importing this package or knowing
Python.

The alternative is what everyone did before: each application reimplements an
integration for each tool provider, and the work is N x M. MCP makes it N + M.
That is the entire argument, and it is the same argument as any wire protocol.

Why this file is short
----------------------
Roughly a hundred lines, because the framework-agnostic registry did the work
already. The tool definitions, their JSON schemas and the argument validation
all exist; this exposes them over stdio. Had the tools been written as LangGraph
tools, this would have been a rewrite.

That is the concrete payoff of the layering decision made in Phase 1b, and it is
worth pointing at rather than asserting.

Running it
----------
::

    petroagent-mcp                          # stdio, for a local client
    python -m petroagent.adapters.mcp_server

Claude Desktop configuration::

    {
      "mcpServers": {
        "petroagent": {
          "command": "petroagent-mcp",
          "args": ["--store", "D:/dev/petrophysics-agent/data/processed/wells.h5"]
        }
      }
    }
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import mcp_types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from petroagent.core.io import WellStore
from petroagent.tools import REGISTRY, ResultStore, ToolContext

SERVER_NAME = "petroagent"
SERVER_VERSION = "0.1.0"

INSTRUCTIONS = """\
Petrophysical analysis over well-log data from the Norwegian Continental Shelf.

Work in this order: list_wells to see what exists, get_well_info to check which
curves a well has, then the computation tools. Shale volume, porosity and
saturation each return a result_id that the next tool consumes — pass the id
rather than recomputing.

Every result carries a `warnings` list and a `validation` block. Parameters the
tools assumed on your behalf, formations too shaly for Archie to be valid, and
physically impossible values all appear there, and all of them belong in any
answer you build from the result.
"""


def build_server(store_path: Path) -> tuple[Server, Any]:
    """Wire the registry up to an MCP server.

    Returns the server and the open well store, so the caller can close it.

    One store and one result store for the process, shared by every client
    session. That is right for a single-user local server and would not be for a
    hosted one — result ids are process-global, so two concurrent sessions would
    see each other's curves. Said plainly here rather than discovered later.
    """
    store_cm = WellStore.open(store_path)
    wells = store_cm.__enter__()
    context = ToolContext(wells=wells, results=ResultStore())

    async def on_list_tools(ctx: Any, params: Any) -> types.ListToolsResult:
        return types.ListToolsResult(
            tools=[
                types.Tool(
                    name=spec.name,
                    description=spec.description,
                    input_schema=spec.parameters,
                )
                for spec in REGISTRY
            ]
        )

    async def on_call_tool(
        ctx: Any, params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        result = REGISTRY.call(params.name, dict(params.arguments or {}), context=context)
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=result.to_json())],
            is_error=not result.ok,
        )

    server = Server(
        SERVER_NAME,
        version=SERVER_VERSION,
        instructions=INSTRUCTIONS,
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
    )
    return server, store_cm


async def serve(store_path: Path) -> None:
    server, store_cm = build_server(store_path)
    try:
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())
    finally:
        store_cm.__exit__(None, None, None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--store", default="data/processed/wells.h5", help="path to the HDF5 well store"
    )
    parser.add_argument(
        "--describe", action="store_true",
        help="print the tool manifest as JSON and exit, without starting the server",
    )
    args = parser.parse_args(argv)

    store_path = Path(args.store)

    if args.describe:
        # Lets you check what a client would see without speaking the protocol.
        manifest = {
            "server": {"name": SERVER_NAME, "version": SERVER_VERSION},
            "tools": [
                {
                    "name": spec.name,
                    "description": spec.description,
                    "inputSchema": spec.parameters,
                }
                for spec in REGISTRY
            ],
        }
        print(json.dumps(manifest, indent=2))
        return 0

    if not store_path.exists():
        # stderr, not stdout: stdout is the protocol channel, and printing to it
        # corrupts the stream in a way the client reports as a parse error rather
        # than a missing file.
        print(
            f"No well store at {store_path}. Run scripts/fetch_data.py then "
            "scripts/build_store.py, or pass --store.",
            file=sys.stderr,
        )
        return 1

    asyncio.run(serve(store_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
