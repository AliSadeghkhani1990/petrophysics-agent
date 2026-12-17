"""smolagents adapter: the same eleven tools, a different agent framework.

Why a second framework at all
-----------------------------
Not to have two agents. There is one agent, in ``petroagent.agent``, and this
does not compete with it.

The point is falsifiable evidence that the registry really is framework-agnostic.
It is easy to *claim* a tool layer is portable and easy to be wrong, because the
coupling is usually invisible until you try. Eighty lines that generate a working
smolagents tool set from the same registry, tested against the same fixture,
either work or do not. They work, and the tests say so.

The practical value is real too. If LangGraph's API turns over — it has,
repeatedly — the blast radius is one adapter file rather than the whole project.

What is deliberately *not* claimed
----------------------------------
This is not a multi-agent system, and it should not be described as one. It is
one tool layer with two bindings.

Mapping notes
-------------
smolagents wants a ``Tool`` subclass per tool, with ``inputs`` as a flat dict of
``{name: {type, description, nullable}}`` — not JSON Schema. The conversion is
mechanical, with one wrinkle worth knowing: smolagents has no notion of an
optional argument, so every parameter our schema does not list as required is
marked ``nullable`` and dropped again before dispatch if the model passes
``None``. Without that, an omitted ``top`` arrives as ``None`` and overrides the
tool's own default.
"""

from __future__ import annotations

from typing import Any

from petroagent.tools import REGISTRY, ToolContext, ToolRegistry

__all__ = ["build_smolagents_tools", "SCHEMA_TYPE_MAP"]

#: JSON Schema type -> the vocabulary smolagents accepts.
SCHEMA_TYPE_MAP: dict[str, str] = {
    "string": "string",
    "number": "number",
    "integer": "integer",
    "boolean": "boolean",
    "array": "array",
    "object": "object",
    "null": "null",
}


def _convert_inputs(parameters: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Turn a JSON Schema properties block into smolagents ``inputs``."""
    required = set(parameters.get("required", []))
    inputs: dict[str, dict[str, Any]] = {}

    for name, schema in parameters.get("properties", {}).items():
        description = schema.get("description", "")
        if "enum" in schema:
            # smolagents has no enum concept, so the allowed values move into the
            # description — which is where the model reads them from anyway.
            description = f"{description} One of: {', '.join(map(str, schema['enum']))}."

        inputs[name] = {
            "type": SCHEMA_TYPE_MAP.get(schema.get("type", "string"), "string"),
            "description": description.strip(),
            "nullable": name not in required,
        }
    return inputs


def build_smolagents_tools(
    context: ToolContext,
    registry: ToolRegistry = REGISTRY,
) -> list[Any]:
    """Generate a smolagents ``Tool`` for every tool in the registry.

    Imported lazily so smolagents stays an optional dependency: the agent, the
    evaluation harness and the MCP server all work without it installed.
    """
    try:
        from smolagents import Tool
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "smolagents is not installed. Install it with: "
            'pip install "petroagent[smol]"'
        ) from exc

    tools: list[Any] = []

    for spec in registry:
        # A class per tool, built at runtime, because smolagents validates
        # required attributes in __init_subclass__ and therefore needs real
        # classes rather than instances configured after the fact.
        namespace = {
            "name": spec.name,
            "description": spec.description,
            "inputs": _convert_inputs(spec.parameters),
            "output_type": "string",
            "forward": _make_forward(spec, context, registry),
        }
        tool_class = type(f"Petro_{spec.name}", (Tool,), namespace)
        tools.append(tool_class())

    return tools


def _make_forward(spec: Any, context: ToolContext, registry: ToolRegistry) -> Any:
    """Build the callable smolagents invokes for one tool.

    smolagents inspects ``forward``'s signature and requires it to match
    ``inputs`` exactly — a bare ``**kwargs`` is rejected at class creation. Since
    these classes are generated at runtime from JSON Schema, the signature has to
    be synthesised too: ``__signature__`` is set explicitly, which is what
    ``inspect.signature`` reads, while the body stays generic.

    ``self`` is included in the synthesised signature because the validation runs
    against the *bound* method, and ``inspect.signature`` drops the first
    parameter when binding. Omitting it silently loses a real argument.
    """
    import inspect

    parameter_names = list(spec.parameters.get("properties", {}))

    def forward(self: Any, **kwargs: Any) -> str:
        # smolagents fills every declared argument, passing None for the ones the
        # model omitted. Forwarding those would override the tool's own defaults
        # — an omitted `method` would arrive as None instead of "density" — so
        # they are dropped here rather than handled in eleven places.
        arguments = {k: v for k, v in kwargs.items() if v is not None}
        result = registry.call(spec.name, arguments, context=context)
        return result.to_json()

    forward.__name__ = "forward"
    forward.__doc__ = spec.description
    forward.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        [inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
        + [
            inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=None)
            for name in parameter_names
        ]
    )
    return forward
