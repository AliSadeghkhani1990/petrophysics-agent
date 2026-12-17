"""petroagent.tools — the framework-agnostic tool layer.

Importing this package registers every tool in :data:`REGISTRY`. The submodule
imports below look unused and are not: each one runs its ``@tool`` decorators as
a side effect of import. Removing them empties the registry.
"""

from petroagent.tools import petro, plots, rocks, wells, zones  # noqa: F401
from petroagent.tools.registry import (
    REGISTRY,
    ResultStore,
    ToolContext,
    ToolError,
    ToolRegistry,
    ToolResult,
    ToolSpec,
    summarise_array,
    tool,
)

__all__ = [
    "REGISTRY",
    "ResultStore",
    "ToolContext",
    "ToolError",
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
    "summarise_array",
    "tool",
]
