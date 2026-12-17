"""Helpers shared by the tool implementations.

Two jobs, both about removing a class of mistake rather than saving keystrokes:

* **Interval resolution.** Every analysis tool accepts either explicit
  ``top``/``base`` depths or a ``zone`` name. Resolving that in one place means
  the rules — and the error messages when it goes wrong — are identical across
  all ten tools.
* **Curve alignment.** Derived curves are handed between tools by ``result_id``.
  Combining one with a freshly-read log only makes sense if they sit on the same
  depth samples, so that is checked rather than assumed.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from petroagent.core.io import CurveNotFoundError, WellNotFoundError
from petroagent.tools.registry import StoredCurve, ToolContext, ToolError

__all__ = [
    "INTERVAL_SCHEMA",
    "resolve_well",
    "resolve_interval",
    "require_curve",
    "require_result",
    "aligned_curve",
    "interval_provenance",
]

#: Interval parameters, shared verbatim by every tool that operates on a depth
#: range. Defining them once keeps the wording identical across tools, which
#: matters more than it looks: inconsistent phrasing between two tools is a
#: direct cause of the model filling one of them incorrectly.
INTERVAL_SCHEMA: dict[str, dict[str, Any]] = {
    "top": {
        "type": "number",
        "description": (
            "Top of the interval in metres measured depth. Omit if using 'zone', "
            "or omit both to use the whole logged interval."
        ),
    },
    "base": {
        "type": "number",
        "description": (
            "Base of the interval in metres measured depth. Omit if using 'zone', "
            "or omit both to use the whole logged interval."
        ),
    },
    "zone": {
        "type": "string",
        "description": (
            "Stratigraphic zone name instead of explicit depths, e.g. 'Viking' or "
            "'VIKING GP.'. Use get_well_info to see which zones a well has. "
            "Ignored if 'top' and 'base' are given."
        ),
    },
}


def resolve_well(context: ToolContext, well: str) -> str:
    """Return the store's canonical spelling, or a ToolError naming the real wells.

    Tools use the canonical name from here onward so that provenance and result
    ids never carry whichever variant the model happened to type.
    """
    try:
        return context.wells.canonical_name(well)
    except WellNotFoundError:
        known = ", ".join(context.wells.well_names())
        raise ToolError(
            f"no well named {well!r} in the dataset",
            hint=f"available wells: {known}. Call list_wells to see them with their depth ranges.",
        ) from None


def resolve_interval(
    context: ToolContext,
    well: str,
    top: float | None,
    base: float | None,
    zone: str | None,
) -> tuple[float | None, float | None, str, list[str]]:
    """Turn ``top``/``base``/``zone`` into a concrete depth range.

    Explicit depths win over a zone name when both are given, because the more
    specific instruction should not be silently overridden — but the caller is
    told that the zone was ignored, so a confused request does not pass unnoticed.

    Returns ``(top, base, description, warnings)``. A ``None`` pair means the
    whole logged interval.
    """
    warnings: list[str] = []

    if top is not None and base is not None:
        if zone:
            warnings.append(
                f"both explicit depths and zone {zone!r} were given; the depths were used"
            )
        if top >= base:
            raise ToolError(
                f"top ({top} m) must be above base ({base} m)",
                hint="depths increase downward; top is the shallower value",
            )
        return float(top), float(base), f"{top:g}-{base:g} m MD", warnings

    if zone:
        found = context.wells.find_zone(well, zone)
        if found is None:
            available = ", ".join(
                z.name for z in context.wells.zones(well, kind="GROUP")
            ) or "none recorded"
            raise ToolError(
                f"no zone matching {zone!r} in well {well}",
                hint=f"zones in this well: {available}",
            )
        return (
            found.top,
            found.base,
            f"{found.name} ({found.top:.1f}-{found.base:.1f} m MD)",
            warnings,
        )

    if top is not None or base is not None:
        # One bound without the other is almost always a mistake rather than an
        # intentional open interval, so say so instead of quietly guessing.
        raise ToolError(
            "give both 'top' and 'base', or neither, or use 'zone'",
            hint="a single bound is ambiguous",
        )

    return None, None, "whole logged interval", warnings


def require_curve(
    context: ToolContext,
    well: str,
    mnemonic: str,
    top: float | None,
    base: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read a curve, converting store exceptions into agent-actionable ToolErrors."""
    try:
        return context.wells.read_curve(well, mnemonic, top=top, base=base)
    except CurveNotFoundError as exc:
        raise ToolError(
            str(exc).strip('"'),
            hint=(
                f"{mnemonic} is not logged in this well. Either choose a method that does "
                "not need it, or report that the question cannot be answered for this well."
            ),
        ) from None
    except ValueError as exc:
        raise ToolError(str(exc)) from None


def require_result(
    context: ToolContext,
    result_id: str,
    expected: str | tuple[str, ...] | None = None,
) -> StoredCurve:
    """Fetch a stored curve by id, optionally checking it is the right quantity.

    The quantity check catches a real and easy mistake: passing a ``VSH_1`` where
    a porosity was wanted. Both are dimensionless fractions in [0, 1], so nothing
    downstream would fail — the answer would simply be wrong.
    """
    stored = context.results.get(result_id)  # raises ToolError with the id list

    if expected is not None:
        wanted = (expected,) if isinstance(expected, str) else expected
        if stored.quantity not in wanted:
            available = ", ".join(
                r["result_id"] for r in context.results.describe()
                if r["quantity"] in wanted
            ) or "none — compute one first"
            raise ToolError(
                f"{result_id} holds {stored.quantity}, but this argument needs "
                f"{' or '.join(wanted)}",
                hint=f"suitable result ids: {available}",
            )
    return stored


def aligned_curve(
    context: ToolContext,
    stored: StoredCurve,
    mnemonic: str,
) -> np.ndarray:
    """Read a log curve on exactly the depth samples of a stored derived curve.

    Petrophysics is elementwise: a porosity and a resistivity must line up sample
    for sample. Rather than trusting that two reads produced the same axis, the
    depth vectors are compared and a mismatch is an error. A silent
    off-by-one-sample misalignment is the kind of bug that produces a plausible
    answer nobody can trace.
    """
    depth, values = require_curve(
        context, stored.well, mnemonic, float(stored.depth[0]), float(stored.depth[-1])
    )
    if depth.shape != stored.depth.shape or not np.allclose(depth, stored.depth, atol=1e-6):
        raise ToolError(
            f"{mnemonic} does not align with {stored.result_id} in well {stored.well}",
            hint="recompute the stored curve over the same interval",
        )
    return values


def interval_provenance(
    well: str,
    description: str,
    top: float | None,
    base: float | None,
    n_samples: int,
) -> dict[str, Any]:
    """The provenance fields every analysis tool reports identically."""
    return {
        "well": well,
        "interval": description,
        "top_m": None if top is None else round(float(top), 2),
        "base_m": None if base is None else round(float(base), 2),
        "n_samples": int(n_samples),
    }
