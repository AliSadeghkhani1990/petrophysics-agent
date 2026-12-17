"""Tools 1-3: finding wells, inspecting them, and reading a raw curve.

These are the agent's orientation tools. Everything else assumes the agent
already knows which well it is working on and what is logged there, so the
descriptions below are written to make the *order* obvious: list, inspect, then
compute.
"""

from __future__ import annotations

import numpy as np

from petroagent.core.io import CURVE_UNITS, LITHOLOGY_NAMES, CurveNotFoundError
from petroagent.core.validate import validate_curve
from petroagent.tools._common import (
    INTERVAL_SCHEMA,
    interval_provenance,
    require_curve,
    resolve_interval,
    resolve_well,
)
from petroagent.tools.registry import (
    ToolContext,
    ToolError,
    ToolResult,
    summarise_array,
    tool,
)

# --------------------------------------------------------------------------- #


@tool(
    name="list_wells",
    description=(
        "List every well in the dataset with its logged depth range and which curves "
        "it has. Call this first when the user has not named a specific well, or when "
        "you need to check that a well name exists before using it."
    ),
    parameters={"type": "object", "properties": {}},
    needs_context=True,
    category="discovery",
)
def list_wells(context: ToolContext) -> ToolResult:
    wells = context.wells.list_wells()
    return ToolResult(
        ok=True,
        value={"n_wells": len(wells), "wells": wells},
        provenance={"source": context.wells.metadata.get("source", "unknown")},
    )


# --------------------------------------------------------------------------- #


@tool(
    name="get_well_info",
    description=(
        "Describe one well: its depth range, sampling interval, every available curve "
        "with units and data coverage, and its stratigraphic zones (formation tops). "
        "Call this before computing anything on a well you have not inspected yet — it "
        "tells you whether the curves your chosen method needs are actually present, "
        "and gives you the zone names you can pass to other tools instead of depths."
    ),
    parameters={
        "type": "object",
        "properties": {
            "well": {
                "type": "string",
                "description": "Well name, e.g. '35/11-11'. Use list_wells if unsure.",
            }
        },
        "required": ["well"],
    },
    needs_context=True,
    category="discovery",
)
def get_well_info(context: ToolContext, well: str) -> ToolResult:
    name = resolve_well(context, well)
    info = context.wells.well_info(name)

    warnings = []
    poor = [c["mnemonic"] for c in info["curves"] if c["coverage"] < 0.5]
    if poor:
        warnings.append(
            f"curves with under 50% coverage in this well: {', '.join(poor)} — "
            "results over intervals where they are null will be weakly supported"
        )

    return ToolResult(
        ok=True,
        value=info,
        provenance={"well": name},
        warnings=warnings,
    )


# --------------------------------------------------------------------------- #


@tool(
    name="load_curve",
    description=(
        "Read one raw log curve over an interval and return summary statistics plus a "
        "result_id referring to the stored curve. Use this to inspect a measured log "
        "(GR, RHOB, NPHI, RDEP, DTC, CALI, PEF, SP) before choosing interpretation "
        "parameters — for example, reading GR over a zone to decide sensible clean and "
        "shale endpoints. The full sample array is deliberately not returned; pass the "
        "result_id to other tools instead."
    ),
    parameters={
        "type": "object",
        "properties": {
            "well": {"type": "string", "description": "Well name, e.g. '35/11-11'."},
            "curve": {
                "type": "string",
                "description": (
                    "Curve mnemonic: GR, RHOB, NPHI, RDEP, RMED, DTC, DTS, PEF, CALI, "
                    "SP or DRHO. Use get_well_info to see which are present."
                ),
            },
            **INTERVAL_SCHEMA,
        },
        "required": ["well", "curve"],
    },
    needs_context=True,
    category="data",
)
def load_curve(
    context: ToolContext,
    well: str,
    curve: str,
    top: float | None = None,
    base: float | None = None,
    zone: str | None = None,
) -> ToolResult:
    name = resolve_well(context, well)
    top, base, description, warnings = resolve_interval(context, name, top, base, zone)

    mnemonic = curve.strip().upper()
    depth, values = require_curve(context, name, mnemonic, top, base)

    stored = context.results.put(
        quantity=mnemonic,
        well=name,
        depth=depth,
        values=values,
        units=CURVE_UNITS.get(mnemonic, "unknown"),
        provenance={"source": "measured log", "interval": description},
    )

    result = ToolResult(
        ok=True,
        value={
            "result_id": stored.result_id,
            "curve": mnemonic,
            "statistics": summarise_array(values),
        },
        units=stored.units,
        provenance=interval_provenance(name, description, top, base, values.size),
        warnings=warnings,
    )
    return result.add_validation(validate_curve(mnemonic, values))


# --------------------------------------------------------------------------- #


@tool(
    name="describe_lithology",
    description=(
        "Report the interpreted lithology composition over an interval, as the "
        "percentage of samples of each rock type (sandstone, shale, limestone, chalk, "
        "marl, coal and so on). Use this to check whether a zone is a plausible "
        "reservoir target before interpreting it, or to justify a choice of matrix "
        "density for porosity."
    ),
    parameters={
        "type": "object",
        "properties": {
            "well": {"type": "string", "description": "Well name, e.g. '35/11-11'."},
            **INTERVAL_SCHEMA,
        },
        "required": ["well"],
    },
    needs_context=True,
    category="data",
)
def describe_lithology(
    context: ToolContext,
    well: str,
    top: float | None = None,
    base: float | None = None,
    zone: str | None = None,
) -> ToolResult:
    name = resolve_well(context, well)
    top, base, description, warnings = resolve_interval(context, name, top, base, zone)

    try:
        depth, codes = context.wells.read_lithology(name, top=top, base=base)
    except (CurveNotFoundError, ValueError) as exc:
        raise ToolError(str(exc).strip('"')) from None

    step = float(np.median(np.diff(depth))) if depth.size > 1 else 0.0
    unique, counts = np.unique(codes, return_counts=True)

    composition = []
    for code, count in sorted(zip(unique, counts, strict=True), key=lambda p: -p[1]):
        if int(code) < 0:
            continue
        composition.append(
            {
                "lithology": LITHOLOGY_NAMES.get(int(code), f"code {int(code)}"),
                "fraction": round(float(count) / codes.size, 3),
                "thickness_m": round(float(count) * step, 1),
            }
        )

    return ToolResult(
        ok=True,
        value={"composition": composition, "n_samples": int(codes.size)},
        provenance=interval_provenance(name, description, top, base, codes.size),
        warnings=warnings,
    )
