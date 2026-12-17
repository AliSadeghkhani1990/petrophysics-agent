"""Tools 7-8: net reservoir flagging and zone summaries.

These are the tools that produce the numbers a user actually asks for — net pay
thickness, net-to-gross, an interval summary. Everything before them is
preparation.
"""

from __future__ import annotations

import numpy as np

from petroagent.core import petrophysics as pp
from petroagent.core.io import LITHOLOGY_NAMES, CurveNotFoundError
from petroagent.tools._common import (
    INTERVAL_SCHEMA,
    interval_provenance,
    require_curve,
    require_result,
    resolve_interval,
    resolve_well,
)
from petroagent.tools.registry import ToolContext, ToolError, ToolResult, summarise_array, tool


@tool(
    name="flag_net_reservoir",
    description=(
        "Apply reservoir cut-offs to stored Vsh, porosity and (optionally) saturation "
        "curves, and report net thickness, net-to-gross and the flagged depth "
        "intervals.\n\n"
        "With sw_result_id supplied this is NET PAY — rock that can store and flow "
        "hydrocarbons. Without it, it is NET RESERVOIR — rock capable of storing and "
        "flowing regardless of what is in it. The result says which it computed; be "
        "precise about the distinction when reporting it.\n\n"
        "Cut-offs are field-specific and properly derived from core data. The defaults "
        "(Vsh 0.35, porosity 0.08, Sw 0.60) are conventional clastic starting values and "
        "are reported as assumptions — state them alongside any number you quote."
    ),
    parameters={
        "type": "object",
        "properties": {
            "vsh_result_id": {
                "type": "string",
                "description": "A Vsh result_id from compute_vshale.",
            },
            "phi_result_id": {
                "type": "string",
                "description": "A porosity result_id from compute_porosity.",
            },
            "sw_result_id": {
                "type": "string",
                "description": (
                    "A saturation result_id from compute_sw_archie. Supply this for net "
                    "PAY; omit it for net RESERVOIR."
                ),
            },
            "vsh_max": {
                "type": "number",
                "description": "Maximum shale volume to count as net. Defaults to 0.35.",
            },
            "phi_min": {
                "type": "number",
                "description": "Minimum porosity to count as net. Defaults to 0.08.",
            },
            "sw_max": {
                "type": "number",
                "description": "Maximum water saturation to count as pay. Defaults to 0.60.",
            },
            "min_thickness": {
                "type": "number",
                "description": (
                    "Minimum bed thickness in metres for an interval to be reported. "
                    "Defaults to 0.5 m; beds thinner than log resolution are not "
                    "meaningful."
                ),
            },
        },
        "required": ["vsh_result_id", "phi_result_id"],
    },
    needs_context=True,
    category="analysis",
)
def flag_net_reservoir(
    context: ToolContext,
    vsh_result_id: str,
    phi_result_id: str,
    sw_result_id: str | None = None,
    vsh_max: float | None = None,
    phi_min: float | None = None,
    sw_max: float | None = None,
    min_thickness: float = 0.5,
) -> ToolResult:
    vsh_stored = require_result(context, vsh_result_id, expected="VSH")
    phi_stored = require_result(context, phi_result_id, expected=("PHI", "PHIE"))
    warnings: list[str] = []

    if vsh_stored.values.shape != phi_stored.values.shape:
        raise ToolError(
            f"{vsh_result_id} has {vsh_stored.values.size} samples but {phi_result_id} "
            f"has {phi_stored.values.size}",
            hint="compute both curves over the same interval before combining them",
        )
    if vsh_stored.well != phi_stored.well:
        raise ToolError(
            f"{vsh_result_id} is from well {vsh_stored.well} but {phi_result_id} is from "
            f"{phi_stored.well}",
            hint="curves from different wells cannot be combined",
        )

    sw_values = None
    if sw_result_id is not None:
        sw_stored = require_result(context, sw_result_id, expected="SW")
        if sw_stored.values.shape != phi_stored.values.shape:
            raise ToolError(
                f"{sw_result_id} has {sw_stored.values.size} samples but the porosity "
                f"curve has {phi_stored.values.size}"
            )
        sw_values = sw_stored.values

    if vsh_max is None:
        vsh_max = 0.35
        warnings.append(context.assume("vsh_max", vsh_max, "conventional clastic cut-off", "v/v"))
    if phi_min is None:
        phi_min = 0.08
        warnings.append(context.assume("phi_min", phi_min, "conventional clastic cut-off", "v/v"))
    if sw_values is not None and sw_max is None:
        sw_max = 0.60
        warnings.append(context.assume("sw_max", sw_max, "conventional clastic cut-off", "v/v"))

    flag = pp.net_reservoir_flag(
        vsh_stored.values,
        phi_stored.values,
        sw_values,
        vsh_max=vsh_max,
        phi_min=phi_min,
        sw_max=sw_max if sw_values is not None else None,
    )

    depth = phi_stored.depth
    step = float(np.median(np.diff(depth))) if depth.size > 1 else 0.0
    gross = float(depth[-1] - depth[0]) + step
    net = float(flag.sum()) * step
    intervals = pp.flag_to_intervals(depth, flag, min_thickness=min_thickness)

    kind = "net pay" if sw_values is not None else "net reservoir"
    if net == 0.0:
        warnings.append(
            "no samples pass the cut-offs over this interval. Before reporting zero, "
            "check that the cut-offs and the interpretation parameters are appropriate "
            "for this rock — an unrepresentative GR endpoint or matrix density will "
            "produce a spurious zero."
        )

    cutoffs = {"vsh_max": float(vsh_max), "phi_min": float(phi_min)}
    if sw_values is not None:
        cutoffs["sw_max"] = float(sw_max)

    return ToolResult(
        ok=True,
        value={
            "kind": kind,
            "gross_thickness_m": round(gross, 2),
            "net_thickness_m": round(net, 2),
            "net_to_gross": round(net / gross, 3) if gross > 0 else 0.0,
            "n_intervals": len(intervals),
            "intervals": [
                {"top_m": round(t, 2), "base_m": round(b, 2), "thickness_m": round(b - t, 2)}
                for t, b in intervals[:20]
            ],
            "intervals_truncated": len(intervals) > 20,
            "average_over_net": {
                "porosity": _mean_over(phi_stored.values, flag),
                "vshale": _mean_over(vsh_stored.values, flag),
                "water_saturation": _mean_over(sw_values, flag) if sw_values is not None else None,
            },
        },
        units="m",
        provenance={
            "well": phi_stored.well,
            "interval": f"{depth[0]:.1f}-{depth[-1]:.1f} m MD",
            "n_samples": int(flag.size),
            "kind": kind,
            "cutoffs": cutoffs,
            "min_thickness_m": float(min_thickness),
            "inputs": {
                "vsh": vsh_result_id,
                "porosity": phi_result_id,
                "saturation": sw_result_id,
            },
        },
        warnings=warnings,
    )


def _mean_over(values: np.ndarray | None, flag: np.ndarray) -> float | None:
    if values is None or not flag.any():
        return None
    selected = values[flag]
    finite = selected[np.isfinite(selected)]
    return round(float(finite.mean()), 4) if finite.size else None


# --------------------------------------------------------------------------- #


@tool(
    name="summarize_zone",
    description=(
        "Summarise an interval without interpreting it: statistics for every logged "
        "curve, the lithology composition, and hole-quality indicators. Use this to get "
        "oriented before choosing an interpretation approach, or to answer a question "
        "about what a zone looks like rather than what its porosity is."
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
    category="analysis",
)
def summarize_zone(
    context: ToolContext,
    well: str,
    top: float | None = None,
    base: float | None = None,
    zone: str | None = None,
) -> ToolResult:
    name = resolve_well(context, well)
    top, base, description, warnings = resolve_interval(context, name, top, base, zone)

    curves: dict[str, dict] = {}
    depth = None
    for mnemonic in context.wells.curve_names(name):
        try:
            depth, values = require_curve(context, name, mnemonic, top, base)
        except ToolError:
            continue
        curves[mnemonic] = summarise_array(values)

    if depth is None:
        raise ToolError(f"no curves could be read over {description} in well {name}")

    step = float(np.median(np.diff(depth))) if depth.size > 1 else 0.0
    thickness = float(depth[-1] - depth[0]) + step

    composition = []
    try:
        _, codes = context.wells.read_lithology(name, top=top, base=base)
        unique, counts = np.unique(codes, return_counts=True)
        for code, count in sorted(zip(unique, counts, strict=True), key=lambda p: -p[1]):
            if int(code) < 0:
                continue
            composition.append(
                {
                    "lithology": LITHOLOGY_NAMES.get(int(code), f"code {int(code)}"),
                    "fraction": round(float(count) / codes.size, 3),
                }
            )
    except (CurveNotFoundError, ValueError):
        pass

    # Hole quality: a caliper well above bit size means the density log is
    # reading mud rather than rock, and any porosity from it is meaningless.
    hole_quality = None
    if "CALI" in curves:
        _, cali = require_curve(context, name, "CALI", top, base)
        finite = cali[np.isfinite(cali)]
        if finite.size:
            washout_fraction = float(np.mean(finite > np.nanmedian(finite) + 2.0))
            hole_quality = {
                "caliper_median_in": round(float(np.nanmedian(finite)), 2),
                "washout_fraction": round(washout_fraction, 3),
            }
            if washout_fraction > 0.1:
                warnings.append(
                    f"{washout_fraction:.0%} of this interval shows an enlarged borehole. "
                    "Density-derived porosity is unreliable where the hole is washed out."
                )

    return ToolResult(
        ok=True,
        value={
            "thickness_m": round(thickness, 2),
            "curves": curves,
            "lithology_composition": composition,
            "hole_quality": hole_quality,
        },
        provenance=interval_provenance(name, description, top, base, depth.size),
        warnings=warnings,
    )
