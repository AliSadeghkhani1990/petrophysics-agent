"""Tool 9: permeability estimation from log-derived porosity.

Deliberately not a lookup against a core database. There is no open core dataset
matched to these wells, and fabricating one would be worse than useless — a
reviewer who asked where the core data came from would get an answer nobody
wants to give.

Instead this runs published empirical correlations and, by default, runs all
three and reports the spread. That is the honest way to present a log-derived
permeability: for a 20% porosity sand at Swirr 0.25 the three methods here differ
by nearly a factor of two on inputs that are known exactly. Quoting a single
value to three significant figures would misrepresent what the number is.
"""

from __future__ import annotations

import numpy as np

from petroagent.core import petrophysics as pp
from petroagent.tools._common import require_result
from petroagent.tools.registry import ToolContext, ToolError, ToolResult, summarise_array, tool

METHOD_REFERENCES = {
    "timur": "Timur (1968), fitted to 155 North American sandstone core samples",
    "coates": "Coates free-fluid form, based on the free-to-bound fluid ratio",
    "morris_biggs": "Morris & Biggs (1967), with separate oil and gas constants",
}


@tool(
    name="estimate_permeability",
    description=(
        "Estimate permeability in millidarcies from a stored porosity curve and an "
        "irreducible water saturation, using published empirical correlations (Timur, "
        "Coates, Morris-Biggs). By default all three are run and the spread is "
        "reported.\n\n"
        "Permeability CANNOT be measured by a wireline log — these are correlations "
        "fitted to particular sets of core, and they routinely disagree by a factor of "
        "two or more. Report the range, not a single figure, and say the estimate is "
        "log-derived.\n\n"
        "IMPORTANT: swirr is IRREDUCIBLE water saturation — the water that will not "
        "move — not the Sw computed by Archie. In a transition zone Sw is much higher "
        "than Swirr, and substituting one for the other makes the permeability far too "
        "low."
    ),
    parameters={
        "type": "object",
        "properties": {
            "phi_result_id": {
                "type": "string",
                "description": "A porosity result_id from compute_porosity, e.g. 'PHI_1'.",
            },
            "swirr": {
                "type": "number",
                "description": (
                    "Irreducible water saturation as a fraction, e.g. 0.25. Omit to "
                    "assume 0.25, which will be reported as an assumption."
                ),
            },
            "method": {
                "type": "string",
                "enum": ["all", "timur", "coates", "morris_biggs"],
                "description": "Correlation to use. Defaults to 'all', which reports the spread.",
            },
            "fluid": {
                "type": "string",
                "enum": ["oil", "gas"],
                "description": "Hydrocarbon type, used only by Morris-Biggs. Defaults to oil.",
            },
        },
        "required": ["phi_result_id"],
    },
    needs_context=True,
    category="analysis",
)
def estimate_permeability(
    context: ToolContext,
    phi_result_id: str,
    swirr: float | None = None,
    method: str = "all",
    fluid: str = "oil",
) -> ToolResult:
    phi_stored = require_result(context, phi_result_id, expected=("PHI", "PHIE"))
    warnings: list[str] = []

    if method not in ("all", *pp.PERMEABILITY_METHODS):
        raise ToolError(
            f"unknown method {method!r}",
            hint="one of: all, timur, coates, morris_biggs",
        )
    if fluid not in ("oil", "gas"):
        raise ToolError(f"fluid must be 'oil' or 'gas', got {fluid!r}")

    if swirr is None:
        swirr = 0.25
        warnings.append(
            context.assume(
                "swirr", swirr, "typical irreducible saturation for a clean sandstone", "v/v"
            )
        )
    if not 0.0 < swirr < 1.0:
        raise ToolError(f"swirr must be between 0 and 1, got {swirr}")

    phi = phi_stored.values
    wanted = list(pp.PERMEABILITY_METHODS) if method == "all" else [method]

    results: dict[str, dict] = {}
    geometric_means: list[float] = []
    for name in wanted:
        if name == "morris_biggs":
            k = pp.permeability_morris_biggs(phi, swirr, fluid=fluid)  # type: ignore[arg-type]
        else:
            k = pp.PERMEABILITY_METHODS[name](phi, swirr)

        finite = k[np.isfinite(k) & (k > 0)]
        stored = context.results.put(
            quantity=f"PERM_{name.upper()}",
            well=phi_stored.well,
            depth=phi_stored.depth,
            values=k,
            units="mD",
            provenance={"method": name, "swirr": swirr, "porosity_from": phi_result_id},
        )
        # Permeability spans orders of magnitude, so the geometric mean is the
        # meaningful average. An arithmetic mean is dominated by the single best
        # sample and overstates the interval badly.
        geo = float(np.exp(np.mean(np.log(finite)))) if finite.size else float("nan")
        if np.isfinite(geo):
            geometric_means.append(geo)

        results[name] = {
            "result_id": stored.result_id,
            "geometric_mean_mD": round(geo, 2) if np.isfinite(geo) else None,
            "statistics": summarise_array(k, decimals=2),
            "reference": METHOD_REFERENCES[name],
        }

    spread = None
    if len(geometric_means) > 1:
        low, high = min(geometric_means), max(geometric_means)
        spread = {
            "low_mD": round(low, 2),
            "high_mD": round(high, 2),
            "ratio": round(high / low, 2) if low > 0 else None,
        }
        if low > 0 and high / low > 3.0:
            warnings.append(
                f"the three correlations disagree by a factor of {high / low:.1f} "
                f"({low:.0f}-{high:.0f} mD). Report this as a range, not a single value."
            )

    warnings.append(
        "permeability is not measured by any wireline log; these are empirical "
        "correlations and should be described as estimates, ideally calibrated to core."
    )

    return ToolResult(
        ok=True,
        value={"methods": results, "spread": spread, "swirr_used": float(swirr)},
        units="mD",
        provenance={
            "well": phi_stored.well,
            "interval": f"{phi_stored.interval[0]:.1f}-{phi_stored.interval[1]:.1f} m MD",
            "n_samples": int(phi.size),
            "porosity_from": phi_result_id,
            "parameters": {"swirr": float(swirr), "fluid": fluid, "method": method},
            "averaging": "geometric mean (permeability spans orders of magnitude)",
        },
        warnings=warnings,
    )
