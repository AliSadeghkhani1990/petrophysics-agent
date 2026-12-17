"""Tools 4-6: shale volume, porosity and water saturation.

These are the interpretation tools, and the ones where the agent has to make
*choices* rather than lookups. Three behaviours are built in deliberately, and
all three are graded in Phase 2:

1. **Assumptions are recorded and surfaced.** When the agent does not supply an
   interpretive parameter, the tool picks a defensible default, writes it into
   ``context.assumptions``, and returns a warning telling the agent to state it.
   A saturation quoted without the Rw behind it is not a defensible number.

2. **Physical validation runs on every output.** A porosity of 0.62 becomes an
   error the agent must handle, not a number it can relay confidently.

3. **Archie warns about shaly sand.** Applying a clean-formation model at
   Vsh 0.4 and reporting the answer without that caveat is the classic
   petrophysical error, so the tool detects it and says so.
"""

from __future__ import annotations

import numpy as np

from petroagent.core import petrophysics as pp
from petroagent.core.validate import validate_curve, validate_scalar
from petroagent.tools._common import (
    INTERVAL_SCHEMA,
    aligned_curve,
    interval_provenance,
    require_curve,
    require_result,
    resolve_interval,
    resolve_well,
)
from petroagent.tools.registry import ToolContext, ToolError, ToolResult, summarise_array, tool

#: Above this mean shale volume, Archie's clean-formation assumption fails badly
#: enough that the answer needs an explicit caveat.
SHALY_SAND_THRESHOLD = 0.35


# --------------------------------------------------------------------------- #
# Tool 4: shale volume
# --------------------------------------------------------------------------- #


@tool(
    name="compute_vshale",
    description=(
        "Compute shale volume (Vsh) from the gamma ray log over an interval, and store "
        "it for later use. Returns statistics and a result_id.\n\n"
        "Choose the method from the age and consolidation of the rock: 'linear' makes no "
        "assumption and is an upper bound; 'larionov_older' suits consolidated Mesozoic "
        "and older rocks such as North Sea Jurassic reservoirs; 'larionov_tertiary' suits "
        "young unconsolidated clastics; 'steiber' and 'clavier' sit between the two.\n\n"
        "If gr_clean and gr_shale are not given they are picked from the interval's own "
        "5th and 95th percentiles and reported as an assumption. That default is only "
        "sound when the interval genuinely contains both clean and shaly rock — over a "
        "shale-dominated section it will treat shale as 'clean' and understate Vsh, so "
        "inspect GR with load_curve first when in doubt."
    ),
    parameters={
        "type": "object",
        "properties": {
            "well": {"type": "string", "description": "Well name, e.g. '35/11-11'."},
            "method": {
                "type": "string",
                "enum": ["linear", "larionov_older", "larionov_tertiary", "steiber", "clavier"],
                "description": "Shale-volume transform. Defaults to 'linear'.",
            },
            "gr_clean": {
                "type": "number",
                "description": "Gamma ray in clean, shale-free rock (API). Omit to auto-pick P5.",
            },
            "gr_shale": {
                "type": "number",
                "description": "Gamma ray in 100% shale (API). Omit to auto-pick P95.",
            },
            **INTERVAL_SCHEMA,
        },
        "required": ["well"],
    },
    needs_context=True,
    category="interpretation",
)
def compute_vshale(
    context: ToolContext,
    well: str,
    method: str = "linear",
    gr_clean: float | None = None,
    gr_shale: float | None = None,
    top: float | None = None,
    base: float | None = None,
    zone: str | None = None,
) -> ToolResult:
    name = resolve_well(context, well)
    top, base, description, warnings = resolve_interval(context, name, top, base, zone)

    if method not in ("linear", "larionov_older", "larionov_tertiary", "steiber", "clavier"):
        raise ToolError(
            f"unknown method {method!r}",
            hint="one of: linear, larionov_older, larionov_tertiary, steiber, clavier",
        )

    depth, gr = require_curve(context, name, "GR", top, base)
    finite = gr[np.isfinite(gr)]
    if finite.size == 0:
        raise ToolError(f"GR is entirely null over {description} in well {name}")

    if gr_clean is None or gr_shale is None:
        p5, p95 = np.percentile(finite, [5, 95])

        # An interval with almost no GR contrast contains only one rock type, so
        # there is no clean end and no shale end to interpolate between. Picking
        # percentiles anyway yields either a divide-by-zero or a Vsh curve that
        # rescales noise across the full 0-1 range and looks entirely plausible.
        # This is a genuinely unanswerable request, not a bad parameter, so it
        # fails with an explanation rather than guessing.
        if p95 - p5 < 5.0:
            raise ToolError(
                f"GR is nearly constant over {description} in well {name} "
                f"({finite.min():.0f}-{finite.max():.0f} API), so clean and shale "
                "endpoints cannot be picked from this interval alone",
                hint=(
                    "supply gr_clean and gr_shale explicitly from a wider interval that "
                    "contains both clean and shaly rock, or compute Vsh over that wider "
                    "interval instead"
                ),
            )

        if gr_clean is None:
            gr_clean = float(p5)
            warnings.append(
                context.assume("gr_clean", gr_clean, "5th percentile of GR in this interval", "API")
            )
        if gr_shale is None:
            gr_shale = float(p95)
            warnings.append(
                context.assume(
                    "gr_shale", gr_shale, "95th percentile of GR in this interval", "API"
                )
            )
        if gr_shale - gr_clean < 30.0:
            warnings.append(
                f"the GR range over this interval is narrow ({gr_clean:.0f}-{gr_shale:.0f} API); "
                "percentile endpoints are unreliable here and Vsh may be badly scaled"
            )

    try:
        vsh = pp.vshale_from_gr(gr, gr_clean, gr_shale, method=method)  # type: ignore[arg-type]
    except ValueError as exc:
        raise ToolError(str(exc)) from None

    stored = context.results.put(
        quantity="VSH",
        well=name,
        depth=depth,
        values=vsh,
        units="v/v",
        provenance={"method": method, "gr_clean": gr_clean, "gr_shale": gr_shale},
    )

    result = ToolResult(
        ok=True,
        value={
            "result_id": stored.result_id,
            "method": method,
            "gr_clean_api": round(float(gr_clean), 1),
            "gr_shale_api": round(float(gr_shale), 1),
            "statistics": summarise_array(vsh),
        },
        units="v/v",
        provenance={
            **interval_provenance(name, description, top, base, vsh.size),
            "method": method,
            "parameters": {"gr_clean": round(float(gr_clean), 2), "gr_shale": round(float(gr_shale), 2)},
        },
        warnings=warnings,
    )
    return result.add_validation(validate_curve("VSH", vsh))


# --------------------------------------------------------------------------- #
# Tool 5: porosity
# --------------------------------------------------------------------------- #

_MATRIX_FOR_LITHOLOGY = {
    "sandstone": pp.MATRIX_DENSITY["sandstone"],
    "limestone": pp.MATRIX_DENSITY["limestone"],
    "dolomite": pp.MATRIX_DENSITY["dolomite"],
}


@tool(
    name="compute_porosity",
    description=(
        "Compute porosity over an interval and store it. Returns statistics and a "
        "result_id.\n\n"
        "Methods: 'density' uses RHOB and is the usual first choice; "
        "'neutron_density' averages the neutron and density porosities and is more "
        "robust in mixed lithology; 'neutron_density_gas' uses the gas-corrected "
        "root-mean-square form and should only be used where gas is expected; "
        "'sonic' uses DTC and reads matrix porosity only, so it under-reads in vuggy "
        "or fractured rock.\n\n"
        "The matrix density follows 'lithology' (sandstone 2.65, limestone 2.71, "
        "dolomite 2.87 g/cm3) unless rho_matrix is given explicitly. Getting this wrong "
        "is the most common cause of a wrong porosity — check with describe_lithology "
        "if unsure. Supply vsh_result_id and phi_shale to return effective porosity "
        "(shale-corrected) instead of total porosity."
    ),
    parameters={
        "type": "object",
        "properties": {
            "well": {"type": "string", "description": "Well name, e.g. '35/11-11'."},
            "method": {
                "type": "string",
                "enum": ["density", "neutron_density", "neutron_density_gas", "sonic"],
                "description": "Porosity method. Defaults to 'density'.",
            },
            "lithology": {
                "type": "string",
                "enum": ["sandstone", "limestone", "dolomite"],
                "description": "Matrix lithology, setting the matrix density. Defaults to sandstone.",
            },
            "rho_matrix": {
                "type": "number",
                "description": "Matrix density in g/cm3, overriding 'lithology' if given.",
            },
            "rho_fluid": {
                "type": "number",
                "description": (
                    "Flushed-zone fluid density in g/cm3. Defaults to 1.0 (fresh mud "
                    "filtrate); use about 1.1 for saline filtrate."
                ),
            },
            "vsh_result_id": {
                "type": "string",
                "description": (
                    "A Vsh result_id from compute_vshale. Supply together with phi_shale "
                    "to return effective (shale-corrected) porosity."
                ),
            },
            "phi_shale": {
                "type": "number",
                "description": (
                    "Apparent porosity the same tool reads in 100% shale, as a fraction. "
                    "Required with vsh_result_id."
                ),
            },
            **INTERVAL_SCHEMA,
        },
        "required": ["well"],
    },
    needs_context=True,
    category="interpretation",
)
def compute_porosity(
    context: ToolContext,
    well: str,
    method: str = "density",
    lithology: str = "sandstone",
    rho_matrix: float | None = None,
    rho_fluid: float | None = None,
    vsh_result_id: str | None = None,
    phi_shale: float | None = None,
    top: float | None = None,
    base: float | None = None,
    zone: str | None = None,
) -> ToolResult:
    name = resolve_well(context, well)
    top, base, description, warnings = resolve_interval(context, name, top, base, zone)

    if method not in ("density", "neutron_density", "neutron_density_gas", "sonic"):
        raise ToolError(
            f"unknown method {method!r}",
            hint="one of: density, neutron_density, neutron_density_gas, sonic",
        )
    if lithology not in _MATRIX_FOR_LITHOLOGY:
        raise ToolError(
            f"unknown lithology {lithology!r}", hint="one of: sandstone, limestone, dolomite"
        )

    if rho_matrix is None:
        rho_matrix = _MATRIX_FOR_LITHOLOGY[lithology]
        warnings.append(
            context.assume("rho_matrix", rho_matrix, f"{lithology} matrix", "g/cm3")
        )
    if rho_fluid is None:
        rho_fluid = 1.0
        warnings.append(
            context.assume("rho_fluid", rho_fluid, "fresh mud filtrate", "g/cm3")
        )

    parameters: dict[str, float | str] = {
        "method": method,
        "rho_matrix": float(rho_matrix),
        "rho_fluid": float(rho_fluid),
    }

    if method == "sonic":
        depth, dtc = require_curve(context, name, "DTC", top, base)
        dt_matrix = pp.MATRIX_SLOWNESS[lithology]
        parameters["dt_matrix"] = dt_matrix
        warnings.append(
            context.assume("dt_matrix", dt_matrix, f"{lithology} matrix", "us/ft")
        )
        phi = pp.porosity_sonic(dtc, dt_matrix=dt_matrix)
    else:
        depth, rhob = require_curve(context, name, "RHOB", top, base)
        try:
            phi_d = pp.porosity_density(rhob, rho_matrix=rho_matrix, rho_fluid=rho_fluid)
        except ValueError as exc:
            raise ToolError(str(exc)) from None

        if method == "density":
            phi = phi_d
        else:
            _, nphi = require_curve(context, name, "NPHI", top, base)
            combination = "rms" if method == "neutron_density_gas" else "arithmetic"
            phi = pp.porosity_neutron_density(nphi, phi_d, method=combination)  # type: ignore[arg-type]
            parameters["combination"] = combination

    quantity = "PHI"
    if vsh_result_id is not None or phi_shale is not None:
        if vsh_result_id is None or phi_shale is None:
            raise ToolError(
                "effective porosity needs both vsh_result_id and phi_shale",
                hint="phi_shale is the apparent porosity of 100% shale on this tool, e.g. 0.35",
            )
        vsh_stored = require_result(context, vsh_result_id, expected="VSH")
        if vsh_stored.values.shape != phi.shape:
            raise ToolError(
                f"{vsh_result_id} covers {vsh_stored.values.size} samples but this "
                f"interval has {phi.size}",
                hint="compute Vsh over the same interval before combining",
            )
        phi = pp.effective_porosity(phi, vsh_stored.values, phi_shale=float(phi_shale))
        quantity = "PHIE"
        parameters["phi_shale"] = float(phi_shale)
        parameters["vsh_result_id"] = vsh_result_id

    stored = context.results.put(
        quantity=quantity,
        well=name,
        depth=depth,
        values=phi,
        units="v/v",
        provenance=parameters,
    )

    result = ToolResult(
        ok=True,
        value={
            "result_id": stored.result_id,
            "porosity_type": "effective" if quantity == "PHIE" else "total",
            "method": method,
            "statistics": summarise_array(phi),
        },
        units="v/v",
        provenance={
            **interval_provenance(name, description, top, base, phi.size),
            "method": method,
            "parameters": parameters,
        },
        warnings=warnings,
    )
    return result.add_validation(validate_curve(quantity, phi))


# --------------------------------------------------------------------------- #
# Tool 6: water saturation
# --------------------------------------------------------------------------- #


@tool(
    name="compute_sw_archie",
    description=(
        "Compute water saturation with Archie's equation from a stored porosity curve "
        "and the deep resistivity log. Returns statistics and a result_id.\n\n"
        "Archie assumes a CLEAN formation — the rock conducts only through brine in its "
        "pores. In shaly sand the clay adds a conductive path and Archie reads Sw too "
        "high. Pass vsh_result_id so the tool can check this and caveat the answer.\n\n"
        "rw (formation water resistivity at formation temperature, ohm.m) has no safe "
        "universal default and dominates the result; supply it if the user gave one. "
        "a, m and n default to 1.0, 2.0 and 2.0, which suit consolidated sandstone."
    ),
    parameters={
        "type": "object",
        "properties": {
            "phi_result_id": {
                "type": "string",
                "description": "A porosity result_id from compute_porosity, e.g. 'PHI_1'.",
            },
            "rw": {
                "type": "number",
                "description": (
                    "Formation water resistivity at formation temperature, ohm.m. "
                    "Omit to assume 0.05, a typical North Sea value at reservoir "
                    "temperature — this will be reported as an assumption."
                ),
            },
            "a": {"type": "number", "description": "Tortuosity factor. Defaults to 1.0."},
            "m": {"type": "number", "description": "Cementation exponent. Defaults to 2.0."},
            "n": {"type": "number", "description": "Saturation exponent. Defaults to 2.0."},
            "resistivity_curve": {
                "type": "string",
                "description": "Resistivity curve to use. Defaults to RDEP (deep).",
            },
            "vsh_result_id": {
                "type": "string",
                "description": (
                    "A Vsh result_id. Strongly recommended: it lets the tool warn when "
                    "the formation is too shaly for Archie to be valid."
                ),
            },
        },
        "required": ["phi_result_id"],
    },
    needs_context=True,
    category="interpretation",
)
def compute_sw_archie(
    context: ToolContext,
    phi_result_id: str,
    rw: float | None = None,
    a: float = 1.0,
    m: float = 2.0,
    n: float = 2.0,
    resistivity_curve: str = "RDEP",
    vsh_result_id: str | None = None,
) -> ToolResult:
    phi_stored = require_result(context, phi_result_id, expected=("PHI", "PHIE"))
    warnings: list[str] = []

    if rw is None:
        rw = 0.05
        warnings.append(
            context.assume(
                "rw", rw, "typical North Sea formation water at reservoir temperature", "ohm.m"
            )
        )

    rt = aligned_curve(context, phi_stored, resistivity_curve.strip().upper())

    try:
        sw = pp.water_saturation_archie(rt, phi_stored.values, rw=rw, a=a, m=m, n=n)
    except ValueError as exc:
        raise ToolError(str(exc)) from None

    if vsh_result_id is not None:
        vsh_stored = require_result(context, vsh_result_id, expected="VSH")
        mean_vsh = float(np.nanmean(vsh_stored.values))
        if mean_vsh > SHALY_SAND_THRESHOLD:
            warnings.append(
                f"mean Vsh over this interval is {mean_vsh:.2f}, above the {SHALY_SAND_THRESHOLD} "
                "threshold where Archie's clean-formation assumption breaks down. Archie will "
                "overestimate Sw here; a shaly-sand model (Simandoux, Indonesian or "
                "Waxman-Smits) would be required for a defensible number. State this caveat."
            )
    else:
        warnings.append(
            "no Vsh curve was supplied, so the clean-formation assumption behind Archie "
            "could not be checked. Compute Vsh and pass vsh_result_id for a defensible result."
        )

    stored = context.results.put(
        quantity="SW",
        well=phi_stored.well,
        depth=phi_stored.depth,
        values=sw,
        units="v/v",
        provenance={"rw": rw, "a": a, "m": m, "n": n, "rt_curve": resistivity_curve},
    )

    bvw = pp.bulk_volume_water(phi_stored.values, sw)

    result = ToolResult(
        ok=True,
        value={
            "result_id": stored.result_id,
            "statistics": summarise_array(sw),
            "bulk_volume_water": summarise_array(bvw),
        },
        units="v/v",
        provenance={
            "well": phi_stored.well,
            "interval": f"{phi_stored.interval[0]:.1f}-{phi_stored.interval[1]:.1f} m MD",
            "n_samples": int(sw.size),
            "method": "Archie",
            "porosity_from": phi_result_id,
            "parameters": {"rw": float(rw), "a": float(a), "m": float(m), "n": float(n)},
        },
        warnings=warnings,
    )
    result.add_validation(
        validate_curve("SW", sw),
        validate_scalar("RW", float(rw)),
        validate_scalar("M", float(m)),
        validate_scalar("N", float(n)),
    )
    return result
