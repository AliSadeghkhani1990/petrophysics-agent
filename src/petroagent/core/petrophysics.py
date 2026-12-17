"""Deterministic petrophysical calculations over well-log arrays.

This module is the ground floor of the project: pure NumPy, no LLM, no agent, no
I/O. Everything above it (tools, adapters, the agent graph) is a wrapper. It can
be unit-tested against hand-worked values with no API key and no network, and it
is the only place a petrophysical formula is allowed to live.

Conventions
-----------
* All functions are elementwise over 1-D arrays and preserve ``NaN``. Well logs
  are full of nulls (washouts, casing, tool failures) and silently substituting
  zero for a null is how you get a net-pay number that is confidently wrong.
* Depths are in metres, densities in g/cm3, sonic slowness in us/ft, resistivity
  in ohm.m, gamma ray in API. Curve units are checked at the I/O boundary
  (``core/io.py``), not here.
* Nothing here clips silently *and* quietly. Where a result is clipped to a
  physical bound, the function says so in its docstring and
  ``core.validate`` reports how much clipping occurred.

References for the empirical relationships are given per function. They are all
standard published forms; the point of citing them is that in a technical review
the question is never "does your code run", it is "why that transform".
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "MATRIX_DENSITY",
    "MATRIX_SLOWNESS",
    "gamma_ray_index",
    "vshale_from_gr",
    "porosity_density",
    "porosity_sonic",
    "porosity_neutron_density",
    "shale_correct_porosity",
    "effective_porosity",
    "water_saturation_archie",
    "bulk_volume_water",
    "net_reservoir_flag",
    "flag_to_intervals",
    "permeability_timur",
    "permeability_coates",
    "permeability_morris_biggs",
    "PERMEABILITY_METHODS",
]

# --------------------------------------------------------------------------- #
# Reference constants
# --------------------------------------------------------------------------- #

#: Matrix (grain) densities, g/cm3. Standard log-analysis values.
MATRIX_DENSITY: dict[str, float] = {
    "sandstone": 2.65,
    "limestone": 2.71,
    "dolomite": 2.87,
    "anhydrite": 2.98,
}

#: Matrix compressional slowness, us/ft (Wyllie time-average matrix values).
MATRIX_SLOWNESS: dict[str, float] = {
    "sandstone": 55.5,
    "limestone": 47.6,
    "dolomite": 43.5,
}

#: Fluid slowness in the flushed zone, us/ft.
FLUID_SLOWNESS: float = 189.0

VshMethod = Literal["linear", "larionov_tertiary", "larionov_older", "clavier", "steiber"]
NDPorosityMethod = Literal["arithmetic", "rms"]


def _as_float_array(x: ArrayLike) -> NDArray[np.float64]:
    """Coerce to a float64 array so integer inputs cannot silently truncate."""
    return np.asarray(x, dtype=np.float64)


# --------------------------------------------------------------------------- #
# Shale volume
# --------------------------------------------------------------------------- #


def gamma_ray_index(
    gr: ArrayLike,
    gr_clean: float,
    gr_shale: float,
) -> NDArray[np.float64]:
    """Gamma ray index ``IGR``, the linear interpolation between two endpoints.

    ``IGR = (GR - GR_clean) / (GR_shale - GR_clean)``, clipped to ``[0, 1]``.

    The endpoints are an interpretive choice, not a measurement: they are picked
    off the GR histogram for the interval of interest (commonly the 5th and 95th
    percentiles, sometimes the cleanest sand and the thickest shale). Picking
    them over the wrong interval is the single most common way a shale volume
    curve goes wrong, which is why they are required arguments here rather than
    defaulted.

    Parameters
    ----------
    gr
        Gamma ray, API units.
    gr_clean
        GR reading in clean (shale-free) formation, API.
    gr_shale
        GR reading in 100% shale, API.

    Returns
    -------
    ndarray
        ``IGR`` in ``[0, 1]``; ``NaN`` preserved where ``gr`` is ``NaN``.

    Raises
    ------
    ValueError
        If ``gr_shale <= gr_clean``, which would invert or divide by zero.
    """
    if not np.isfinite(gr_clean) or not np.isfinite(gr_shale):
        raise ValueError("gr_clean and gr_shale must be finite")
    if gr_shale <= gr_clean:
        raise ValueError(
            f"gr_shale ({gr_shale}) must exceed gr_clean ({gr_clean}); "
            "the endpoints look swapped"
        )

    gr_arr = _as_float_array(gr)
    igr = (gr_arr - gr_clean) / (gr_shale - gr_clean)
    return np.clip(igr, 0.0, 1.0)


def vshale_from_gr(
    gr: ArrayLike,
    gr_clean: float,
    gr_shale: float,
    method: VshMethod = "linear",
) -> NDArray[np.float64]:
    """Shale volume from gamma ray.

    All non-linear methods return ``Vsh <= IGR``: the linear form is known to
    overestimate shale volume, and each correction pulls it down by a different
    amount. Choosing between them is a geological statement about the rock, not
    a tuning knob:

    ``linear``
        ``Vsh = IGR``. No assumption, and an upper bound on the others.
    ``larionov_tertiary``
        ``Vsh = 0.083 (2^(3.7 IGR) - 1)``. For Tertiary, unconsolidated clastics.
        The most aggressive correction here.
    ``larionov_older``
        ``Vsh = 0.33 (2^(2 IGR) - 1)``. For older, consolidated rocks
        (Mesozoic and older) — the usual choice for North Sea Jurassic
        reservoirs.
    ``steiber``
        ``Vsh = IGR / (3 - 2 IGR)``. Empirical, between the two Larionov forms.
    ``clavier``
        ``Vsh = 1.7 - sqrt(3.38 - (IGR + 0.7)^2)``. Close to Steiber in the mid
        range.

    References
    ----------
    Larionov (1969); Clavier, Hoyle & Meunier (1971); Steiber (1970). Summarised
    in Asquith & Krygowski, *Basic Well Log Analysis* (2nd ed.), Ch. 4.

    Returns
    -------
    ndarray
        ``Vsh`` in ``[0, 1]``, ``NaN`` preserved.
    """
    igr = gamma_ray_index(gr, gr_clean, gr_shale)

    if method == "linear":
        vsh = igr
    elif method == "larionov_tertiary":
        vsh = 0.083 * (np.power(2.0, 3.7 * igr) - 1.0)
    elif method == "larionov_older":
        vsh = 0.33 * (np.power(2.0, 2.0 * igr) - 1.0)
    elif method == "steiber":
        vsh = igr / (3.0 - 2.0 * igr)
    elif method == "clavier":
        # The radicand is >= 0 for IGR in [0, 1]; guard anyway so a NaN in,
        # NaN out contract is not broken by an invalid-value warning.
        radicand = 3.38 - np.square(igr + 0.7)
        vsh = 1.7 - np.sqrt(np.maximum(radicand, 0.0))
    else:  # pragma: no cover - guarded by Literal typing at the tool boundary
        raise ValueError(f"unknown vshale method: {method!r}")

    return np.clip(vsh, 0.0, 1.0)


# --------------------------------------------------------------------------- #
# Porosity
# --------------------------------------------------------------------------- #


def porosity_density(
    rhob: ArrayLike,
    rho_matrix: float = MATRIX_DENSITY["sandstone"],
    rho_fluid: float = 1.0,
) -> NDArray[np.float64]:
    """Density porosity.

    ``phi_D = (rho_ma - rho_b) / (rho_ma - rho_fl)``

    ``rho_fluid`` is the *flushed zone* fluid seen by the density tool: about
    1.0 g/cm3 for fresh mud filtrate, up to ~1.1 for saline. Gas in the flushed
    zone drives ``rho_b`` down and makes ``phi_D`` read too high — that is the
    signal the neutron-density combination exploits, not an error to suppress.

    Results are **not** clipped: a negative density porosity is diagnostic
    (matrix denser than assumed, e.g. a limestone interval processed with a
    sandstone matrix) and hiding it would hide the mistake. ``core.validate``
    flags out-of-range values instead.

    Raises
    ------
    ValueError
        If ``rho_matrix <= rho_fluid``.
    """
    if rho_matrix <= rho_fluid:
        raise ValueError(
            f"rho_matrix ({rho_matrix}) must exceed rho_fluid ({rho_fluid})"
        )
    rhob_arr = _as_float_array(rhob)
    return (rho_matrix - rhob_arr) / (rho_matrix - rho_fluid)


def porosity_sonic(
    dt: ArrayLike,
    dt_matrix: float = MATRIX_SLOWNESS["sandstone"],
    dt_fluid: float = FLUID_SLOWNESS,
    compaction_factor: float = 1.0,
) -> NDArray[np.float64]:
    """Sonic porosity, Wyllie time-average.

    ``phi_S = (DT - DT_ma) / (DT_fl - DT_ma) / Cp``

    ``compaction_factor`` (``Cp``) corrects undercompacted shallow shales, where
    the time-average overestimates porosity. ``Cp = 1`` disables it. Wyllie
    assumes consolidated, intergranular porosity and is unreliable in vuggy or
    fractured rock — sonic sees matrix porosity, not vugs, which is exactly why
    a sonic-density mismatch is used as a secondary-porosity indicator.

    References
    ----------
    Wyllie, Gregory & Gardner (1956).
    """
    if dt_fluid <= dt_matrix:
        raise ValueError(f"dt_fluid ({dt_fluid}) must exceed dt_matrix ({dt_matrix})")
    if compaction_factor <= 0:
        raise ValueError("compaction_factor must be positive")
    dt_arr = _as_float_array(dt)
    return (dt_arr - dt_matrix) / (dt_fluid - dt_matrix) / compaction_factor


def porosity_neutron_density(
    phi_neutron: ArrayLike,
    phi_density: ArrayLike,
    method: NDPorosityMethod = "arithmetic",
) -> NDArray[np.float64]:
    """Combine neutron and density porosity.

    ``arithmetic``
        ``phi = (phi_N + phi_D) / 2``. The default in liquid-filled holes.
    ``rms``
        ``phi = sqrt((phi_N^2 + phi_D^2) / 2)``. The gas-corrected form: in gas
        the neutron reads low and the density reads high, and the root-mean-square
        recovers a closer estimate than the straight average. Applying it where
        there is no gas biases porosity high, so it is opt-in.

    Both inputs must be fractions (v/v), not percent — a neutron log delivered in
    p.u. must be divided by 100 at the I/O boundary.
    """
    phi_n = _as_float_array(phi_neutron)
    phi_d = _as_float_array(phi_density)

    if method == "arithmetic":
        return 0.5 * (phi_n + phi_d)
    if method == "rms":
        # Negative phi_D (wrong matrix assumption) would be squared into a
        # spurious positive. Clip only the inputs to the RMS branch, and only
        # at zero, so the failure surfaces as phi ~ 0 rather than as a
        # confident wrong answer.
        phi_n_c = np.maximum(phi_n, 0.0)
        phi_d_c = np.maximum(phi_d, 0.0)
        return np.sqrt(0.5 * (np.square(phi_n_c) + np.square(phi_d_c)))
    raise ValueError(f"unknown neutron-density method: {method!r}")


def shale_correct_porosity(
    phi: ArrayLike,
    vsh: ArrayLike,
    phi_shale: float,
) -> NDArray[np.float64]:
    """Remove the shale contribution from a porosity curve.

    ``phi_corrected = phi - Vsh * phi_shale``

    ``phi_shale`` is the apparent porosity the *same* tool reads in 100% shale,
    picked from the log over an adjacent thick shale. It differs per tool — a
    neutron log typically reads 0.30-0.45 in shale while the density log reads
    much less — so the correction must be applied per curve before combining,
    never to the combined curve.

    Not clipped; see :func:`porosity_density`.
    """
    phi_arr = _as_float_array(phi)
    vsh_arr = _as_float_array(vsh)
    return phi_arr - vsh_arr * phi_shale


def effective_porosity(
    phi_total: ArrayLike,
    vsh: ArrayLike,
    phi_shale: float,
) -> NDArray[np.float64]:
    """Effective (non-clay-bound) porosity, clipped at zero.

    Thin wrapper over :func:`shale_correct_porosity` that additionally floors the
    result at 0, because an *effective* porosity is by definition the pore space
    available to movable fluid and cannot be negative. A negative intermediate is
    a signal that ``phi_shale`` or ``Vsh`` is wrong; ``core.validate`` counts how
    often the floor was hit so that signal is not lost.
    """
    return np.maximum(shale_correct_porosity(phi_total, vsh, phi_shale), 0.0)


# --------------------------------------------------------------------------- #
# Saturation
# --------------------------------------------------------------------------- #


def water_saturation_archie(
    rt: ArrayLike,
    phi: ArrayLike,
    rw: float,
    a: float = 1.0,
    m: float = 2.0,
    n: float = 2.0,
) -> NDArray[np.float64]:
    """Water saturation from Archie's equation.

    ``Sw = ((a * Rw) / (phi^m * Rt))^(1/n)``, clipped to ``[0, 1]``.

    Archie assumes a clean formation: the rock conducts only through the brine in
    its pores. In shaly sand the clay adds a conductive path, Archie reads ``Sw``
    too high, and a shaly-sand model (Simandoux, Waxman-Smits, Indonesian) is
    required instead. Applying Archie at ``Vsh = 0.4`` and reporting the number
    without that caveat is the classic petrophysical error, and it is one of the
    behaviours the evaluation harness in this project deliberately tests for.

    The four parameters are *interpretive inputs*, not constants:

    ``rw``
        Formation water resistivity at formation temperature, ohm.m. Varies by
        field, zone and temperature. There is no safe default, so it is required.
    ``a``
        Tortuosity factor, ~1.0 for consolidated sandstone (0.62 in the Humble
        formulation, paired with ``m = 2.15``).
    ``m``
        Cementation exponent, ~2 for consolidated sandstone; lower in
        unconsolidated sand, higher in vuggy carbonate.
    ``n``
        Saturation exponent, ~2 for water-wet rock; materially higher in
        oil-wet rock.

    Porosity at or below zero yields ``NaN`` rather than an infinity — ``Sw`` is
    undefined with no pore space, and ``NaN`` propagates honestly into the
    statistics instead of poisoning a mean.
    """
    if rw <= 0:
        raise ValueError(f"rw must be positive, got {rw}")
    if a <= 0 or m <= 0 or n <= 0:
        raise ValueError(f"a, m, n must be positive; got a={a}, m={m}, n={n}")

    rt_arr = _as_float_array(rt)
    phi_arr = _as_float_array(phi)

    # Mask rather than clip: zero porosity or non-positive resistivity means the
    # answer is undefined, not zero and not one.
    with np.errstate(divide="ignore", invalid="ignore"):
        phi_valid = np.where(phi_arr > 0.0, phi_arr, np.nan)
        rt_valid = np.where(rt_arr > 0.0, rt_arr, np.nan)
        formation_factor = a / np.power(phi_valid, m)
        sw = np.power(formation_factor * rw / rt_valid, 1.0 / n)

    return np.clip(sw, 0.0, 1.0)


def bulk_volume_water(
    phi: ArrayLike,
    sw: ArrayLike,
) -> NDArray[np.float64]:
    """Bulk volume water, ``BVW = phi * Sw``.

    A constant BVW over an interval indicates the rock is at irreducible water
    saturation — i.e. it will produce water-free. It is the cheapest available
    check that a saturation curve is physically sensible, which is why it is here
    rather than in a notebook.
    """
    return _as_float_array(phi) * _as_float_array(sw)


# --------------------------------------------------------------------------- #
# Net reservoir
# --------------------------------------------------------------------------- #


def net_reservoir_flag(
    vsh: ArrayLike,
    phi: ArrayLike,
    sw: ArrayLike | None = None,
    *,
    vsh_max: float = 0.35,
    phi_min: float = 0.08,
    sw_max: float | None = 0.60,
) -> NDArray[np.bool_]:
    """Boolean flag: does each sample pass the reservoir cut-offs?

    With ``sw`` supplied and ``sw_max`` set this is **net pay**; with ``sw``
    omitted it is **net reservoir** (rock capable of storing and flowing,
    regardless of what is in it). The distinction matters and the tool layer
    reports which one was computed.

    Cut-offs are field- and project-specific and are properly derived from core
    data and a poro-perm relationship. The defaults here are conventional
    clastic starting values, not universal truths, and any answer built on them
    should say so.

    ``NaN`` in any input yields ``False`` for that sample: a sample that cannot
    be evaluated is not net. This is deliberate and conservative — the
    alternative, treating unknown as pay, inflates every downstream volume.
    """
    vsh_arr = _as_float_array(vsh)
    phi_arr = _as_float_array(phi)

    with np.errstate(invalid="ignore"):
        flag = (vsh_arr <= vsh_max) & (phi_arr >= phi_min)
        if sw is not None and sw_max is not None:
            sw_arr = _as_float_array(sw)
            flag &= sw_arr <= sw_max
            flag &= ~np.isnan(sw_arr)
        flag &= ~np.isnan(vsh_arr) & ~np.isnan(phi_arr)

    return flag.astype(bool)


def flag_to_intervals(
    depth: ArrayLike,
    flag: ArrayLike,
    min_thickness: float = 0.0,
) -> list[tuple[float, float]]:
    """Convert a boolean flag curve into ``(top, base)`` depth intervals.

    Returns intervals whose thickness is at least ``min_thickness``, which is how
    beds below log resolution get excluded from a net-pay summation. Thickness is
    measured from the first to the last flagged sample plus one sample increment,
    so a single flagged sample has the thickness of one sample rather than zero.

    Assumes ``depth`` is monotonically increasing, as it is after ``core.io``
    sorts it.
    """
    depth_arr = _as_float_array(depth)
    flag_arr = np.asarray(flag, dtype=bool)

    if depth_arr.shape != flag_arr.shape:
        raise ValueError(
            f"depth and flag must have the same shape; got {depth_arr.shape} and {flag_arr.shape}"
        )
    if depth_arr.size == 0 or not flag_arr.any():
        return []

    step = float(np.nanmedian(np.diff(depth_arr))) if depth_arr.size > 1 else 0.0

    # Locate runs of True by differencing the padded flag array.
    padded = np.concatenate(([False], flag_arr, [False]))
    edges = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1) - 1  # inclusive index of last True

    intervals: list[tuple[float, float]] = []
    for start, end in zip(starts, ends, strict=True):
        top = float(depth_arr[start])
        base = float(depth_arr[end]) + step
        if base - top >= min_thickness:
            intervals.append((top, base))

    return intervals


# --------------------------------------------------------------------------- #
# Permeability
# --------------------------------------------------------------------------- #
#
# Permeability cannot be measured by a wireline log. It is measured on core, or
# inferred from a well test. Everything below *estimates* it from porosity and
# irreducible water saturation using published empirical correlations, and those
# correlations were each fitted to a particular set of rocks.
#
# The honest way to use them is to run more than one and report the spread. For
# a 20% porosity sand at Swirr 0.25 the three methods here give roughly 115, 71
# and 64 mD — a factor of nearly two, on rock where the inputs are known
# exactly. Quoting a single log-derived permeability to three significant figures
# is the mistake; the tool layer therefore reports all three by default.


def permeability_timur(
    phi: ArrayLike,
    swirr: ArrayLike,
) -> NDArray[np.float64]:
    """Timur (1968) permeability estimate, millidarcies.

    ``k = 0.136 * (100 phi)^4.4 / (100 Swirr)^2``

    Fitted to 155 sandstone core samples from North America. Both inputs are
    fractions (v/v); the percentages appear inside the formula because that is
    the form it was published in.

    ``Swirr`` is *irreducible* water saturation — the water that will not move —
    not the ``Sw`` computed by Archie. Substituting one for the other is a common
    and serious error: in a transition zone ``Sw`` is much higher than ``Swirr``
    and the permeability comes out far too low.
    """
    phi_arr = _as_float_array(phi)
    swirr_arr = _as_float_array(swirr)

    with np.errstate(divide="ignore", invalid="ignore"):
        phi_pct = np.where(phi_arr > 0.0, phi_arr * 100.0, np.nan)
        swirr_pct = np.where(swirr_arr > 0.0, swirr_arr * 100.0, np.nan)
        return 0.136 * np.power(phi_pct, 4.4) / np.square(swirr_pct)


def permeability_coates(
    phi: ArrayLike,
    swirr: ArrayLike,
) -> NDArray[np.float64]:
    """Coates free-fluid permeability estimate, millidarcies.

    ``k = 4900 * phi^4 * ((1 - Swirr) / Swirr)^2``

    Both inputs are fractions. The ``(1 - Swirr) / Swirr`` term is the ratio of
    free fluid to bound fluid, which is why this form transfers naturally to NMR
    logs where that ratio is measured rather than inferred.
    """
    phi_arr = _as_float_array(phi)
    swirr_arr = _as_float_array(swirr)

    with np.errstate(divide="ignore", invalid="ignore"):
        phi_valid = np.where(phi_arr > 0.0, phi_arr, np.nan)
        swirr_valid = np.where((swirr_arr > 0.0) & (swirr_arr < 1.0), swirr_arr, np.nan)
        free_to_bound = (1.0 - swirr_valid) / swirr_valid
        return 4900.0 * np.power(phi_valid, 4.0) * np.square(free_to_bound)


def permeability_morris_biggs(
    phi: ArrayLike,
    swirr: ArrayLike,
    fluid: Literal["oil", "gas"] = "oil",
) -> NDArray[np.float64]:
    """Morris-Biggs permeability estimate, millidarcies.

    ``k = C * phi^6 / Swirr^2`` with ``C = 62500`` for oil and ``6241`` for gas.

    The separate gas constant exists because gas is far more mobile than oil, so
    the same pore network yields a different effective permeability. Choosing the
    wrong one shifts the answer by an order of magnitude.
    """
    if fluid not in ("oil", "gas"):
        raise ValueError(f"fluid must be 'oil' or 'gas', got {fluid!r}")

    constant = 62500.0 if fluid == "oil" else 6241.0
    phi_arr = _as_float_array(phi)
    swirr_arr = _as_float_array(swirr)

    with np.errstate(divide="ignore", invalid="ignore"):
        phi_valid = np.where(phi_arr > 0.0, phi_arr, np.nan)
        swirr_valid = np.where(swirr_arr > 0.0, swirr_arr, np.nan)
        return constant * np.power(phi_valid, 6.0) / np.square(swirr_valid)


#: Method name -> callable, for the tool layer to iterate over.
PERMEABILITY_METHODS: dict[str, Callable[..., NDArray[np.float64]]] = {
    "timur": permeability_timur,
    "coates": permeability_coates,
    "morris_biggs": permeability_morris_biggs,
}
