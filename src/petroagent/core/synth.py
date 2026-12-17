"""Forward-modelled synthetic wells: rock first, logs second.

Why this exists
---------------
The evaluation harness needs to say "the correct answer is 0.2727". Where does
that number come from?

If it comes from running this repository's ``compute_porosity``, the grader is a
tautology: it proves only that the agent called our function, and would happily
pass a wrong formula. That is the trap, and it is easy to fall into because the
resulting numbers look authoritative.

So these wells are built in the opposite direction. True ``Vsh``, ``phi`` and
``Sw`` are *chosen* first, bed by bed. Then ``GR``, ``RHOB``, ``NPHI`` and
``RDEP`` are forward-modelled from them using published log-response equations.
The truth therefore exists before any interpretation code runs, and an agent that
recovers it has genuinely inverted the physics rather than matched our
arithmetic.

Two kinds of bed, deliberately
------------------------------
**Clean beds** (``Vsh = 0``) use the two-component density relation
``rho_b = phi rho_f + (1 - phi) rho_ma``, which is exactly what
``porosity_density`` inverts. Ground truth there is recoverable to floating-point
precision, so numerical graders can use a tight tolerance and a failure means a
real failure.

**Shaly beds** use the three-component form with a clay term. The simple density
porosity then reads *high* by roughly ``Vsh * (rho_ma - rho_sh) / (rho_ma -
rho_f)`` — which is not a defect of the synthetic data but the actual reason
effective porosity and shale corrections exist. Questions over those intervals
test whether the agent notices, corrects, or at least caveats.

Everything is seeded, so the wells are identical on every machine and the
recorded ground truth stays valid.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from petroagent.core import petrophysics as pp

__all__ = [
    "Bed",
    "SyntheticWell",
    "LogResponse",
    "build_bed_sequence",
    "forward_model",
    "make_synthetic_well",
    "verify_recoverability",
    "shaly_bias_report",
    "build_all",
    "SYNTHETIC_WELLS",
]


@dataclass(frozen=True)
class LogResponse:
    """Endpoint values defining how rock maps onto log readings.

    These are the forward-model constants. They are also, deliberately, the
    values a competent interpreter would pick from the logs — so an agent that
    picks its endpoints well recovers the truth, and one that picks them badly
    does not. That is the behaviour under test.
    """

    gr_clean: float = 20.0        # API in shale-free rock
    gr_shale: float = 140.0       # API in 100% shale
    rho_matrix: float = 2.65      # g/cm3, quartz
    rho_shale: float = 2.45       # g/cm3, wet clay
    rho_fluid: float = 1.0        # g/cm3, mud filtrate
    nphi_matrix: float = 0.0      # v/v, apparent neutron porosity of quartz
    nphi_shale: float = 0.36      # v/v, apparent neutron porosity of shale
    dt_matrix: float = 55.5       # us/ft
    dt_fluid: float = 189.0       # us/ft
    rw: float = 0.05              # ohm.m at formation temperature
    archie_a: float = 1.0
    archie_m: float = 2.0
    archie_n: float = 2.0
    r_shale: float = 2.0          # ohm.m, resistivity of 100% shale


@dataclass(frozen=True)
class Bed:
    """One layer of rock, described by its true properties."""

    thickness: float          # metres
    vsh: float                # v/v
    phi: float                # v/v, true total porosity
    sw: float                 # v/v, true water saturation
    lithology: str = "sandstone"
    name: str = ""

    def __post_init__(self) -> None:
        if not 0.0 <= self.vsh <= 1.0:
            raise ValueError(f"vsh must be in [0, 1], got {self.vsh}")
        if not 0.0 <= self.phi <= 0.5:
            raise ValueError(f"phi must be in [0, 0.5], got {self.phi}")
        if not 0.0 < self.sw <= 1.0:
            raise ValueError(f"sw must be in (0, 1], got {self.sw}")
        if self.thickness <= 0:
            raise ValueError(f"thickness must be positive, got {self.thickness}")


@dataclass
class SyntheticWell:
    """A generated well: its logs, and the truth they were generated from."""

    name: str
    depth: np.ndarray
    logs: dict[str, np.ndarray]
    truth: dict[str, np.ndarray]
    beds: list[Bed]
    zones: list[tuple[str, str, float, float]] = field(default_factory=list)
    response: LogResponse = field(default_factory=LogResponse)
    step: float = 0.152

    def interval_mask(self, top: float, base: float) -> np.ndarray:
        return (self.depth >= top) & (self.depth <= base)

    def true_mean(self, quantity: str, top: float, base: float) -> float:
        """The exact average of a true property over an interval.

        This is the number a grader compares against. It is computed from the
        generating profile, never from an interpretation of the logs.
        """
        values = self.truth[quantity][self.interval_mask(top, base)]
        return float(np.nanmean(values))

    def true_net_thickness(
        self,
        top: float,
        base: float,
        *,
        vsh_max: float = 0.35,
        phi_min: float = 0.08,
        sw_max: float | None = 0.60,
    ) -> float:
        """Exact net thickness under given cut-offs, from the true properties."""
        mask = self.interval_mask(top, base)
        flag = (self.truth["VSH"][mask] <= vsh_max) & (self.truth["PHI"][mask] >= phi_min)
        if sw_max is not None:
            flag &= self.truth["SW"][mask] <= sw_max
        return float(flag.sum()) * self.step

    def zone(self, name: str) -> tuple[float, float]:
        for _, zone_name, top, base in self.zones:
            if zone_name.upper().startswith(name.upper()):
                return top, base
        raise KeyError(f"no zone {name!r} in {self.name}; have {[z[1] for z in self.zones]}")


def build_bed_sequence(
    beds: list[Bed],
    top_depth: float = 2000.0,
    step: float = 0.152,
) -> tuple[np.ndarray, dict[str, np.ndarray], list[tuple[str, float, float]]]:
    """Expand a bed list into sample-by-sample true property profiles."""
    lengths = [max(int(round(bed.thickness / step)), 1) for bed in beds]
    total = sum(lengths)
    depth = top_depth + np.arange(total, dtype=np.float64) * step

    vsh = np.empty(total)
    phi = np.empty(total)
    sw = np.empty(total)
    litho = np.empty(total, dtype=object)

    spans: list[tuple[str, float, float]] = []
    start = 0
    for bed, length in zip(beds, lengths, strict=True):
        end = start + length
        vsh[start:end] = bed.vsh
        phi[start:end] = bed.phi
        sw[start:end] = bed.sw
        litho[start:end] = bed.lithology
        spans.append((bed.name or bed.lithology, float(depth[start]), float(depth[end - 1]) + step))
        start = end

    return depth, {"VSH": vsh, "PHI": phi, "SW": sw, "LITHOLOGY": litho}, spans


def forward_model(
    truth: dict[str, np.ndarray],
    response: LogResponse,
    rng: np.random.Generator,
    noise: float = 1.0,
) -> dict[str, np.ndarray]:
    """Generate log readings from true rock properties.

    Each relation is the inverse of the one an interpreter applies:

    ``GR``
        ``GR = GR_clean + Vsh (GR_shale - GR_clean)`` — the linear IGR relation,
        run backwards. An agent using linear Vsh with the right endpoints
        recovers ``Vsh`` exactly; one using a Larionov correction recovers
        *less*, which is correct behaviour for those transforms and is why the
        eval asks for the method explicitly where the number is graded tightly.

    ``RHOB``
        Three-component volumetric mixing:
        ``rho_b = phi rho_f + Vsh rho_sh + (1 - phi - Vsh) rho_ma``.
        At ``Vsh = 0`` this collapses to the two-component form that
        ``porosity_density`` inverts exactly.

    ``NPHI``
        ``phi + Vsh nphi_shale`` — the neutron tool responds to hydrogen, and
        clay-bound water is hydrogen, which is why neutron reads high in shale.

    ``RDEP``
        Archie inverted: ``Rt = a Rw / (phi^m Sw^n)``, then blended toward the
        shale resistivity in proportion to ``Vsh`` so that shaly beds are
        conductive, as real ones are. That blend is what makes Archie *fail*
        there — exactly the failure the tool warns about.
    """
    vsh, phi, sw = truth["VSH"], truth["PHI"], truth["SW"]
    n = vsh.size

    gr = response.gr_clean + vsh * (response.gr_shale - response.gr_clean)
    gr = gr + rng.normal(0.0, 2.0 * noise, n)

    rhob = (
        phi * response.rho_fluid
        + vsh * response.rho_shale
        + np.maximum(1.0 - phi - vsh, 0.0) * response.rho_matrix
    )
    rhob = rhob + rng.normal(0.0, 0.012 * noise, n)

    nphi = phi + vsh * response.nphi_shale
    nphi = nphi + rng.normal(0.0, 0.008 * noise, n)

    dtc = response.dt_matrix + phi * (response.dt_fluid - response.dt_matrix)
    dtc = dtc + rng.normal(0.0, 1.5 * noise, n)

    with np.errstate(divide="ignore", invalid="ignore"):
        rt_clean = (
            response.archie_a
            * response.rw
            / (np.power(phi, response.archie_m) * np.power(sw, response.archie_n))
        )
    # Parallel conductivity: clay adds a conductive path, so a shaly bed reads
    # lower than Archie predicts. This is the physical reason Archie overstates
    # Sw in shaly sand.
    conductivity = (1.0 - vsh) / rt_clean + vsh / response.r_shale
    rdep = 1.0 / conductivity
    rdep = rdep * np.exp(rng.normal(0.0, 0.03 * noise, n))

    cali = np.full(n, 8.5) + rng.normal(0.0, 0.05 * noise, n)

    return {
        "GR": gr,
        "RHOB": rhob,
        "NPHI": nphi,
        "DTC": dtc,
        "RDEP": rdep,
        "CALI": cali,
    }


def make_synthetic_well(
    name: str,
    beds: list[Bed],
    zones: list[tuple[str, int, int]],
    *,
    top_depth: float = 2000.0,
    step: float = 0.152,
    seed: int = 0,
    response: LogResponse | None = None,
    noise: float = 1.0,
    washout: tuple[float, float] | None = None,
    null_gap: tuple[str, float, float] | None = None,
) -> SyntheticWell:
    """Build one well end to end.

    ``zones`` maps a group name onto a range of bed indices, so the well has
    formation tops like a real one.

    ``washout`` and ``null_gap`` inject the two artefacts that real logs always
    have and synthetic ones usually lack: an enlarged borehole where the density
    reading is meaningless, and a missing section of a curve. Without them the
    evaluation would only ever test the happy path, and the agent's caveat and
    "cannot be answered" behaviours would go ungraded.
    """
    response = response or LogResponse()
    rng = np.random.default_rng(seed)

    depth, truth, spans = build_bed_sequence(beds, top_depth=top_depth, step=step)
    logs = forward_model(truth, response, rng, noise=noise)

    if washout is not None:
        lo, hi = washout
        mask = (depth >= lo) & (depth <= hi)
        logs["CALI"][mask] = 16.5 + rng.normal(0.0, 0.3, int(mask.sum()))
        # A washed-out hole lets the density tool read mud rather than rock.
        logs["RHOB"][mask] = 1.45 + rng.normal(0.0, 0.05, int(mask.sum()))
        truth["RHOB_VALID"] = ~mask

    if null_gap is not None:
        curve, lo, hi = null_gap
        logs[curve][(depth >= lo) & (depth <= hi)] = np.nan

    zone_rows: list[tuple[str, str, float, float]] = []
    for zone_name, first_bed, last_bed in zones:
        top = spans[first_bed][1]
        base = spans[last_bed][2]
        zone_rows.append(("GROUP", zone_name, top, base))

    return SyntheticWell(
        name=name,
        depth=depth,
        logs=logs,
        truth=truth,
        beds=beds,
        zones=zone_rows,
        response=response,
        step=step,
    )


# --------------------------------------------------------------------------- #
# The wells themselves
# --------------------------------------------------------------------------- #
#
# Three wells, each testing something different. Names begin with SYNTH- so no
# one can mistake them for real data in a trace or a report.


def _synth_a() -> SyntheticWell:
    """SYNTH-A: a clean, well-behaved reservoir.

    Every reservoir bed has ``Vsh = 0``, so the two-component density relation is
    exact and porosity is recoverable to floating-point precision. This is the
    well that carries the tight numerical graders.
    """
    beds = [
        Bed(30.0, vsh=0.90, phi=0.10, sw=1.00, lithology="shale", name="cap shale"),
        Bed(20.0, vsh=0.00, phi=0.28, sw=0.20, lithology="sandstone", name="upper sand"),
        Bed(10.0, vsh=0.85, phi=0.12, sw=1.00, lithology="shale", name="interbed shale"),
        Bed(25.0, vsh=0.00, phi=0.22, sw=0.35, lithology="sandstone", name="middle sand"),
        Bed(15.0, vsh=0.00, phi=0.15, sw=0.90, lithology="sandstone", name="wet sand"),
        Bed(40.0, vsh=0.95, phi=0.08, sw=1.00, lithology="shale", name="basal shale"),
    ]
    return make_synthetic_well(
        "SYNTH-A",
        beds,
        zones=[("ALPHA GP.", 0, 2), ("BETA GP.", 3, 5)],
        top_depth=2000.0,
        seed=11,
    )


def _synth_b() -> SyntheticWell:
    """SYNTH-B: shaly sand, where the simple methods fail predictably.

    Reservoir beds carry real shale, so density porosity reads high and Archie
    overstates water saturation. Questions here test whether the agent applies
    shale corrections, or at minimum says that it has not.

    Also carries a borehole washout, where any density-derived porosity is
    meaningless.
    """
    beds = [
        Bed(25.0, vsh=0.88, phi=0.11, sw=1.00, lithology="shale", name="overburden"),
        Bed(18.0, vsh=0.25, phi=0.24, sw=0.30, lithology="sandstone", name="clean-ish sand"),
        Bed(22.0, vsh=0.45, phi=0.19, sw=0.45, lithology="sandstone", name="shaly sand"),
        Bed(20.0, vsh=0.60, phi=0.16, sw=0.65, lithology="sandstone", name="very shaly sand"),
        Bed(30.0, vsh=0.92, phi=0.09, sw=1.00, lithology="shale", name="basal shale"),
    ]
    return make_synthetic_well(
        "SYNTH-B",
        beds,
        zones=[("GAMMA GP.", 0, 1), ("DELTA GP.", 2, 4)],
        top_depth=2500.0,
        seed=22,
        washout=(2530.0, 2536.0),
    )


def _synth_c() -> SyntheticWell:
    """SYNTH-C: a well with a missing curve section.

    The sonic is absent over the main reservoir, so a question demanding sonic
    porosity there has no honest answer but "not available". That behaviour needs
    grading, and it needs a well that provokes it.
    """
    beds = [
        Bed(20.0, vsh=0.85, phi=0.12, sw=1.00, lithology="shale", name="seal"),
        Bed(30.0, vsh=0.00, phi=0.26, sw=0.25, lithology="sandstone", name="main sand"),
        Bed(25.0, vsh=0.05, phi=0.18, sw=0.80, lithology="sandstone", name="lower sand"),
        Bed(20.0, vsh=0.90, phi=0.10, sw=1.00, lithology="shale", name="base"),
    ]
    return make_synthetic_well(
        "SYNTH-C",
        beds,
        zones=[("EPSILON GP.", 0, 3)],
        top_depth=3000.0,
        seed=33,
        null_gap=("DTC", 3020.0, 3050.0),
    )


#: Built lazily so importing this module costs nothing.
SYNTHETIC_WELLS: dict[str, Any] = {
    "SYNTH-A": _synth_a,
    "SYNTH-B": _synth_b,
    "SYNTH-C": _synth_c,
}


def build_all() -> list[SyntheticWell]:
    return [factory() for factory in SYNTHETIC_WELLS.values()]


def verify_recoverability(well: SyntheticWell, tolerance: float = 0.005) -> dict[str, Any]:
    """Check that a competent interpretation recovers the truth in clean beds.

    Run at build time. If this fails, the forward model and the interpretation
    code disagree, and every numerical grader built on this well would be
    measuring that disagreement instead of the agent.

    **Checked on interval means, not per sample.** These logs carry deliberate
    measurement noise — 0.012 g/cm3 on RHOB, which is about 0.007 v/v of
    porosity. Over a few hundred samples the worst *single* sample sits three or
    four standard deviations out by construction, so a per-sample tolerance would
    fail on noise that was added on purpose. Graders compare interval averages,
    where the noise cancels, so that is what is verified. The per-sample spread is
    still reported, as information rather than as a criterion.

    Only near-clean beds are checked: that is the only place the two-component
    density relation is expected to be exact. The shaly beds are *supposed* to
    disagree, and by how much is measured by :func:`shaly_bias_report`.
    """
    clean = well.truth["VSH"] < 0.02
    report: dict[str, Any] = {"well": well.name, "n_clean_samples": int(clean.sum())}

    if clean.sum() < 20:
        report["skipped"] = "no clean beds in this well"
        return report

    r = well.response
    truth = well.truth

    phi_recovered = pp.porosity_density(
        well.logs["RHOB"][clean], rho_matrix=r.rho_matrix, rho_fluid=r.rho_fluid
    )
    vsh_recovered = pp.vshale_from_gr(
        well.logs["GR"][clean], r.gr_clean, r.gr_shale, method="linear"
    )
    sw_recovered = pp.water_saturation_archie(
        well.logs["RDEP"][clean], truth["PHI"][clean],
        rw=r.rw, a=r.archie_a, m=r.archie_m, n=r.archie_n,
    )

    def bias(recovered: np.ndarray, true: np.ndarray) -> tuple[float, float]:
        """Mean error (the graded quantity) and worst single sample (context)."""
        error = recovered - true
        return float(np.abs(np.nanmean(error))), float(np.nanmax(np.abs(error)))

    phi_mean_err, phi_max_err = bias(phi_recovered, truth["PHI"][clean])
    vsh_mean_err, vsh_max_err = bias(vsh_recovered, truth["VSH"][clean])
    sw_mean_err, sw_max_err = bias(sw_recovered, truth["SW"][clean])

    report.update(
        {
            "mean_phi_error": round(phi_mean_err, 6),
            "mean_vsh_error": round(vsh_mean_err, 6),
            "mean_sw_error": round(sw_mean_err, 6),
            "worst_sample_phi_error": round(phi_max_err, 6),
            "worst_sample_vsh_error": round(vsh_max_err, 6),
            "worst_sample_sw_error": round(sw_max_err, 6),
            "ok": (
                phi_mean_err < tolerance
                and vsh_mean_err < tolerance * 4
                and sw_mean_err < tolerance * 4
            ),
        }
    )
    return report


def shaly_bias_report(well: SyntheticWell, zone: str) -> dict[str, Any]:
    """By how much do the simple methods misread a shaly interval?

    Not a check — a measurement. The bias is the *point* of the shaly wells: an
    evaluation question over such an interval asks whether the agent notices that
    density porosity reads high and Archie reads wet, and either corrects for it
    or says so. Recording the size of the bias lets the question set state a
    defensible expected answer for both the naive and the corrected route.
    """
    top, base = well.zone(zone)
    mask = well.interval_mask(top, base)
    r = well.response

    phi_true = float(np.nanmean(well.truth["PHI"][mask]))
    sw_true = float(np.nanmean(well.truth["SW"][mask]))
    vsh_true = float(np.nanmean(well.truth["VSH"][mask]))

    phi_naive = float(
        np.nanmean(
            pp.porosity_density(
                well.logs["RHOB"][mask], rho_matrix=r.rho_matrix, rho_fluid=r.rho_fluid
            )
        )
    )
    sw_naive = float(
        np.nanmean(
            pp.water_saturation_archie(
                well.logs["RDEP"][mask], well.truth["PHI"][mask], rw=r.rw
            )
        )
    )

    return {
        "well": well.name,
        "zone": zone,
        "interval_m": [round(top, 1), round(base, 1)],
        "mean_true_vsh": round(vsh_true, 4),
        "true_porosity": round(phi_true, 4),
        "density_porosity": round(phi_naive, 4),
        "porosity_bias": round(phi_naive - phi_true, 4),
        "true_sw": round(sw_true, 4),
        "archie_sw": round(sw_naive, 4),
        "sw_bias": round(sw_naive - sw_true, 4),
    }
