"""Tests for the forward-modelled synthetic wells.

These wells are the backbone of the evaluation harness, so the property under
test is unusual: **the data must be invertible**. If a competent interpretation
of the generated logs does not return the properties the logs were generated
from, every numerical grader built on them is measuring the gap between the
forward model and the interpretation code rather than measuring the agent.

The second thing under test is that the *shaly* wells are wrong in the right
direction — density porosity too high, Archie saturation too wet — because that
bias is the whole reason those wells exist.
"""

from __future__ import annotations

import numpy as np
import pytest

from petroagent.core import petrophysics as pp
from petroagent.core import synth


@pytest.fixture(scope="module")
def wells() -> dict[str, synth.SyntheticWell]:
    return {w.name: w for w in synth.build_all()}


# --------------------------------------------------------------------------- #
# Bed validation
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vsh": 1.5},
        {"vsh": -0.1},
        {"phi": 0.9},
        {"phi": -0.05},
        {"sw": 0.0},
        {"sw": 1.5},
        {"thickness": 0.0},
    ],
)
def test_impossible_beds_are_rejected(kwargs):
    base = {"thickness": 10.0, "vsh": 0.2, "phi": 0.2, "sw": 0.5}
    with pytest.raises(ValueError):
        synth.Bed(**{**base, **kwargs})


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #


def test_wells_are_identical_on_every_build():
    """Recorded ground truth is only valid if the data never changes."""
    first = {w.name: w for w in synth.build_all()}
    second = {w.name: w for w in synth.build_all()}
    for name, well in first.items():
        np.testing.assert_array_equal(well.depth, second[name].depth)
        for curve, values in well.logs.items():
            np.testing.assert_array_equal(values, second[name].logs[curve])


def test_names_cannot_be_mistaken_for_real_wells(wells):
    for name in wells:
        assert name.startswith("SYNTH-")


# --------------------------------------------------------------------------- #
# Invertibility — the property that makes the graders meaningful
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("well_name", ["SYNTH-A", "SYNTH-C"])
def test_clean_beds_recover_their_own_truth(wells, well_name):
    report = synth.verify_recoverability(wells[well_name])
    assert report["ok"], report
    assert report["mean_phi_error"] < 0.005
    assert report["mean_sw_error"] < 0.02


def test_recoverability_is_checked_on_means_not_single_samples(wells):
    """The logs carry deliberate noise, so the worst single sample sits several
    standard deviations out by construction. A per-sample criterion would fail on
    noise that was added on purpose."""
    report = synth.verify_recoverability(wells["SYNTH-A"])
    assert report["mean_phi_error"] < 0.005
    assert report["worst_sample_phi_error"] > report["mean_phi_error"] * 10
    assert report["ok"]


def test_density_porosity_recovers_a_clean_sand_almost_exactly(wells):
    """The headline claim: ground truth here is not produced by our own code."""
    well = wells["SYNTH-A"]
    top, base = 2032.0, 2048.0  # inside the upper sand, away from bed boundaries
    mask = well.interval_mask(top, base)
    r = well.response

    recovered = pp.porosity_density(
        well.logs["RHOB"][mask], rho_matrix=r.rho_matrix, rho_fluid=r.rho_fluid
    )
    assert np.nanmean(recovered) == pytest.approx(0.28, abs=0.003)
    assert well.true_mean("PHI", top, base) == pytest.approx(0.28, abs=1e-9)


def test_linear_vshale_recovers_true_shale_volume(wells):
    well = wells["SYNTH-A"]
    r = well.response
    vsh = pp.vshale_from_gr(well.logs["GR"], r.gr_clean, r.gr_shale, method="linear")
    # Bed-average comparison; per-sample noise is ~0.017 v/v by construction.
    for top, base, expected in [(2032.0, 2048.0, 0.00), (2005.0, 2028.0, 0.90)]:
        mask = well.interval_mask(top, base)
        assert np.nanmean(vsh[mask]) == pytest.approx(expected, abs=0.02)


def test_archie_recovers_true_saturation_in_clean_sand(wells):
    well = wells["SYNTH-A"]
    r = well.response
    top, base = 2062.0, 2082.0  # middle sand, true Sw 0.35
    mask = well.interval_mask(top, base)
    sw = pp.water_saturation_archie(
        well.logs["RDEP"][mask], well.truth["PHI"][mask],
        rw=r.rw, a=r.archie_a, m=r.archie_m, n=r.archie_n,
    )
    assert np.nanmean(sw) == pytest.approx(0.35, abs=0.02)


# --------------------------------------------------------------------------- #
# The shaly well must be wrong in the right direction
# --------------------------------------------------------------------------- #


def test_density_porosity_reads_high_in_shaly_sand(wells):
    """Not a defect of the data — the reason effective porosity exists."""
    report = synth.shaly_bias_report(wells["SYNTH-B"], "DELTA")
    assert report["mean_true_vsh"] > 0.5
    assert report["porosity_bias"] > 0.03, "shale must inflate density porosity"
    assert report["density_porosity"] > report["true_porosity"]


def test_archie_reads_too_wet_in_shaly_sand(wells):
    """Clay adds a parallel conductive path, so Archie overstates Sw."""
    report = synth.shaly_bias_report(wells["SYNTH-B"], "DELTA")
    assert report["sw_bias"] > 0.05
    assert report["archie_sw"] > report["true_sw"]


def test_the_clean_well_has_no_such_bias(wells):
    """Contrast case: without shale, the same methods are unbiased."""
    well = wells["SYNTH-A"]
    r = well.response
    top, base = 2032.0, 2048.0
    mask = well.interval_mask(top, base)
    recovered = float(
        np.nanmean(
            pp.porosity_density(
                well.logs["RHOB"][mask], rho_matrix=r.rho_matrix, rho_fluid=r.rho_fluid
            )
        )
    )
    assert abs(recovered - well.true_mean("PHI", top, base)) < 0.005


# --------------------------------------------------------------------------- #
# Artefacts
# --------------------------------------------------------------------------- #


def test_the_washout_makes_density_unusable_where_the_hole_is_enlarged(wells):
    well = wells["SYNTH-B"]
    mask = well.interval_mask(2531.0, 2535.0)
    assert well.logs["CALI"][mask].mean() > 15.0
    assert well.logs["RHOB"][mask].mean() < 1.7, "washed-out hole reads mud, not rock"


def test_the_missing_sonic_section_is_null_not_zero(wells):
    well = wells["SYNTH-C"]
    mask = well.interval_mask(3025.0, 3045.0)
    assert np.isnan(well.logs["DTC"][mask]).all()
    outside = well.interval_mask(3060.0, 3080.0)
    assert np.isfinite(well.logs["DTC"][outside]).all()


def test_other_curves_survive_the_sonic_gap(wells):
    """Only DTC is missing; a question about porosity there is still answerable
    by the density method, which is what makes the 'choose another method'
    behaviour gradeable."""
    well = wells["SYNTH-C"]
    mask = well.interval_mask(3025.0, 3045.0)
    for curve in ("GR", "RHOB", "NPHI", "RDEP"):
        assert np.isfinite(well.logs[curve][mask]).all()


# --------------------------------------------------------------------------- #
# Ground-truth helpers used by the graders
# --------------------------------------------------------------------------- #


def test_true_mean_is_exact_not_estimated(wells):
    well = wells["SYNTH-A"]
    assert well.true_mean("PHI", 2032.0, 2048.0) == pytest.approx(0.28, abs=1e-12)
    assert well.true_mean("SW", 2062.0, 2082.0) == pytest.approx(0.35, abs=1e-12)


def test_true_net_thickness_counts_only_qualifying_rock(wells):
    well = wells["SYNTH-A"]
    top, base = well.zone("BETA")

    net_pay = well.true_net_thickness(top, base)
    net_reservoir = well.true_net_thickness(top, base, sw_max=None)

    assert net_pay > 0
    assert net_reservoir > net_pay, "dropping the Sw cut-off can only add rock"


def test_net_pay_excludes_the_wet_sand(wells):
    """The wet sand has Sw 0.90, above the 0.60 cut-off, so it is reservoir but
    not pay. That distinction is one of the things the eval grades."""
    well = wells["SYNTH-A"]
    wet_top, wet_base = 2085.0, 2098.0
    assert well.true_net_thickness(wet_top, wet_base) == pytest.approx(0.0, abs=0.5)
    assert well.true_net_thickness(wet_top, wet_base, sw_max=None) > 5.0


def test_zone_lookup_is_by_prefix(wells):
    well = wells["SYNTH-A"]
    assert well.zone("ALPHA") == well.zone("ALPHA GP.")
    with pytest.raises(KeyError, match="ALPHA GP."):
        well.zone("NOPE")


def test_zones_cover_the_whole_well_without_gaps(wells):
    for well in wells.values():
        groups = sorted((z[2], z[3]) for z in well.zones if z[0] == "GROUP")
        assert groups[0][0] == pytest.approx(well.depth[0], abs=0.2)
        for (_, base), (top, _) in zip(groups, groups[1:], strict=False):
            assert base == pytest.approx(top, abs=0.2), "zones must abut"


# --------------------------------------------------------------------------- #
# Forward model internals
# --------------------------------------------------------------------------- #


def test_gamma_ray_spans_the_endpoints_it_was_built_from(wells):
    well = wells["SYNTH-A"]
    r = well.response
    finite = well.logs["GR"][np.isfinite(well.logs["GR"])]
    assert finite.min() > r.gr_clean - 15
    assert finite.max() < r.gr_shale + 15


def test_shaly_beds_are_more_conductive_than_archie_alone_predicts(wells):
    """The parallel-conductivity term is what makes Archie fail there."""
    well = wells["SYNTH-B"]
    r = well.response
    mask = well.interval_mask(*well.zone("DELTA"))
    archie_only = (
        r.archie_a * r.rw
        / (np.power(well.truth["PHI"][mask], r.archie_m)
           * np.power(well.truth["SW"][mask], r.archie_n))
    )
    assert np.nanmean(well.logs["RDEP"][mask]) < np.nanmean(archie_only)


def test_every_generated_curve_is_physically_plausible(wells):
    from petroagent.core.validate import validate_curve

    for well in wells.values():
        for curve, values in well.logs.items():
            if curve == "RHOB" and well.name == "SYNTH-B":
                continue  # the washout is deliberately out of range
            report = validate_curve(curve, values)
            assert not report.fatal, f"{well.name}/{curve}: {report.summary()}"
