"""Tests for the deterministic petrophysics layer.

Expected values here are hand-worked from the published formulae, not captured
from a previous run of this code. That distinction is the whole point: a test
that asserts the code still does what it did last week catches regressions but
cannot catch a formula that was wrong from the start.

Where a closed-form value is not round, the arithmetic is shown in a comment so
it can be checked by eye.
"""

from __future__ import annotations

import numpy as np
import pytest

from petroagent.core import petrophysics as pp

# GR ramp giving IGR of exactly 0, 0.25, 0.5, 0.75, 1.0 for clean=15, shale=135.
GR_RAMP = np.array([15.0, 45.0, 75.0, 105.0, 135.0])
GR_CLEAN, GR_SHALE = 15.0, 135.0


# --------------------------------------------------------------------------- #
# Gamma ray index
# --------------------------------------------------------------------------- #


def test_gamma_ray_index_linear_ramp():
    igr = pp.gamma_ray_index(GR_RAMP, GR_CLEAN, GR_SHALE)
    np.testing.assert_allclose(igr, [0.0, 0.25, 0.5, 0.75, 1.0])


def test_gamma_ray_index_clips_beyond_endpoints():
    """Readings outside the picked endpoints clamp rather than extrapolate."""
    igr = pp.gamma_ray_index([5.0, 200.0], GR_CLEAN, GR_SHALE)
    np.testing.assert_allclose(igr, [0.0, 1.0])


def test_gamma_ray_index_preserves_nan():
    igr = pp.gamma_ray_index([15.0, np.nan, 135.0], GR_CLEAN, GR_SHALE)
    assert np.isnan(igr[1])
    np.testing.assert_allclose(igr[[0, 2]], [0.0, 1.0])


def test_gamma_ray_index_rejects_swapped_endpoints():
    with pytest.raises(ValueError, match="swapped"):
        pp.gamma_ray_index(GR_RAMP, gr_clean=135.0, gr_shale=15.0)


def test_gamma_ray_index_rejects_equal_endpoints():
    with pytest.raises(ValueError):
        pp.gamma_ray_index(GR_RAMP, gr_clean=75.0, gr_shale=75.0)


# --------------------------------------------------------------------------- #
# Shale volume
# --------------------------------------------------------------------------- #


def test_vshale_linear_equals_igr():
    vsh = pp.vshale_from_gr(GR_RAMP, GR_CLEAN, GR_SHALE, method="linear")
    np.testing.assert_allclose(vsh, [0.0, 0.25, 0.5, 0.75, 1.0])


def test_vshale_larionov_older_hand_worked():
    # Vsh = 0.33 * (2^(2 IGR) - 1)
    #   IGR=0.0 -> 0.33*(2^0 - 1) = 0.00
    #   IGR=0.5 -> 0.33*(2^1 - 1) = 0.33
    #   IGR=1.0 -> 0.33*(2^2 - 1) = 0.99
    vsh = pp.vshale_from_gr(GR_RAMP, GR_CLEAN, GR_SHALE, method="larionov_older")
    np.testing.assert_allclose(vsh[[0, 2, 4]], [0.0, 0.33, 0.99], atol=1e-12)


def test_vshale_larionov_tertiary_hand_worked():
    # Vsh = 0.083 * (2^(3.7 IGR) - 1)
    #   IGR=0.5 -> 2^1.85 = 3.6050018,  0.083 * 2.6050018 = 0.2162152
    vsh = pp.vshale_from_gr(GR_RAMP, GR_CLEAN, GR_SHALE, method="larionov_tertiary")
    assert vsh[0] == pytest.approx(0.0, abs=1e-12)
    assert vsh[2] == pytest.approx(0.2162152, abs=1e-6)
    # IGR=1 -> 0.083*(2^3.7 - 1) = 0.083*(12.99604 - 1) = 0.99567
    assert vsh[4] == pytest.approx(0.99567, abs=1e-4)


def test_vshale_steiber_hand_worked():
    # Vsh = IGR / (3 - 2 IGR);  IGR=0.5 -> 0.5/2 = 0.25;  IGR=1 -> 1/1 = 1.0
    vsh = pp.vshale_from_gr(GR_RAMP, GR_CLEAN, GR_SHALE, method="steiber")
    np.testing.assert_allclose(vsh[[0, 2, 4]], [0.0, 0.25, 1.0], atol=1e-12)


def test_vshale_clavier_hand_worked():
    # Vsh = 1.7 - sqrt(3.38 - (IGR + 0.7)^2)
    #   IGR=0.0 -> 1.7 - sqrt(3.38 - 0.49) = 1.7 - 1.7   = 0.0
    #   IGR=0.5 -> 1.7 - sqrt(3.38 - 1.44) = 1.7 - 1.39284 = 0.30716
    #   IGR=1.0 -> 1.7 - sqrt(3.38 - 2.89) = 1.7 - 0.7   = 1.0
    vsh = pp.vshale_from_gr(GR_RAMP, GR_CLEAN, GR_SHALE, method="clavier")
    assert vsh[0] == pytest.approx(0.0, abs=1e-9)
    assert vsh[2] == pytest.approx(0.30716, abs=1e-4)
    assert vsh[4] == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize(
    "method", ["larionov_tertiary", "larionov_older", "clavier", "steiber"]
)
def test_nonlinear_vshale_never_exceeds_linear(method):
    """Every correction exists to pull the linear estimate down, not up.

    A property test rather than a point check: it holds across the whole IGR
    range, so it would catch a sign error or a swapped coefficient that happened
    to give the right answer at the endpoints.
    """
    gr = np.linspace(GR_CLEAN, GR_SHALE, 201)
    linear = pp.vshale_from_gr(gr, GR_CLEAN, GR_SHALE, method="linear")
    corrected = pp.vshale_from_gr(gr, GR_CLEAN, GR_SHALE, method=method)
    assert np.all(corrected <= linear + 1e-12)


@pytest.mark.parametrize(
    "method", ["linear", "larionov_tertiary", "larionov_older", "clavier", "steiber"]
)
def test_vshale_is_monotonic_and_bounded(method):
    gr = np.linspace(0.0, 200.0, 401)
    vsh = pp.vshale_from_gr(gr, GR_CLEAN, GR_SHALE, method=method)
    assert np.all(np.diff(vsh) >= -1e-12), "Vsh must be non-decreasing in GR"
    assert vsh.min() >= 0.0 and vsh.max() <= 1.0


def test_vshale_rejects_unknown_method():
    with pytest.raises(ValueError, match="unknown vshale method"):
        pp.vshale_from_gr(GR_RAMP, GR_CLEAN, GR_SHALE, method="larionov")  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Porosity
# --------------------------------------------------------------------------- #


def test_porosity_density_hand_worked():
    # phi = (2.65 - rhob) / (2.65 - 1.00)
    #   rhob=2.65 -> 0
    #   rhob=2.15 -> 0.50 / 1.65 = 0.303030...
    #   rhob=1.00 -> 1.65 / 1.65 = 1.0
    phi = pp.porosity_density([2.65, 2.15, 1.00])
    np.testing.assert_allclose(phi, [0.0, 0.5 / 1.65, 1.0])


def test_porosity_density_negative_is_preserved_not_clipped():
    """A denser-than-matrix reading must stay negative so the error is visible."""
    phi = pp.porosity_density([2.75])  # sandstone matrix assumed, limestone rock
    assert phi[0] < 0


def test_porosity_density_limestone_matrix():
    phi = pp.porosity_density([2.71], rho_matrix=pp.MATRIX_DENSITY["limestone"])
    assert phi[0] == pytest.approx(0.0)


def test_porosity_density_rejects_inverted_densities():
    with pytest.raises(ValueError):
        pp.porosity_density([2.4], rho_matrix=1.0, rho_fluid=2.65)


def test_porosity_sonic_hand_worked():
    # phi = (DT - 55.5) / (189 - 55.5) = (DT - 55.5) / 133.5
    #   DT=55.5  -> 0
    #   DT=122.25 -> 66.75 / 133.5 = 0.5
    phi = pp.porosity_sonic([55.5, 122.25])
    np.testing.assert_allclose(phi, [0.0, 0.5])


def test_porosity_sonic_compaction_factor_reduces_porosity():
    base = pp.porosity_sonic([122.25])
    corrected = pp.porosity_sonic([122.25], compaction_factor=1.3)
    assert corrected[0] == pytest.approx(base[0] / 1.3)


def test_porosity_neutron_density_arithmetic():
    phi = pp.porosity_neutron_density([0.30], [0.10], method="arithmetic")
    assert phi[0] == pytest.approx(0.20)


def test_porosity_neutron_density_rms_hand_worked():
    # sqrt((0.30^2 + 0.10^2)/2) = sqrt((0.09 + 0.01)/2) = sqrt(0.05) = 0.2236068
    phi = pp.porosity_neutron_density([0.30], [0.10], method="rms")
    assert phi[0] == pytest.approx(0.2236068, abs=1e-6)


def test_porosity_neutron_density_rms_exceeds_arithmetic_when_separated():
    """The gas-corrected form reads higher than the average — that is its purpose."""
    arith = pp.porosity_neutron_density([0.35], [0.05], method="arithmetic")
    rms = pp.porosity_neutron_density([0.35], [0.05], method="rms")
    assert rms[0] > arith[0]


def test_shale_correction_subtracts_shale_contribution():
    # phi_corr = 0.25 - 0.40 * 0.35 = 0.25 - 0.14 = 0.11
    phi = pp.shale_correct_porosity([0.25], [0.40], phi_shale=0.35)
    assert phi[0] == pytest.approx(0.11)


def test_effective_porosity_floors_at_zero():
    # raw would be 0.05 - 0.9*0.35 = -0.265
    phi = pp.effective_porosity([0.05], [0.90], phi_shale=0.35)
    assert phi[0] == 0.0


# --------------------------------------------------------------------------- #
# Saturation
# --------------------------------------------------------------------------- #


def test_archie_hand_worked_clean_case():
    # F = a/phi^m = 1/0.2^2 = 25
    # Sw = (F*Rw/Rt)^(1/n) = (25*0.05/20)^(1/2) = (0.0625)^0.5 = 0.25
    sw = pp.water_saturation_archie(rt=[20.0], phi=[0.20], rw=0.05)
    assert sw[0] == pytest.approx(0.25)


def test_archie_wet_zone_clips_to_one():
    # Low resistivity -> Sw > 1 before clipping; must report 1.0, not 1.4
    sw = pp.water_saturation_archie(rt=[1.0], phi=[0.20], rw=0.05)
    assert sw[0] == pytest.approx(1.0)


def test_archie_is_decreasing_in_resistivity():
    rt = np.array([1.0, 5.0, 20.0, 100.0, 500.0])
    sw = pp.water_saturation_archie(rt=rt, phi=np.full(5, 0.22), rw=0.04)
    assert np.all(np.diff(sw) <= 0)


def test_archie_zero_porosity_is_nan_not_infinity():
    """No pore space means Sw is undefined; NaN must not become inf or 1.0."""
    sw = pp.water_saturation_archie(rt=[20.0, 20.0], phi=[0.0, -0.05], rw=0.05)
    assert np.all(np.isnan(sw))


def test_archie_nonpositive_resistivity_is_nan():
    sw = pp.water_saturation_archie(rt=[0.0, -1.0], phi=[0.2, 0.2], rw=0.05)
    assert np.all(np.isnan(sw))


def test_archie_saturation_exponent_changes_result():
    """n is an interpretive input; changing it must move the answer."""
    sw2 = pp.water_saturation_archie(rt=[20.0], phi=[0.20], rw=0.05, n=2.0)
    sw18 = pp.water_saturation_archie(rt=[20.0], phi=[0.20], rw=0.05, n=1.8)
    assert sw2[0] != pytest.approx(sw18[0])
    # (0.0625)^(1/1.8) = 0.2151...
    assert sw18[0] == pytest.approx(0.0625 ** (1 / 1.8), abs=1e-9)


@pytest.mark.parametrize(
    "kwargs", [{"rw": 0.0}, {"rw": -0.1}, {"rw": 0.05, "a": 0.0}, {"rw": 0.05, "m": -1.0}]
)
def test_archie_rejects_nonpositive_parameters(kwargs):
    with pytest.raises(ValueError):
        pp.water_saturation_archie(rt=[20.0], phi=[0.2], **kwargs)


def test_bulk_volume_water():
    bvw = pp.bulk_volume_water([0.20, 0.25], [0.30, 0.24])
    np.testing.assert_allclose(bvw, [0.06, 0.06])


# --------------------------------------------------------------------------- #
# Net reservoir
# --------------------------------------------------------------------------- #


def test_net_reservoir_flag_applies_all_three_cutoffs():
    vsh = np.array([0.10, 0.10, 0.50, 0.10])
    phi = np.array([0.20, 0.05, 0.20, 0.20])  # sample 1 fails phi
    sw = np.array([0.40, 0.40, 0.40, 0.90])  # sample 3 fails Sw
    flag = pp.net_reservoir_flag(vsh, phi, sw, vsh_max=0.35, phi_min=0.08, sw_max=0.60)
    np.testing.assert_array_equal(flag, [True, False, False, False])


def test_net_reservoir_without_sw_is_reservoir_not_pay():
    """Omitting Sw relaxes the wet sample from fail to pass."""
    vsh = np.array([0.10])
    phi = np.array([0.20])
    assert pp.net_reservoir_flag(vsh, phi, sw=None)[0]
    assert not pp.net_reservoir_flag(vsh, phi, np.array([0.95]))[0]


def test_net_reservoir_treats_nan_as_not_net():
    """Unknown must never count as pay — that would inflate every volume."""
    flag = pp.net_reservoir_flag(
        [np.nan, 0.1, 0.1], [0.2, np.nan, 0.2], [0.3, 0.3, np.nan]
    )
    np.testing.assert_array_equal(flag, [False, False, False])


def test_flag_to_intervals_hand_worked():
    depth = np.arange(10.0)  # 0..9, 1 m step
    flag = np.array([0, 1, 1, 1, 0, 0, 1, 0, 0, 0], dtype=bool)
    # Run 1: samples 1-3 -> top 1.0, base 3.0 + 1.0 step = 4.0
    # Run 2: sample 6    -> top 6.0, base 6.0 + 1.0 step = 7.0
    assert pp.flag_to_intervals(depth, flag) == [(1.0, 4.0), (6.0, 7.0)]


def test_flag_to_intervals_respects_min_thickness():
    depth = np.arange(10.0)
    flag = np.array([0, 1, 1, 1, 0, 0, 1, 0, 0, 0], dtype=bool)
    assert pp.flag_to_intervals(depth, flag, min_thickness=2.0) == [(1.0, 4.0)]


def test_flag_to_intervals_handles_run_touching_the_end():
    depth = np.arange(5.0)
    flag = np.array([0, 0, 1, 1, 1], dtype=bool)
    assert pp.flag_to_intervals(depth, flag) == [(2.0, 5.0)]


def test_flag_to_intervals_empty_when_nothing_flagged():
    assert pp.flag_to_intervals(np.arange(5.0), np.zeros(5, dtype=bool)) == []


def test_flag_to_intervals_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="same shape"):
        pp.flag_to_intervals(np.arange(5.0), np.ones(4, dtype=bool))


# --------------------------------------------------------------------------- #
# End-to-end consistency
# --------------------------------------------------------------------------- #


def test_full_chain_on_a_known_clean_sand():
    """A hand-built clean sand should come out as pay through the whole chain.

    GR 15 (clean), RHOB 2.15, RDEP 20, Rw 0.05.
      Vsh  = 0                          (GR at the clean endpoint)
      phiD = (2.65-2.15)/1.65 = 0.30303
      Sw   = (1/0.30303^2 * 0.05/20)^0.5 = (10.89*0.0025)^0.5 = 0.16500
      net  -> True
    """
    vsh = pp.vshale_from_gr([15.0], GR_CLEAN, GR_SHALE, method="larionov_older")
    phi = pp.porosity_density([2.15])
    sw = pp.water_saturation_archie(rt=[20.0], phi=phi, rw=0.05)

    assert vsh[0] == pytest.approx(0.0, abs=1e-12)
    assert phi[0] == pytest.approx(0.303030, abs=1e-6)
    assert sw[0] == pytest.approx(0.165000, abs=1e-5)
    assert pp.net_reservoir_flag(vsh, phi, sw)[0]


def test_full_chain_on_a_known_shale_is_not_pay():
    vsh = pp.vshale_from_gr([135.0], GR_CLEAN, GR_SHALE, method="larionov_older")
    phi = pp.porosity_density([2.55])
    sw = pp.water_saturation_archie(rt=[2.0], phi=phi, rw=0.05)
    assert vsh[0] == pytest.approx(0.99)
    assert not pp.net_reservoir_flag(vsh, phi, sw)[0]


# --------------------------------------------------------------------------- #
# Permeability
# --------------------------------------------------------------------------- #


def test_timur_hand_worked():
    # k = 0.136 * (100 phi)^4.4 / (100 Swirr)^2
    #   phi=0.20, Swirr=0.25 -> 0.136 * 20^4.4 / 25^2
    #   20^4.4 = 530509.6 ;  / 625 = 848.8 ;  * 0.136 = 115.44 mD
    k = pp.permeability_timur([0.20], [0.25])
    assert k[0] == pytest.approx(115.44, rel=1e-3)


def test_coates_hand_worked():
    # k = 4900 * phi^4 * ((1-Swirr)/Swirr)^2
    #   phi=0.20, Swirr=0.25 -> 4900 * 0.0016 * (0.75/0.25)^2 = 4900*0.0016*9 = 70.56 mD
    k = pp.permeability_coates([0.20], [0.25])
    assert k[0] == pytest.approx(70.56, rel=1e-6)


def test_morris_biggs_oil_hand_worked():
    # k = 62500 * phi^6 / Swirr^2
    #   phi=0.20, Swirr=0.25 -> 62500 * 6.4e-5 / 0.0625 = 4.0 / 0.0625 = 64.0 mD
    k = pp.permeability_morris_biggs([0.20], [0.25], fluid="oil")
    assert k[0] == pytest.approx(64.0, rel=1e-6)


def test_morris_biggs_gas_is_an_order_of_magnitude_lower():
    """The gas constant is not a tweak — choosing the wrong fluid moves the
    answer by a factor of ten."""
    oil = pp.permeability_morris_biggs([0.20], [0.25], fluid="oil")
    gas = pp.permeability_morris_biggs([0.20], [0.25], fluid="gas")
    assert oil[0] / gas[0] == pytest.approx(62500 / 6241, rel=1e-6)


def test_morris_biggs_rejects_an_unknown_fluid():
    with pytest.raises(ValueError, match="oil.*gas"):
        pp.permeability_morris_biggs([0.20], [0.25], fluid="water")  # type: ignore[arg-type]


@pytest.mark.parametrize("method", ["timur", "coates", "morris_biggs"])
def test_permeability_increases_with_porosity(method):
    phi = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
    k = pp.PERMEABILITY_METHODS[method](phi, np.full(6, 0.25))
    assert np.all(np.diff(k) > 0)


@pytest.mark.parametrize("method", ["timur", "coates", "morris_biggs"])
def test_permeability_decreases_with_irreducible_saturation(method):
    swirr = np.array([0.10, 0.20, 0.30, 0.40, 0.50])
    k = pp.PERMEABILITY_METHODS[method](np.full(5, 0.20), swirr)
    assert np.all(np.diff(k) < 0)


@pytest.mark.parametrize("method", ["timur", "coates", "morris_biggs"])
def test_permeability_is_nan_where_porosity_is_impossible(method):
    k = pp.PERMEABILITY_METHODS[method](np.array([0.0, -0.05]), np.array([0.25, 0.25]))
    assert np.all(np.isnan(k))


def test_permeability_methods_disagree_by_a_meaningful_factor():
    """The headline caveat of the estimate_permeability tool, asserted rather
    than merely documented: on identical, exactly-known inputs the published
    correlations differ by nearly a factor of two."""
    estimates = [pp.PERMEABILITY_METHODS[m]([0.20], [0.25])[0] for m in pp.PERMEABILITY_METHODS]
    assert max(estimates) / min(estimates) > 1.5
