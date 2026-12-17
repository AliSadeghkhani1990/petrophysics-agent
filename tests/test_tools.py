"""Tests for the tool layer.

Three things are under test, in rough order of importance:

1. **The tools compute the right numbers.** The fixture sand has known-by-
   construction properties, so the expected values are arithmetic, not snapshots.
2. **Every way the model can get it wrong returns usable data.** Bad well, bad
   zone, bad result_id, wrong quantity, mismatched intervals. None of these may
   raise; all must name what was actually available.
3. **Assumptions are recorded and surfaced.** A parameter the tool chose on the
   agent's behalf must appear in ``context.assumptions`` and in the warnings, or
   the agent cannot state it and the answer is not defensible.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from petroagent.core.io import WellStore
from petroagent.tools import REGISTRY, ResultStore, ToolContext


@pytest.fixture
def ctx(store_path):
    with WellStore.open(store_path) as wells:
        yield ToolContext(wells=wells, results=ResultStore())


def call(ctx, name, **kwargs):
    return REGISTRY.call(name, kwargs, context=ctx)


# --------------------------------------------------------------------------- #
# Registry shape
# --------------------------------------------------------------------------- #


def test_all_tools_are_registered():
    assert set(REGISTRY.names()) == {
        "list_wells",
        "get_well_info",
        "load_curve",
        "describe_lithology",
        "compute_vshale",
        "compute_porosity",
        "compute_sw_archie",
        "flag_net_reservoir",
        "summarize_zone",
        "estimate_permeability",
        "plot_log_track",
    }


def test_every_tool_schema_is_valid_and_documented():
    for spec in REGISTRY:
        assert spec.description.strip(), f"{spec.name} has no description"
        assert len(spec.description) > 80, f"{spec.name}: description too thin to choose on"
        for param, schema in spec.parameters["properties"].items():
            assert schema.get("description"), f"{spec.name}.{param} undescribed"
            assert "type" in schema, f"{spec.name}.{param} has no type"


def test_context_is_never_exposed_as_a_model_argument():
    """The model must not be able to nominate its own data source."""
    for spec in REGISTRY:
        assert "context" not in spec.parameters["properties"], spec.name


def test_schema_exports_are_serialisable_and_stable():
    first = json.dumps(REGISTRY.to_anthropic_schema(), sort_keys=True)
    second = json.dumps(REGISTRY.to_anthropic_schema(), sort_keys=True)
    assert first == second
    json.dumps(REGISTRY.to_openai_schema())


# --------------------------------------------------------------------------- #
# Discovery tools
# --------------------------------------------------------------------------- #


def test_list_wells(ctx):
    result = call(ctx, "list_wells")
    assert result.ok
    assert result.value["n_wells"] == 2


def test_get_well_info_reports_curves_and_zones(ctx):
    result = call(ctx, "get_well_info", well="15/9-A1")
    assert result.ok
    assert {z["name"] for z in result.value["zones"]} == {
        "HORDALAND GP.", "VIKING GP.", "DUNLIN GP."
    }
    assert any(c["mnemonic"] == "RHOB" for c in result.value["curves"])


def test_unknown_well_lists_the_real_ones(ctx):
    result = call(ctx, "get_well_info", well="99/9-Z9")
    assert not result.ok
    assert "15/9-A1" in result.hint


def test_load_curve_returns_a_handle_not_an_array(ctx):
    result = call(ctx, "load_curve", well="15/9-A1", curve="GR", top=2505.0, base=2515.0)
    assert result.ok
    assert result.value["result_id"] == "GR_1"
    assert result.value["statistics"]["mean"] == pytest.approx(20.0)
    assert "values" not in result.value
    json.loads(result.to_json())  # must be serialisable — no raw arrays


def test_load_curve_by_zone_name(ctx):
    result = call(ctx, "load_curve", well="15/9-A1", curve="GR", zone="Sognefjord")
    assert result.ok
    assert result.value["statistics"]["mean"] == pytest.approx(20.0, abs=1.0)


def test_missing_curve_suggests_an_alternative_path(ctx):
    result = call(ctx, "load_curve", well="15/9-B2", curve="RDEP")
    assert not result.ok
    assert "cannot be answered" in result.hint


def test_single_depth_bound_is_rejected_as_ambiguous(ctx):
    result = call(ctx, "load_curve", well="15/9-A1", curve="GR", top=2500.0)
    assert not result.ok
    assert "ambiguous" in result.hint


def test_unknown_zone_lists_the_available_zones(ctx):
    result = call(ctx, "load_curve", well="15/9-A1", curve="GR", zone="Kimmeridge")
    assert not result.ok
    assert "VIKING GP." in result.hint


def test_explicit_depths_win_over_zone_but_say_so(ctx):
    result = call(
        ctx, "load_curve", well="15/9-A1", curve="GR", top=2505.0, base=2515.0, zone="Dunlin"
    )
    assert result.ok
    assert any("depths were used" in w for w in result.warnings)


def test_describe_lithology(ctx):
    result = call(ctx, "describe_lithology", well="15/9-A1", top=2505.0, base=2515.0)
    assert result.ok
    assert result.value["composition"][0]["lithology"] == "Sandstone"


# --------------------------------------------------------------------------- #
# Vshale
# --------------------------------------------------------------------------- #


def test_vshale_with_explicit_endpoints_is_exact(ctx):
    """Fixture sand is GR 20 with clean endpoint 20 -> Vsh 0."""
    result = call(
        ctx, "compute_vshale", well="15/9-A1", top=2505.0, base=2515.0,
        gr_clean=20.0, gr_shale=120.0, method="linear",
    )
    assert result.ok
    assert result.value["statistics"]["mean"] == pytest.approx(0.0, abs=1e-9)
    assert result.value["result_id"] == "VSH_1"


def test_vshale_records_auto_picked_endpoints_as_assumptions(ctx):
    result = call(ctx, "compute_vshale", well="15/9-A1", zone="Viking")
    assert result.ok
    recorded = {a["parameter"] for a in ctx.assumptions}
    assert {"gr_clean", "gr_shale"} <= recorded
    assert any("assumed gr_clean" in w for w in result.warnings)
    assert any("state this in your answer" in w for w in result.warnings)


def test_vshale_refuses_to_auto_pick_where_gr_has_no_contrast(ctx):
    """Over the clean sand alone GR is constant, so there is no clean end and no
    shale end to interpolate between. Percentile endpoints there would rescale
    noise across the full 0-1 range and produce an entirely plausible-looking
    curve, so the tool refuses and explains instead."""
    result = call(ctx, "compute_vshale", well="15/9-A1", top=2505.0, base=2515.0)
    assert not result.ok
    assert "nearly constant" in result.error
    assert "wider interval" in result.hint


def test_vshale_still_works_on_a_constant_interval_with_explicit_endpoints(ctx):
    """Refusing to *guess* must not mean refusing to compute when told."""
    result = call(ctx, "compute_vshale", well="15/9-A1", top=2505.0, base=2515.0,
                  gr_clean=20.0, gr_shale=120.0)
    assert result.ok


def test_vshale_rejects_an_unknown_method(ctx):
    result = call(ctx, "compute_vshale", well="15/9-A1", zone="Viking", method="larionov")
    assert not result.ok
    assert "larionov_older" in result.hint


def test_vshale_rejects_swapped_endpoints(ctx):
    result = call(
        ctx, "compute_vshale", well="15/9-A1", zone="Viking", gr_clean=120.0, gr_shale=20.0
    )
    assert not result.ok
    assert "swapped" in result.error


def test_vshale_provenance_carries_the_parameters(ctx):
    result = call(
        ctx, "compute_vshale", well="15/9-A1", zone="Viking",
        gr_clean=20.0, gr_shale=120.0, method="larionov_older",
    )
    assert result.provenance["method"] == "larionov_older"
    assert result.provenance["parameters"]["gr_clean"] == 20.0


# --------------------------------------------------------------------------- #
# Porosity
# --------------------------------------------------------------------------- #


def test_density_porosity_matches_hand_arithmetic(ctx):
    """RHOB 2.20, matrix 2.65, fluid 1.0 -> (2.65-2.20)/1.65 = 0.27273."""
    result = call(
        ctx, "compute_porosity", well="15/9-A1", top=2505.0, base=2515.0, method="density"
    )
    assert result.ok
    assert result.value["statistics"]["mean"] == pytest.approx(0.27273, abs=1e-4)
    assert result.value["porosity_type"] == "total"


def test_matrix_density_follows_lithology(ctx):
    sand = call(ctx, "compute_porosity", well="15/9-A1", top=2505.0, base=2515.0,
                lithology="sandstone")
    lime = call(ctx, "compute_porosity", well="15/9-A1", top=2505.0, base=2515.0,
                lithology="limestone")
    assert lime.value["statistics"]["mean"] > sand.value["statistics"]["mean"]
    assert lime.provenance["parameters"]["rho_matrix"] == 2.71


def test_porosity_records_matrix_and_fluid_assumptions(ctx):
    call(ctx, "compute_porosity", well="15/9-A1", top=2505.0, base=2515.0)
    recorded = {a["parameter"] for a in ctx.assumptions}
    assert {"rho_matrix", "rho_fluid"} <= recorded


def test_effective_porosity_requires_both_arguments(ctx):
    vsh = call(ctx, "compute_vshale", well="15/9-A1", top=2505.0, base=2515.0,
               gr_clean=20.0, gr_shale=120.0)
    result = call(ctx, "compute_porosity", well="15/9-A1", top=2505.0, base=2515.0,
                  vsh_result_id=vsh.value["result_id"])
    assert not result.ok
    assert "phi_shale" in result.error


def test_effective_porosity_is_lower_than_total(ctx):
    vsh = call(ctx, "compute_vshale", well="15/9-A1", zone="Viking",
               gr_clean=20.0, gr_shale=120.0)
    total = call(ctx, "compute_porosity", well="15/9-A1", zone="Viking")
    effective = call(ctx, "compute_porosity", well="15/9-A1", zone="Viking",
                     vsh_result_id=vsh.value["result_id"], phi_shale=0.30)
    assert effective.value["porosity_type"] == "effective"
    assert effective.value["statistics"]["mean"] < total.value["statistics"]["mean"]


def test_porosity_refuses_a_vsh_curve_from_a_different_interval(ctx):
    vsh = call(ctx, "compute_vshale", well="15/9-A1", zone="Viking",
               gr_clean=20.0, gr_shale=120.0)
    result = call(ctx, "compute_porosity", well="15/9-A1", top=2505.0, base=2515.0,
                  vsh_result_id=vsh.value["result_id"], phi_shale=0.3)
    assert not result.ok
    assert "same interval" in result.hint


def test_sonic_porosity_uses_dtc(ctx):
    result = call(ctx, "compute_porosity", well="15/9-A1", top=2505.0, base=2515.0,
                  method="sonic")
    assert result.ok
    # (95 - 55.5) / (189 - 55.5) = 0.29588
    assert result.value["statistics"]["mean"] == pytest.approx(0.29588, abs=1e-4)


def test_sonic_porosity_fails_where_dtc_is_null(ctx):
    """The fixture has a 20 m sonic gap; the result must be flagged, not silently
    averaged over nothing."""
    result = call(ctx, "compute_porosity", well="15/9-A1", top=2565.0, base=2575.0,
                  method="sonic")
    assert not result.ok or any("null" in w for w in result.warnings)


def test_gas_corrected_method_differs_from_arithmetic(ctx):
    arith = call(ctx, "compute_porosity", well="15/9-A1", zone="Viking",
                 method="neutron_density")
    gas = call(ctx, "compute_porosity", well="15/9-A1", zone="Viking",
               method="neutron_density_gas")
    assert arith.value["statistics"]["mean"] != pytest.approx(
        gas.value["statistics"]["mean"], abs=1e-6
    )


# --------------------------------------------------------------------------- #
# Saturation
# --------------------------------------------------------------------------- #


def _sand_curves(ctx):
    vsh = call(ctx, "compute_vshale", well="15/9-A1", top=2505.0, base=2515.0,
               gr_clean=20.0, gr_shale=120.0)
    phi = call(ctx, "compute_porosity", well="15/9-A1", top=2505.0, base=2515.0)
    return vsh.value["result_id"], phi.value["result_id"]


def test_archie_matches_hand_arithmetic(ctx):
    """phi 0.272727, Rt 40, Rw 0.05, a=1, m=n=2.

      F  = a / phi^m   = 1 / 0.272727^2 = 13.4444
      Sw = (F Rw / Rt)^(1/n) = (13.4444 * 0.05 / 40)^0.5
         = 0.0168056^0.5 = 0.129636
    """
    _, phi_id = _sand_curves(ctx)
    result = call(ctx, "compute_sw_archie", phi_result_id=phi_id, rw=0.05)
    assert result.ok
    assert result.value["statistics"]["mean"] == pytest.approx(0.129636, abs=1e-4)


def test_archie_records_rw_when_not_supplied(ctx):
    _, phi_id = _sand_curves(ctx)
    result = call(ctx, "compute_sw_archie", phi_result_id=phi_id)
    assert result.ok
    assert any(a["parameter"] == "rw" for a in ctx.assumptions)
    assert any("assumed rw" in w for w in result.warnings)


def test_archie_warns_when_no_vsh_was_supplied_to_check_against(ctx):
    _, phi_id = _sand_curves(ctx)
    result = call(ctx, "compute_sw_archie", phi_result_id=phi_id, rw=0.05)
    assert any("clean-formation assumption could not be checked" in w or
               "could not be checked" in w for w in result.warnings)


def test_archie_warns_when_the_formation_is_too_shaly(ctx):
    """The classic petrophysical error: applying a clean-formation model in shale.
    The fixture shale is GR 120, so Vsh is ~1.0 there."""
    vsh = call(ctx, "compute_vshale", well="15/9-A1", top=2530.0, base=2550.0,
               gr_clean=20.0, gr_shale=120.0)
    phi = call(ctx, "compute_porosity", well="15/9-A1", top=2530.0, base=2550.0)
    result = call(ctx, "compute_sw_archie", phi_result_id=phi.value["result_id"],
                  rw=0.05, vsh_result_id=vsh.value["result_id"])
    assert result.ok
    assert any("Archie" in w and "overestimate" in w for w in result.warnings)
    assert any("Simandoux" in w for w in result.warnings)


def test_archie_rejects_a_vshale_curve_passed_as_porosity(ctx):
    """Both are fractions in [0,1], so nothing downstream would fail — the answer
    would simply be wrong. The type check is the only thing that catches it."""
    vsh_id, _ = _sand_curves(ctx)
    result = call(ctx, "compute_sw_archie", phi_result_id=vsh_id, rw=0.05)
    assert not result.ok
    assert "needs PHI" in result.error


def test_archie_unknown_result_id_lists_what_exists(ctx):
    _sand_curves(ctx)
    result = call(ctx, "compute_sw_archie", phi_result_id="PHI_42", rw=0.05)
    assert not result.ok
    assert "PHI_1" in result.hint


def test_archie_reports_bulk_volume_water(ctx):
    _, phi_id = _sand_curves(ctx)
    result = call(ctx, "compute_sw_archie", phi_result_id=phi_id, rw=0.05)
    # BVW = phi * Sw = 0.272727 * 0.129636 = 0.035355
    assert result.value["bulk_volume_water"]["mean"] == pytest.approx(0.035355, abs=1e-4)


def test_archie_flags_an_implausible_cementation_exponent(ctx):
    _, phi_id = _sand_curves(ctx)
    result = call(ctx, "compute_sw_archie", phi_result_id=phi_id, rw=0.05, m=8.0)
    assert any("M" in v["quantity"] and v["severity"] == "error" for v in result.validation)


# --------------------------------------------------------------------------- #
# Net reservoir
# --------------------------------------------------------------------------- #


def test_net_pay_over_the_fixture_sand_is_the_whole_interval(ctx):
    vsh_id, phi_id = _sand_curves(ctx)
    sw = call(ctx, "compute_sw_archie", phi_result_id=phi_id, rw=0.05)
    result = call(ctx, "flag_net_reservoir", vsh_result_id=vsh_id, phi_result_id=phi_id,
                  sw_result_id=sw.value["result_id"])
    assert result.ok
    assert result.value["kind"] == "net pay"
    assert result.value["net_to_gross"] == pytest.approx(1.0, abs=0.02)


def test_omitting_saturation_gives_net_reservoir_not_net_pay(ctx):
    vsh_id, phi_id = _sand_curves(ctx)
    result = call(ctx, "flag_net_reservoir", vsh_result_id=vsh_id, phi_result_id=phi_id)
    assert result.value["kind"] == "net reservoir"


def test_net_reservoir_records_cutoff_assumptions(ctx):
    vsh_id, phi_id = _sand_curves(ctx)
    call(ctx, "flag_net_reservoir", vsh_result_id=vsh_id, phi_result_id=phi_id)
    recorded = {a["parameter"] for a in ctx.assumptions}
    assert {"vsh_max", "phi_min"} <= recorded


def test_net_reservoir_refuses_mismatched_intervals(ctx):
    vsh = call(ctx, "compute_vshale", well="15/9-A1", zone="Viking",
               gr_clean=20.0, gr_shale=120.0)
    phi = call(ctx, "compute_porosity", well="15/9-A1", top=2505.0, base=2515.0)
    result = call(ctx, "flag_net_reservoir", vsh_result_id=vsh.value["result_id"],
                  phi_result_id=phi.value["result_id"])
    assert not result.ok
    assert "same interval" in result.hint


def test_net_reservoir_refuses_curves_from_different_wells(ctx):
    vsh = call(ctx, "compute_vshale", well="15/9-A1", top=3000.0, base=3050.0,
               gr_clean=20.0, gr_shale=120.0)
    # 15/9-B2 covers 3000-3050 with the same sample count
    phi = call(ctx, "compute_porosity", well="15/9-B2", top=3000.0, base=3050.0)
    if vsh.ok and phi.ok:
        result = call(ctx, "flag_net_reservoir", vsh_result_id=vsh.value["result_id"],
                      phi_result_id=phi.value["result_id"])
        assert not result.ok
        assert "different wells" in result.hint or "samples" in result.error


def test_zero_net_prompts_a_parameter_check_rather_than_a_bare_zero(ctx):
    vsh_id, phi_id = _sand_curves(ctx)
    result = call(ctx, "flag_net_reservoir", vsh_result_id=vsh_id, phi_result_id=phi_id,
                  phi_min=0.99)
    assert result.value["net_thickness_m"] == 0.0
    assert any("check that the cut-offs" in w for w in result.warnings)


# --------------------------------------------------------------------------- #
# Summary, permeability, plotting
# --------------------------------------------------------------------------- #


def test_summarize_zone_covers_every_curve(ctx):
    result = call(ctx, "summarize_zone", well="15/9-A1", zone="Viking")
    assert result.ok
    assert set(result.value["curves"]) >= {"GR", "RHOB", "NPHI", "RDEP"}


def test_summarize_zone_flags_the_washout(ctx):
    """The fixture has a 5 m washed-out interval; density porosity there is junk."""
    result = call(ctx, "summarize_zone", well="15/9-A1", top=2440.0, base=2465.0)
    assert result.ok
    assert result.value["hole_quality"] is not None
    assert any("washed out" in w or "enlarged borehole" in w for w in result.warnings)


def test_permeability_reports_all_three_correlations_and_the_spread(ctx):
    _, phi_id = _sand_curves(ctx)
    result = call(ctx, "estimate_permeability", phi_result_id=phi_id, swirr=0.25)
    assert result.ok
    assert set(result.value["methods"]) == {"timur", "coates", "morris_biggs"}
    assert result.value["spread"]["low_mD"] <= result.value["spread"]["high_mD"]


def test_permeability_always_says_it_is_an_estimate(ctx):
    _, phi_id = _sand_curves(ctx)
    result = call(ctx, "estimate_permeability", phi_result_id=phi_id, swirr=0.25)
    assert any("not measured by any wireline log" in w for w in result.warnings)


def test_permeability_uses_geometric_mean(ctx):
    """Permeability spans orders of magnitude; an arithmetic mean is dominated by
    the single best sample."""
    _, phi_id = _sand_curves(ctx)
    result = call(ctx, "estimate_permeability", phi_result_id=phi_id, swirr=0.25,
                  method="timur")
    timur = result.value["methods"]["timur"]
    assert timur["geometric_mean_mD"] <= timur["statistics"]["mean"] + 1e-6
    assert "geometric" in result.provenance["averaging"]


def test_permeability_rejects_an_impossible_swirr(ctx):
    _, phi_id = _sand_curves(ctx)
    result = call(ctx, "estimate_permeability", phi_result_id=phi_id, swirr=1.5)
    assert not result.ok


def test_plot_writes_a_file_and_describes_it_in_words(ctx, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    vsh_id, phi_id = _sand_curves(ctx)
    result = call(ctx, "plot_log_track", well="15/9-A1", top=2505.0, base=2515.0,
                  curves=["GR", "RHOB"], result_ids=[vsh_id, phi_id])
    assert result.ok
    assert (tmp_path / result.value["path"]).exists()
    description = result.value["description"]
    assert "GR" in description and "depth increasing downward" in description
    assert "RHOB" in description


def test_plot_skips_absent_curves_but_says_which(ctx, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = call(ctx, "plot_log_track", well="15/9-B2", curves=["GR", "RDEP"])
    assert result.ok
    assert any("RDEP" in w for w in result.warnings)


def test_plot_refuses_a_result_from_another_well(ctx, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _, phi_id = _sand_curves(ctx)
    result = call(ctx, "plot_log_track", well="15/9-B2", curves=["GR"], result_ids=[phi_id])
    assert not result.ok
    assert "different wells" in result.hint


# --------------------------------------------------------------------------- #
# Whole-workflow behaviour
# --------------------------------------------------------------------------- #


def test_a_full_chain_carries_provenance_end_to_end(ctx):
    vsh_id, phi_id = _sand_curves(ctx)
    sw = call(ctx, "compute_sw_archie", phi_result_id=phi_id, rw=0.05, vsh_result_id=vsh_id)
    net = call(ctx, "flag_net_reservoir", vsh_result_id=vsh_id, phi_result_id=phi_id,
               sw_result_id=sw.value["result_id"])

    assert net.provenance["inputs"] == {
        "vsh": vsh_id, "porosity": phi_id, "saturation": sw.value["result_id"]
    }
    assert net.provenance["cutoffs"]["vsh_max"] == 0.35
    assert sw.provenance["parameters"]["rw"] == 0.05


def test_every_tool_result_survives_json_serialisation(ctx):
    vsh_id, phi_id = _sand_curves(ctx)
    sw = call(ctx, "compute_sw_archie", phi_result_id=phi_id, rw=0.05)
    for result in [
        call(ctx, "list_wells"),
        call(ctx, "get_well_info", well="15/9-A1"),
        call(ctx, "load_curve", well="15/9-A1", curve="GR", zone="Viking"),
        call(ctx, "describe_lithology", well="15/9-A1", zone="Viking"),
        call(ctx, "summarize_zone", well="15/9-A1", zone="Viking"),
        call(ctx, "estimate_permeability", phi_result_id=phi_id),
        call(ctx, "flag_net_reservoir", vsh_result_id=vsh_id, phi_result_id=phi_id,
             sw_result_id=sw.value["result_id"]),
    ]:
        payload = json.loads(result.to_json())
        assert "ok" in payload
        assert _no_nan(payload), f"non-finite float survived serialisation: {result}"


def _no_nan(obj) -> bool:
    if isinstance(obj, dict):
        return all(_no_nan(v) for v in obj.values())
    if isinstance(obj, list):
        return all(_no_nan(v) for v in obj)
    if isinstance(obj, float):
        return np.isfinite(obj)
    return True


def test_a_usable_result_with_a_few_impossible_samples_does_not_fail(ctx):
    """Real logs contain a handful of physically impossible derived samples. The
    tool must caveat, not refuse — see ValidationReport.fatal."""
    result = call(ctx, "compute_porosity", well="15/9-A1", zone="Viking",
                  lithology="dolomite")
    assert result.ok, "a minority of out-of-range samples must not fail the tool"
    assert result.warnings


def test_a_genuinely_unusable_result_does_fail(ctx):
    """Sonic porosity over the all-null gap: nothing can be done with it."""
    result = call(ctx, "compute_porosity", well="15/9-A1", top=2565.0, base=2575.0,
                  method="sonic")
    assert not result.ok
