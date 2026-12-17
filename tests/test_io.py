"""Tests for the HDF5 well store reader.

Two themes run through these: the store must never silently return the wrong
thing (an empty interval, a misaligned curve pair), and every error must name
what *was* available, because those messages are what the agent uses to correct
itself.
"""

from __future__ import annotations

import numpy as np
import pytest

from petroagent.core.io import (
    CURVE_DESCRIPTIONS,
    CURVE_UNITS,
    LITHOLOGY_NAMES,
    CurveNotFoundError,
    WellNotFoundError,
    WellStore,
    clean_sentinels,
    well_name_to_id,
)

# --------------------------------------------------------------------------- #
# Name handling
# --------------------------------------------------------------------------- #


def test_slash_in_well_name_becomes_a_safe_group_id():
    """`/` is the HDF5 path separator and every Norwegian well name contains it."""
    assert well_name_to_id("15/9-13") == "15_9-13"
    assert well_name_to_id("30/3-5 S") == "30_3-5_S"


def test_original_name_is_preserved_not_the_sanitised_one(store):
    assert "15/9-A1" in store.well_names()
    assert "15_9-A1" not in store.well_names()


@pytest.mark.parametrize("spelling", ["15/9-A1", "15_9-A1", "15/9-a1", " 15/9-A1 "])
def test_lookup_tolerates_the_spellings_a_model_actually_produces(store, spelling):
    """A model reproducing a name from earlier in a conversation drifts on
    punctuation and case. Failing on that is a tool failure caused by nothing."""
    assert store.has_well(spelling)


def test_unknown_well_error_lists_the_real_wells(store):
    with pytest.raises(WellNotFoundError, match="15/9-A1"):
        store.read_curve("NO-SUCH-WELL", "GR")


# --------------------------------------------------------------------------- #
# Sentinels
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("sentinel", [-999.25, -999.0, 999.25, -9999.0])
def test_las_null_sentinels_become_nan(sentinel):
    """A -999 loaded as a real measurement poisons every statistic over the interval."""
    cleaned = clean_sentinels(np.array([1.0, sentinel, 3.0]))
    assert np.isnan(cleaned[1])
    np.testing.assert_allclose(cleaned[[0, 2]], [1.0, 3.0])


def test_cleaning_leaves_genuine_values_alone():
    values = np.array([-999.24, -998.0, 0.0, 2.65])
    np.testing.assert_allclose(clean_sentinels(values), values)


def test_cleaning_does_not_mutate_the_input():
    original = np.array([1.0, -999.25])
    clean_sentinels(original)
    assert original[1] == -999.25


# --------------------------------------------------------------------------- #
# Inventory
# --------------------------------------------------------------------------- #


def test_list_wells_reports_range_and_curves(store):
    wells = {w["well"]: w for w in store.list_wells()}
    assert set(wells) == {"15/9-A1", "15/9-B2"}
    assert wells["15/9-A1"]["depth_min_m"] == pytest.approx(2400.0, abs=0.1)
    assert "RDEP" in wells["15/9-A1"]["curves"]
    assert "RDEP" not in wells["15/9-B2"]["curves"]


def test_well_info_carries_units_and_descriptions(store):
    """The agent has to choose a curve; it needs to know what each one measures."""
    info = store.well_info("15/9-A1")
    by_mnemonic = {c["mnemonic"]: c for c in info["curves"]}
    assert by_mnemonic["RHOB"]["units"] == CURVE_UNITS["RHOB"] == "g/cm3"
    assert by_mnemonic["NPHI"]["units"] == "v/v", "not percent — porosity depends on this"
    assert "shale indicator" in by_mnemonic["GR"]["description"]


def test_well_info_reports_partial_coverage(store):
    """DTC has a 20 m gap; coverage must reflect that rather than reading 100%."""
    info = store.well_info("15/9-A1")
    coverage = {c["mnemonic"]: c["coverage"] for c in info["curves"]}
    assert coverage["GR"] == pytest.approx(1.0)
    assert 0.8 < coverage["DTC"] < 1.0


def test_every_stored_curve_has_a_registered_unit(store):
    for well in store.well_names():
        for mnemonic in store.curve_names(well):
            assert mnemonic in CURVE_UNITS, f"{mnemonic} has no unit registered"
            assert mnemonic in CURVE_DESCRIPTIONS, f"{mnemonic} has no description"


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #


def test_full_curve_read_matches_the_sample_count(store):
    depth, values = store.read_curve("15/9-A1", "GR")
    assert depth.size == values.size == store.well_info("15/9-A1")["n_samples"]


def test_interval_read_is_inclusive_and_bounded(store):
    depth, _ = store.read_curve("15/9-A1", "GR", top=2500.0, base=2520.0)
    assert depth.min() >= 2500.0
    assert depth.max() <= 2520.0


def test_interval_read_returns_the_expected_values(store):
    """The fixture sand is GR 20 API; anything else means a misaligned slice."""
    _, gr = store.read_curve("15/9-A1", "GR", top=2505.0, base=2515.0)
    np.testing.assert_allclose(gr, 20.0)


def test_mnemonic_lookup_is_case_insensitive(store):
    _, upper = store.read_curve("15/9-A1", "GR", top=2505.0, base=2515.0)
    _, lower = store.read_curve("15/9-A1", "gr", top=2505.0, base=2515.0)
    np.testing.assert_allclose(upper, lower)


def test_missing_curve_names_what_is_available(store):
    """The agent's correct response is to pick another method or say it cannot
    be done — it can only do that if told what exists."""
    with pytest.raises(CurveNotFoundError) as exc:
        store.read_curve("15/9-B2", "RDEP")
    assert "GR" in str(exc.value)
    assert "RDEP" in str(exc.value)


def test_empty_interval_raises_instead_of_returning_nothing(store):
    """Statistics over zero samples would be reported as though they meant something."""
    with pytest.raises(ValueError, match="no samples"):
        store.read_curve("15/9-A1", "GR", top=9000.0, base=9500.0)


def test_empty_interval_error_states_the_logged_range(store):
    with pytest.raises(ValueError, match=r"2400.*2599|2400.*2600"):
        store.read_curve("15/9-A1", "GR", top=9000.0, base=9500.0)


def test_inverted_interval_is_rejected(store):
    with pytest.raises(ValueError, match="above"):
        store.read_curve("15/9-A1", "GR", top=2550.0, base=2450.0)


def test_read_curves_returns_one_shared_depth_axis(store):
    """Petrophysics is elementwise across curves; a shared axis removes a whole
    class of alignment bug."""
    depth, curves = store.read_curves(
        "15/9-A1", ["GR", "RHOB", "NPHI", "RDEP"], top=2500.0, base=2520.0
    )
    assert set(curves) == {"GR", "RHOB", "NPHI", "RDEP"}
    for values in curves.values():
        assert values.size == depth.size


def test_read_curves_propagates_a_missing_curve(store):
    with pytest.raises(CurveNotFoundError):
        store.read_curves("15/9-B2", ["GR", "RDEP"])


def test_nulls_survive_the_read_as_nan(store):
    _, dtc = store.read_curve("15/9-A1", "DTC", top=2565.0, base=2575.0)
    assert np.isnan(dtc).all()


# --------------------------------------------------------------------------- #
# Zones
# --------------------------------------------------------------------------- #


def test_zones_are_returned_in_depth_order(store):
    zones = store.zones("15/9-A1", kind="GROUP")
    assert [z.name for z in zones] == ["HORDALAND GP.", "VIKING GP.", "DUNLIN GP."]
    assert all(a.top <= b.top for a, b in zip(zones, zones[1:], strict=False))


def test_group_and_formation_are_separate_kinds(store):
    groups = store.zones("15/9-A1", kind="GROUP")
    formations = store.zones("15/9-A1", kind="FORMATION")
    assert len(groups) == 3
    assert {z.name for z in formations} == {"DRAUPNE FM.", "SOGNEFJORD FM."}


def test_zone_thickness(store):
    viking = next(z for z in store.zones("15/9-A1") if z.name == "VIKING GP.")
    assert viking.thickness == pytest.approx(90.0)


@pytest.mark.parametrize("query", ["Viking", "VIKING GP.", "viking gp.", " viking "])
def test_zone_lookup_is_forgiving_about_suffix_and_case(store, query):
    """A user saying "the Viking" should not need to know the store spells it
    "VIKING GP."."""
    zone = store.find_zone("15/9-A1", query)
    assert zone is not None and zone.name == "VIKING GP."


def test_zone_lookup_finds_formations_too(store):
    zone = store.find_zone("15/9-A1", "Sognefjord")
    assert zone is not None and zone.top == pytest.approx(2500.0)


def test_unknown_zone_returns_none_rather_than_guessing(store):
    assert store.find_zone("15/9-A1", "Kimmeridge") is None


def test_zone_bounds_drive_a_read(store):
    """The point of zones: ask about a name, get the right rock."""
    zone = store.find_zone("15/9-A1", "Sognefjord")
    _, gr = store.read_curve("15/9-A1", "GR", top=zone.top, base=zone.base)
    assert gr.mean() == pytest.approx(20.0, abs=1.0), "should be the clean sand"


# --------------------------------------------------------------------------- #
# Lithology
# --------------------------------------------------------------------------- #


def test_lithology_codes_resolve_to_names(store):
    _, codes = store.read_lithology("15/9-A1", top=2505.0, base=2515.0)
    assert {LITHOLOGY_NAMES[int(c)] for c in np.unique(codes)} == {"Sandstone"}


def test_lithology_absent_raises_the_curve_error(store):
    with pytest.raises(CurveNotFoundError):
        store.read_lithology("15/9-B2")


# --------------------------------------------------------------------------- #
# Store-level behaviour
# --------------------------------------------------------------------------- #


def test_metadata_records_provenance(store):
    meta = store.metadata
    assert "source" in meta
    assert "licence_logs" in meta


def test_len_and_repr(store):
    assert len(store) == 2
    assert "2 wells" in repr(store)


def test_missing_store_file_explains_how_to_build_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_store"), WellStore.open(tmp_path / "nope.h5"):
        pass


def test_store_closes_after_the_context_exits(store_path):
    """The file handle must be released, not left open for the process lifetime.

    h5py surfaces a read against a closed file as KeyError with an 'invalid
    identifier' message.
    """
    with WellStore.open(store_path) as opened:
        assert len(opened) == 2
    with pytest.raises(KeyError, match="invalid identifier"):
        opened.read_curve("15/9-A1", "GR")


# --------------------------------------------------------------------------- #
# Integration with the maths layer
# --------------------------------------------------------------------------- #


def test_full_chain_over_the_fixture_sand_gives_pay(store):
    """End to end on rock whose answer is known by construction.

    Clean sand: GR 20, RHOB 2.20, RDEP 40, Rw 0.05.
      Vsh  ~ 0                       (GR at the clean endpoint)
      phiD = (2.65-2.20)/1.65 = 0.2727
      Sw   = (1/0.2727^2 * 0.05/40)^0.5 = 0.1296
      -> net pay
    """
    from petroagent.core import petrophysics as pp

    depth, curves = store.read_curves(
        "15/9-A1", ["GR", "RHOB", "RDEP"], top=2505.0, base=2515.0
    )
    vsh = pp.vshale_from_gr(curves["GR"], gr_clean=20.0, gr_shale=120.0, method="linear")
    phi = pp.porosity_density(curves["RHOB"])
    sw = pp.water_saturation_archie(curves["RDEP"], phi, rw=0.05)
    flag = pp.net_reservoir_flag(vsh, phi, sw)

    assert vsh.mean() == pytest.approx(0.0, abs=1e-9)
    assert phi.mean() == pytest.approx(0.2727, abs=1e-3)
    assert sw.mean() == pytest.approx(0.1296, abs=1e-3)
    assert flag.all()


def test_washout_interval_is_caught_by_validation(store):
    """The fixture has a 5 m washout with RHOB 1.35 — physically real, and a
    density porosity computed there is meaningless. The validator must say so."""
    from petroagent.core import petrophysics as pp
    from petroagent.core.validate import validate_curve

    _, curves = store.read_curves("15/9-A1", ["RHOB", "CALI"], top=2450.0, base=2455.0)
    assert curves["CALI"].mean() > 15.0, "fixture should show an enlarged hole"

    phi = pp.porosity_density(curves["RHOB"])
    report = validate_curve("PHI", phi)
    assert report.severity in ("warning", "error")
