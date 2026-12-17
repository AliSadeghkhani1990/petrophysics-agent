"""Tests for physical range validation.

The behaviour under test is mostly about *restraint*: the validator has to fire
on real errors and stay quiet otherwise. A validator that warns about every
interval trains everyone — human and model alike — to ignore it, so the
"stays quiet" cases below are as load-bearing as the "catches it" cases.
"""

from __future__ import annotations

import numpy as np
import pytest

from petroagent.core import validate as v

# --------------------------------------------------------------------------- #
# Clean cases must stay silent
# --------------------------------------------------------------------------- #


def test_ordinary_porosity_produces_no_findings():
    report = v.validate_curve("PHI", [0.18, 0.22, 0.25, 0.20])
    assert report.severity == "ok"
    assert report.ok
    assert report.findings == []
    assert "all within physical range" in report.summary()


def test_ordinary_saturation_is_silent_at_the_bounds():
    """Sw of exactly 0 and 1 are legitimate, not edge-case errors."""
    report = v.validate_curve("SW", [0.0, 0.5, 1.0])
    assert report.severity == "ok"


def test_units_are_reported_from_the_spec():
    assert v.validate_curve("RHOB", [2.4]).units == "g/cm3"
    assert v.validate_curve("GR", [50.0]).units == "API"


# --------------------------------------------------------------------------- #
# Hard bounds -> error
# --------------------------------------------------------------------------- #


def test_saturation_above_one_is_an_error():
    report = v.validate_curve("SW", [0.3, 1.4])
    assert report.severity == "error"
    assert not report.ok
    assert any(f.severity == "error" for f in report.findings)
    assert "physical maximum" in report.summary()


def test_negative_porosity_is_an_error():
    report = v.validate_curve("PHI", [-0.05, 0.2])
    assert report.severity == "error"
    finding = next(f for f in report.findings if f.severity == "error")
    assert finding.count == 1
    assert finding.fraction == pytest.approx(0.5)


def test_error_message_reports_the_extreme_value():
    report = v.validate_curve("SW", [0.3, 1.42])
    assert "1.42" in report.summary()


def test_all_null_curve_is_an_error():
    report = v.validate_curve("PHI", [np.nan, np.nan, np.nan])
    assert report.severity == "error"
    assert "no finite samples" in report.summary()
    assert report.n_finite == 0
    assert report.n_total == 3


# --------------------------------------------------------------------------- #
# Soft bounds -> warning, not error
# --------------------------------------------------------------------------- #


def test_high_but_possible_porosity_warns_without_erroring():
    """0.45 v/v is real in chalk. Report it; do not reject it."""
    report = v.validate_curve("PHI", [0.45])
    assert report.severity == "warning"
    assert report.ok, "a warning must not make the result unusable"
    assert "typical maximum" in report.summary()


def test_soft_warning_carries_the_explanatory_note():
    report = v.validate_curve("PHI", [0.45])
    assert "matrix density" in report.summary()


def test_widespread_soft_breach_escalates_the_message():
    """A handful of odd samples is noise; a fifth of the interval is a bad parameter."""
    occasional = v.validate_curve("PHI", [0.45] + [0.20] * 99)
    widespread = v.validate_curve("PHI", [0.45] * 50 + [0.20] * 50)
    assert "check the input parameters" not in occasional.summary()
    assert "check the input parameters" in widespread.summary()
    # Escalation changes the message, not the severity: both are still warnings.
    assert occasional.severity == "warning"
    assert widespread.severity == "warning"


def test_negative_neutron_porosity_is_allowed_by_hard_bounds():
    """Slightly negative NPHI is genuine in tight gas-bearing rock."""
    report = v.validate_curve("NPHI", [-0.02, 0.15])
    assert report.severity == "ok"


def test_strongly_negative_neutron_porosity_is_an_error():
    report = v.validate_curve("NPHI", [-0.40])
    assert report.severity == "error"


# --------------------------------------------------------------------------- #
# Null handling
# --------------------------------------------------------------------------- #


def test_null_fraction_is_computed_over_total_not_finite():
    report = v.validate_curve("PHI", [0.2, np.nan, 0.2, np.nan])
    assert report.n_total == 4
    assert report.n_finite == 2
    assert report.null_fraction == pytest.approx(0.5)


def test_majority_null_curve_warns():
    report = v.validate_curve("PHI", [0.2] + [np.nan] * 9)
    assert report.severity == "warning"
    assert "null" in report.summary()


def test_minority_null_curve_does_not_warn():
    report = v.validate_curve("PHI", [0.2] * 9 + [np.nan])
    assert report.severity == "ok"


def test_nulls_are_excluded_from_range_checks():
    """NaN must not be counted as out-of-range in either direction."""
    report = v.validate_curve("SW", [np.nan, 0.5])
    assert all("physical" not in f.message for f in report.findings)


# --------------------------------------------------------------------------- #
# Double-reporting
# --------------------------------------------------------------------------- #


def test_impossible_value_is_not_also_counted_as_merely_unusual():
    """A sample beyond the hard bound must be reported once, as an error."""
    report = v.validate_curve("PHI", [1.5])
    errors = [f for f in report.findings if f.severity == "error"]
    warnings = [f for f in report.findings if f.severity == "warning"]
    assert len(errors) == 1
    assert warnings == [], "the same sample should not raise a soft warning as well"


# --------------------------------------------------------------------------- #
# Unknown quantities and overrides
# --------------------------------------------------------------------------- #


def test_unknown_quantity_passes_through_without_inventing_bounds():
    report = v.validate_curve("PEF", [1.8, 5.0, 3.0])
    assert report.severity == "ok"
    assert report.units == "unknown"
    assert "no physical range registered" in report.findings[0].message


def test_spec_override_suppresses_a_field_specific_false_positive():
    """A chalk field would otherwise warn on every sample."""
    chalk = v.RangeSpec("v/v", hard_min=0.0, hard_max=1.0, soft_min=0.0, soft_max=0.50)
    default_report = v.validate_curve("PHI", [0.44])
    chalk_report = v.validate_curve("PHI", [0.44], spec=chalk)
    assert default_report.severity == "warning"
    assert chalk_report.severity == "ok"


def test_quantity_name_is_case_insensitive():
    assert v.validate_curve("phi", [0.2]).quantity == "PHI"
    assert v.validate_curve("Phi", [1.5]).severity == "error"


# --------------------------------------------------------------------------- #
# Scalar parameter validation
# --------------------------------------------------------------------------- #


def test_plausible_archie_parameters_pass():
    assert v.validate_scalar("M", 2.0).severity == "ok"
    assert v.validate_scalar("N", 2.0).severity == "ok"
    assert v.validate_scalar("RW", 0.05).severity == "ok"


def test_impossible_cementation_exponent_is_an_error():
    assert v.validate_scalar("M", 8.0).severity == "error"


def test_unusual_but_possible_cementation_exponent_only_warns():
    """m = 2.8 happens in vuggy carbonate. Flag it, do not refuse it."""
    assert v.validate_scalar("M", 2.8).severity == "warning"


def test_seawater_resistivity_as_rw_only_warns():
    # ~0.2 ohm.m at surface temperature: plausible, worth a caveat
    assert v.validate_scalar("RW", 0.2).severity == "ok"
    # 5 ohm.m would be very fresh formation water — unusual, not impossible
    assert v.validate_scalar("RW", 5.0).severity == "warning"


# --------------------------------------------------------------------------- #
# Serialisation contract
# --------------------------------------------------------------------------- #


def test_report_serialises_to_plain_json_types():
    import json

    report = v.validate_curve("SW", [0.3, 1.4, np.nan])
    payload = report.to_dict()
    json.dumps(payload)  # must not raise

    assert payload["quantity"] == "SW"
    assert payload["severity"] == "error"
    assert payload["n_total"] == 3
    assert payload["n_finite"] == 2
    assert isinstance(payload["findings"], list)
    assert set(payload["findings"][0]) == {
        "quantity", "severity", "message", "count", "fraction"
    }


def test_range_spec_rejects_inverted_bounds():
    with pytest.raises(ValueError):
        v.RangeSpec("v/v", hard_min=1.0, hard_max=0.0)


def test_every_registered_spec_is_internally_consistent():
    """Guard against a typo in the table itself."""
    for name, spec in v.PHYSICAL_RANGES.items():
        assert spec.hard_min < spec.hard_max, name
        if spec.soft_min is not None:
            assert spec.hard_min <= spec.soft_min <= spec.hard_max, name
        if spec.soft_max is not None:
            assert spec.hard_min <= spec.soft_max <= spec.hard_max, name
        if spec.soft_min is not None and spec.soft_max is not None:
            assert spec.soft_min <= spec.soft_max, name
