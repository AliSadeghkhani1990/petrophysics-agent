"""Physical range validation for log curves and derived properties.

Every quantity in petrophysics has bounds that come from physics, not from
convention: a porosity above unity is not an unusual rock, it is an arithmetic
error. This module turns those bounds into structured, machine-readable findings
that ride along in every tool result.

Why it exists at this layer
---------------------------
The agent is a language model. Asked for the average porosity of an interval, it
will happily relay 0.62 with the same confidence as 0.22, because 0.62 is a
perfectly plausible-looking number. Validation has to be a property of the tool
output, computed deterministically, rather than something the model is asked to
check — an instruction to "sanity-check your numbers" is a suggestion, whereas a
``severity: "error"`` field in the tool result is evidence the grader can score.

Two distinct kinds of finding
-----------------------------
``hard``
    Physically impossible. ``Sw = 1.4``, ``phi = -0.1``. Always an error.
``plausible``
    Possible but unusual enough to warrant a caveat — ``phi = 0.42`` in a
    consolidated sandstone is real in principle (unconsolidated sand, chalk) but
    far more often signals a wrong matrix density. Reported as a warning; the
    agent is expected to mention it rather than suppress it.

The separation matters because a validator that cries error at everything unusual
gets ignored, and a validator that only catches the impossible misses the
mistakes that actually happen.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

__all__ = [
    "RangeSpec",
    "PHYSICAL_RANGES",
    "Finding",
    "ValidationReport",
    "validate_curve",
    "validate_scalar",
]

Severity = Literal["ok", "warning", "error"]


@dataclass(frozen=True)
class RangeSpec:
    """Bounds for one physical quantity.

    ``hard_min``/``hard_max`` are physical impossibilities. ``soft_min``/
    ``soft_max`` bracket the range that is unremarkable for typical clastic and
    carbonate reservoirs; outside it the value is reported as a warning.
    """

    units: str
    hard_min: float
    hard_max: float
    soft_min: float | None = None
    soft_max: float | None = None
    note: str = ""

    def __post_init__(self) -> None:
        if self.hard_min >= self.hard_max:
            raise ValueError(f"hard_min must be below hard_max for {self.units!r}")


#: Bounds keyed by canonical quantity name. Curve aliases are resolved to these
#: names at the I/O boundary, so this table stays small and auditable.
PHYSICAL_RANGES: dict[str, RangeSpec] = {
    # --- measured logs ---
    "GR": RangeSpec(
        "API", hard_min=0.0, hard_max=1000.0, soft_min=0.0, soft_max=250.0,
        note="Above ~250 API suggests a hot shale, volcanic ash or uranium-rich zone.",
    ),
    "RHOB": RangeSpec(
        "g/cm3", hard_min=1.0, hard_max=3.5, soft_min=1.8, soft_max=3.0,
        note="Below ~1.8 usually means borehole washout rather than very light rock.",
    ),
    "NPHI": RangeSpec(
        "v/v", hard_min=-0.15, hard_max=1.0, soft_min=-0.05, soft_max=0.60,
        note="Slightly negative readings occur in tight gas-bearing rock and are real.",
    ),
    "DTC": RangeSpec(
        "us/ft", hard_min=30.0, hard_max=250.0, soft_min=40.0, soft_max=200.0,
    ),
    "RDEP": RangeSpec(
        "ohm.m", hard_min=0.01, hard_max=10000.0, soft_min=0.1, soft_max=2000.0,
    ),
    "CALI": RangeSpec("in", hard_min=0.0, hard_max=30.0, soft_min=5.0, soft_max=20.0),
    # --- derived properties ---
    "VSH": RangeSpec("v/v", hard_min=0.0, hard_max=1.0),
    "PHI": RangeSpec(
        "v/v", hard_min=0.0, hard_max=1.0, soft_min=0.0, soft_max=0.40,
        note="Above 0.40 is possible in chalk or unconsolidated sand, but far more "
             "often indicates a wrong matrix density.",
    ),
    "PHIE": RangeSpec("v/v", hard_min=0.0, hard_max=1.0, soft_min=0.0, soft_max=0.35),
    "SW": RangeSpec("v/v", hard_min=0.0, hard_max=1.0, soft_min=0.0, soft_max=1.0),
    "BVW": RangeSpec("v/v", hard_min=0.0, hard_max=1.0, soft_min=0.0, soft_max=0.30),
    # --- interpretive parameters ---
    "RW": RangeSpec(
        "ohm.m", hard_min=0.001, hard_max=10.0, soft_min=0.01, soft_max=1.0,
        note="Formation water resistivity at formation temperature.",
    ),
    "M": RangeSpec("-", hard_min=1.0, hard_max=3.5, soft_min=1.6, soft_max=2.4),
    "N": RangeSpec("-", hard_min=1.0, hard_max=3.5, soft_min=1.6, soft_max=2.4),
    "A": RangeSpec("-", hard_min=0.3, hard_max=2.0, soft_min=0.6, soft_max=1.2),
}


@dataclass
class Finding:
    """One validation observation about one quantity."""

    quantity: str
    severity: Severity
    message: str
    count: int = 0
    fraction: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "quantity": self.quantity,
            "severity": self.severity,
            "message": self.message,
            "count": self.count,
            "fraction": round(self.fraction, 6),
        }


@dataclass
class ValidationReport:
    """Aggregate result for one curve or scalar.

    Serialised into the ``validation`` block of every tool envelope. Deliberately
    plain data: the agent, the graders and a human reading a log all consume the
    same structure.
    """

    quantity: str
    units: str
    n_total: int = 0
    n_finite: int = 0
    findings: list[Finding] = field(default_factory=list)

    @property
    def severity(self) -> Severity:
        if any(f.severity == "error" for f in self.findings):
            return "error"
        if any(f.severity == "warning" for f in self.findings):
            return "warning"
        return "ok"

    @property
    def fatal(self) -> bool:
        """Is the result *unusable*, as opposed to merely flawed?

        This distinction was added after running the tools on real data. A density
        porosity computed over 3,457 samples of Viking Group came back with 113
        (3%) slightly negative — genuine rock where the sandstone matrix
        assumption does not quite hold. Treating that as a failed computation
        blocked the agent from an otherwise perfectly usable curve.

        So severity and usability are now separate questions. ``severity`` still
        reports "error", because those samples really are physically impossible
        and the agent must say so. ``fatal`` asks the different question of
        whether anything can be done with the result at all: no finite samples,
        or the majority of them out of physical range. Only ``fatal`` stops the
        run.

        Conflating the two makes a tool that cries failure on ordinary log data,
        and an agent that learns to ignore the failure flag.
        """
        return any(
            f.severity == "error" and f.fraction >= _FATAL_FRACTION for f in self.findings
        )

    @property
    def ok(self) -> bool:
        return not self.fatal

    @property
    def null_fraction(self) -> float:
        return 0.0 if self.n_total == 0 else 1.0 - self.n_finite / self.n_total

    def to_dict(self) -> dict[str, Any]:
        return {
            "quantity": self.quantity,
            "units": self.units,
            "severity": self.severity,
            "n_total": self.n_total,
            "n_finite": self.n_finite,
            "null_fraction": round(self.null_fraction, 6),
            "findings": [f.to_dict() for f in self.findings],
        }

    def summary(self) -> str:
        """One-line human/LLM-readable summary, for embedding in a tool result."""
        if self.severity == "ok" and self.null_fraction == 0.0:
            return f"{self.quantity}: {self.n_finite} samples, all within physical range."
        parts = [f"{self.quantity}: {self.n_finite}/{self.n_total} finite samples"]
        if self.null_fraction > 0:
            parts.append(f"{self.null_fraction:.1%} null")
        for finding in self.findings:
            parts.append(finding.message)
        return "; ".join(parts)


# Above this fraction of out-of-range samples, a warning is escalated: a handful
# of odd samples is noise, a fifth of the interval is a wrong parameter.
_ESCALATION_FRACTION = 0.20

# A curve that is almost entirely null is not a usable answer, whatever its range.
_NULL_WARN_FRACTION = 0.50

# Above this fraction of physically-impossible samples, the result is not merely
# flawed but unusable, and the tool reports failure rather than a caveat.
_FATAL_FRACTION = 0.50


def validate_curve(
    quantity: str,
    values: ArrayLike,
    *,
    spec: RangeSpec | None = None,
) -> ValidationReport:
    """Check an array against the bounds registered for ``quantity``.

    Unknown quantities are not an error — they produce a report with null
    statistics and no range findings, so a new curve can flow through the system
    before anyone has decided what its bounds are. That is preferable to either
    crashing or inventing bounds.

    Parameters
    ----------
    quantity
        Canonical name, e.g. ``"PHI"``. Case-insensitive.
    values
        The samples. ``NaN`` counts toward ``n_total`` but not ``n_finite``.
    spec
        Override the registered bounds, for a case where the caller knows better
        (a chalk field where ``PHI`` soft-max 0.40 would fire on every sample).
    """
    key = quantity.upper()
    spec = spec or PHYSICAL_RANGES.get(key)

    arr = np.asarray(values, dtype=np.float64).ravel()
    finite_mask = np.isfinite(arr)
    finite = arr[finite_mask]

    report = ValidationReport(
        quantity=key,
        units=spec.units if spec else "unknown",
        n_total=int(arr.size),
        n_finite=int(finite.size),
    )

    if report.null_fraction >= _NULL_WARN_FRACTION and report.n_total > 0:
        report.findings.append(
            Finding(
                key,
                "warning",
                f"{report.null_fraction:.1%} of samples are null; "
                "statistics over this interval are weakly supported",
                count=report.n_total - report.n_finite,
                fraction=report.null_fraction,
            )
        )

    if spec is None:
        report.findings.append(
            Finding(key, "ok", f"no physical range registered for {key!r}")
        )
        return report

    if finite.size == 0:
        report.findings.append(
            Finding(
                key,
                "error",
                f"{key} has no finite samples in this interval",
                count=report.n_total,
                fraction=1.0,
            )
        )
        return report

    n = float(finite.size)

    # --- hard bounds: physically impossible ---
    below = int(np.count_nonzero(finite < spec.hard_min))
    above = int(np.count_nonzero(finite > spec.hard_max))
    if below:
        report.findings.append(
            Finding(
                key, "error",
                f"{below} sample(s) below the physical minimum "
                f"{spec.hard_min} {spec.units} (min {finite.min():.4g})",
                count=below, fraction=below / n,
            )
        )
    if above:
        report.findings.append(
            Finding(
                key, "error",
                f"{above} sample(s) above the physical maximum "
                f"{spec.hard_max} {spec.units} (max {finite.max():.4g})",
                count=above, fraction=above / n,
            )
        )

    # --- soft bounds: possible but worth saying out loud ---
    for bound, comparison, label in (
        (spec.soft_min, np.less, "below the typical minimum"),
        (spec.soft_max, np.greater, "above the typical maximum"),
    ):
        if bound is None:
            continue
        # Do not double-report samples already flagged as physically impossible.
        within_hard = (finite >= spec.hard_min) & (finite <= spec.hard_max)
        count = int(np.count_nonzero(comparison(finite, bound) & within_hard))
        if not count:
            continue
        fraction = count / n
        severity: Severity = "warning"
        message = (
            f"{count} sample(s) ({fraction:.1%}) {label} {bound} {spec.units}"
        )
        if fraction >= _ESCALATION_FRACTION:
            message += " — check the input parameters before reporting this"
        if spec.note:
            message += f". {spec.note}"
        report.findings.append(
            Finding(key, severity, message, count=count, fraction=fraction)
        )

    return report


def validate_scalar(
    quantity: str,
    value: float,
    *,
    spec: RangeSpec | None = None,
) -> ValidationReport:
    """Validate a single value — an interpretive parameter such as ``Rw`` or ``m``.

    Used to catch a bad parameter *before* it is spent on a computation, rather
    than diagnosing the strange curve it produces afterwards.
    """
    return validate_curve(quantity, np.asarray([value], dtype=np.float64), spec=spec)
