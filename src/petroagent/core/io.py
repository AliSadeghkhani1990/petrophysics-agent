"""Reading well data out of the HDF5 store.

The store is written once by ``scripts/build_store.py`` and only ever read from
here. Keeping the schema definition in this module — rather than duplicating it
across the writer and the readers — means the two cannot drift apart.

Why HDF5 rather than the source CSV
-----------------------------------
The FORCE 2020 training file is a single 280 MB CSV of 1.17 million rows across
98 wells. Answering "what is the average porosity between 2800 and 2850 m in one
well" from that means parsing the whole file. In HDF5 the same question is a
slice of a contiguous float array: milliseconds instead of ~30 seconds.

That difference is not a micro-optimisation, it is what makes the agent usable.
An agent takes many tool calls to answer one question, and a multi-second tool
turns a ten-step plan into a minute of waiting. It also matters for the
evaluation harness, which runs the whole question set repeatedly.

Layout
------
::

    /                       attrs: source, licences, created_utc, builder
    /wells/<well_id>        attrs: name, x_loc, y_loc, depth_min/max, step, n
        depth               float32[n]        measured depth, metres
        curves/<MNEMONIC>   float32[n]        one dataset per curve
        lithology           int16[n]          FORCE lithofacies code
        zones               compound table    stratigraphic tops

``well_id`` is the well name with ``/`` replaced by ``_``, because ``/`` is the
HDF5 path separator and well names like ``15/9-13`` contain it. The original name
is preserved in an attribute and both spellings resolve on lookup.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np

__all__ = [
    "CURVE_UNITS",
    "CURVE_DESCRIPTIONS",
    "LITHOLOGY_NAMES",
    "NULL_SENTINELS",
    "WellStore",
    "WellNotFoundError",
    "CurveNotFoundError",
    "well_name_to_id",
    "clean_sentinels",
]

#: Canonical units for every curve carried in the store. Units live with the
#: data because unit confusion is a real and silent failure mode: a neutron log
#: in percent read as a fraction produces a porosity of 33.0.
CURVE_UNITS: dict[str, str] = {
    "GR": "API",
    "RHOB": "g/cm3",
    "NPHI": "v/v",
    "RDEP": "ohm.m",
    "RMED": "ohm.m",
    "RSHA": "ohm.m",
    "DTC": "us/ft",
    "DTS": "us/ft",
    "PEF": "b/e",
    "CALI": "in",
    "BS": "in",
    "SP": "mV",
    "DRHO": "g/cm3",
}

#: Plain-language descriptions, surfaced to the agent by ``get_well_info`` so it
#: can reason about which curve is relevant without the caller spelling it out.
CURVE_DESCRIPTIONS: dict[str, str] = {
    "GR": "Gamma ray — natural radioactivity; the primary shale indicator.",
    "RHOB": "Bulk density — the main porosity input.",
    "NPHI": "Neutron porosity — hydrogen index; reads high in shale, low in gas.",
    "RDEP": "Deep resistivity — reads the undisturbed formation; the saturation input.",
    "RMED": "Medium resistivity — reads the partly invaded zone.",
    "RSHA": "Shallow resistivity — reads the flushed zone.",
    "DTC": "Compressional slowness — sonic porosity and mechanical properties.",
    "DTS": "Shear slowness — mechanical properties.",
    "PEF": "Photoelectric factor — a lithology indicator, largely porosity-independent.",
    "CALI": "Caliper — borehole diameter; the primary hole-quality check.",
    "BS": "Bit size — nominal hole diameter, for comparison with the caliper.",
    "SP": "Spontaneous potential — permeable-bed indicator and an Rw estimator.",
    "DRHO": "Density correction — large values indicate an unreliable RHOB.",
}

#: FORCE 2020 lithofacies codes. Kept here so lithology can be reported by name.
LITHOLOGY_NAMES: dict[int, str] = {
    30000: "Sandstone",
    65030: "Sandstone/Shale",
    65000: "Shale",
    80000: "Marl",
    74600: "Dolomite",
    70000: "Limestone",
    70032: "Chalk",
    88000: "Halite",
    86000: "Anhydrite",
    99000: "Tuff",
    90000: "Coal",
    93000: "Basement",
}

#: Values that mean "no reading" in LAS-derived data. These are conventions, not
#: measurements: -999.25 is the near-universal LAS null. Loading one as a real
#: number silently poisons every statistic computed over the interval.
NULL_SENTINELS: tuple[float, ...] = (-999.25, -999.0, 999.25, -9999.0)


class WellNotFoundError(KeyError):
    """Raised when a well name does not resolve in the store."""


class CurveNotFoundError(KeyError):
    """Raised when a curve is absent for a particular well.

    Distinct from :class:`WellNotFoundError` because the agent's correct response
    differs: an unknown well means it should list the wells, whereas a missing
    curve means it should either choose a different method or say the question
    cannot be answered for this well. Phase 2 grades that second behaviour
    explicitly.
    """


def well_name_to_id(name: str) -> str:
    """Map a well name to its HDF5 group name.

    ``/`` is the HDF5 path separator, and Norwegian well names are full of it
    (``15/9-13``). Spaces are also replaced so the id is safe in a file path.
    """
    return name.replace("/", "_").replace(" ", "_")


def clean_sentinels(values: np.ndarray) -> np.ndarray:
    """Replace LAS null sentinels with ``NaN``.

    Applied at ingest, not at read time, so the store contains only real readings
    and ``NaN``. Doing it at read time would mean every consumer has to remember,
    and one that forgets produces a confidently wrong number.
    """
    out = np.asarray(values, dtype=np.float64).copy()
    for sentinel in NULL_SENTINELS:
        out[np.isclose(out, sentinel, rtol=0.0, atol=1e-6)] = np.nan
    return out


@dataclass(frozen=True)
class Zone:
    """A stratigraphic interval — a group or formation with its top and base."""

    kind: str
    name: str
    top: float
    base: float

    @property
    def thickness(self) -> float:
        return self.base - self.top

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "name": self.name,
            "top_m": round(self.top, 2),
            "base_m": round(self.base, 2),
            "thickness_m": round(self.thickness, 2),
        }


class WellStore:
    """Read-only accessor for the HDF5 well store.

    Use as a context manager::

        with WellStore.open("data/processed/wells.h5") as store:
            depth, gr = store.read_curve("15/9-13", "GR", top=2800, base=2850)
    """

    def __init__(self, handle: h5py.File) -> None:
        self._h5 = handle
        self._ids: dict[str, str] = {}
        for well_id in self._h5["wells"]:
            name = self._h5[f"wells/{well_id}"].attrs["name"]
            name = name.decode() if isinstance(name, bytes) else str(name)
            self._ids[name] = well_id
            self._ids[well_id] = well_id  # accept either spelling

    # ---------------------------------------------------------------- opening

    @classmethod
    @contextmanager
    def open(cls, path: str | Path) -> Iterator[WellStore]:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"well store not found at {path}. "
                "Run: python scripts/fetch_data.py && python scripts/build_store.py"
            )
        handle = h5py.File(path, "r")
        try:
            yield cls(handle)
        finally:
            handle.close()

    # ------------------------------------------------------------- resolution

    def _resolve(self, well: str) -> str:
        """Map a user- or model-supplied well name to a group id.

        Matching is deliberately forgiving about case and separators: a language
        model reproducing ``15/9-13`` from earlier in a conversation will
        sometimes write ``15_9-13``. Rejecting that would be a tool failure
        caused by punctuation, which teaches the agent nothing useful.
        """
        if well in self._ids:
            return self._ids[well]

        normalised = well.strip().upper().replace("/", "_").replace(" ", "_")
        for known, well_id in self._ids.items():
            if known.upper().replace("/", "_").replace(" ", "_") == normalised:
                return well_id

        raise WellNotFoundError(
            f"no well named {well!r} in the store. Known wells: {', '.join(self.well_names())}"
        )

    # ----------------------------------------------------------------- lookup

    def well_names(self) -> list[str]:
        """Original well names, sorted."""
        names = {
            self._h5[f"wells/{wid}"].attrs["name"] for wid in self._h5["wells"]
        }
        return sorted(n.decode() if isinstance(n, bytes) else str(n) for n in names)

    def has_well(self, well: str) -> bool:
        try:
            self._resolve(well)
        except WellNotFoundError:
            return False
        return True

    def canonical_name(self, well: str) -> str:
        """The store's own spelling of a well name.

        Tools call this first and then use the returned name everywhere, so that
        provenance and result ids never carry whichever variant the model
        happened to type. Raises :class:`WellNotFoundError` if unknown.
        """
        name = self._h5[f"wells/{self._resolve(well)}"].attrs["name"]
        return name.decode() if isinstance(name, bytes) else str(name)

    def list_wells(self) -> list[dict[str, Any]]:
        """Inventory of the store, for the agent's orientation."""
        out = []
        for name in self.well_names():
            group = self._h5[f"wells/{self._resolve(name)}"]
            out.append(
                {
                    "well": name,
                    "depth_min_m": round(float(group.attrs["depth_min"]), 1),
                    "depth_max_m": round(float(group.attrs["depth_max"]), 1),
                    "n_samples": int(group.attrs["n_samples"]),
                    "curves": sorted(group["curves"].keys()),
                }
            )
        return out

    def curve_names(self, well: str) -> list[str]:
        return sorted(self._h5[f"wells/{self._resolve(well)}/curves"].keys())

    def well_info(self, well: str) -> dict[str, Any]:
        """Everything the agent needs before planning work on a well."""
        well_id = self._resolve(well)
        group = self._h5[f"wells/{well_id}"]

        curves = []
        for mnemonic in sorted(group["curves"].keys()):
            data = group[f"curves/{mnemonic}"][:]
            finite = int(np.count_nonzero(np.isfinite(data)))
            curves.append(
                {
                    "mnemonic": mnemonic,
                    "units": CURVE_UNITS.get(mnemonic, "unknown"),
                    "description": CURVE_DESCRIPTIONS.get(mnemonic, ""),
                    "coverage": round(finite / max(data.size, 1), 3),
                }
            )

        name = group.attrs["name"]
        return {
            "well": name.decode() if isinstance(name, bytes) else str(name),
            "depth_min_m": round(float(group.attrs["depth_min"]), 2),
            "depth_max_m": round(float(group.attrs["depth_max"]), 2),
            "sample_interval_m": round(float(group.attrs["step"]), 4),
            "n_samples": int(group.attrs["n_samples"]),
            "curves": curves,
            "zones": [z.to_dict() for z in self.zones(well, kind="GROUP")],
        }

    # ------------------------------------------------------------------ reads

    def read_depth(self, well: str) -> np.ndarray:
        return self._h5[f"wells/{self._resolve(well)}/depth"][:].astype(np.float64)

    def read_curve(
        self,
        well: str,
        mnemonic: str,
        top: float | None = None,
        base: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(depth, values)`` for one curve, optionally depth-limited.

        Raises :class:`CurveNotFoundError` naming what *is* available, so the
        agent can pick another method rather than guessing.
        """
        well_id = self._resolve(well)
        group = self._h5[f"wells/{well_id}"]
        key = mnemonic.strip().upper()

        if key not in group["curves"]:
            available = ", ".join(sorted(group["curves"].keys()))
            name = group.attrs["name"]
            name = name.decode() if isinstance(name, bytes) else str(name)
            raise CurveNotFoundError(
                f"curve {key!r} is not available in well {name}. Available curves: {available}"
            )

        depth = group["depth"][:].astype(np.float64)
        values = group[f"curves/{key}"][:].astype(np.float64)
        mask = self._depth_mask(depth, top, base, well=well)
        return depth[mask], values[mask]

    def read_curves(
        self,
        well: str,
        mnemonics: Sequence[str],
        top: float | None = None,
        base: float | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Read several curves on one shared depth axis.

        Petrophysics is elementwise across curves — a porosity and a resistivity
        must line up sample for sample — so reading them together and returning a
        single depth vector removes an entire class of alignment bug.
        """
        depth = None
        out: dict[str, np.ndarray] = {}
        for mnemonic in mnemonics:
            depth, values = self.read_curve(well, mnemonic, top, base)
            out[mnemonic.strip().upper()] = values
        if depth is None:
            depth = np.empty(0, dtype=np.float64)
        return depth, out

    def read_lithology(
        self, well: str, top: float | None = None, base: float | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Interpreted lithofacies codes; see :data:`LITHOLOGY_NAMES`."""
        well_id = self._resolve(well)
        group = self._h5[f"wells/{well_id}"]
        if "lithology" not in group:
            raise CurveNotFoundError(f"no lithology labels stored for well {well}")
        depth = group["depth"][:].astype(np.float64)
        codes = group["lithology"][:]
        mask = self._depth_mask(depth, top, base, well=well)
        return depth[mask], codes[mask]

    def _depth_mask(
        self,
        depth: np.ndarray,
        top: float | None,
        base: float | None,
        *,
        well: str,
    ) -> np.ndarray:
        """Build the interval mask, refusing silently-empty selections.

        An interval outside the logged range returns zero samples. Returning an
        empty array would let the agent compute statistics over nothing and
        report them; raising with the actual logged range lets it correct itself.
        """
        if top is None and base is None:
            return np.ones(depth.size, dtype=bool)

        lo = -np.inf if top is None else float(top)
        hi = np.inf if base is None else float(base)
        if lo > hi:
            raise ValueError(f"top ({lo}) must be above base ({hi})")

        mask = (depth >= lo) & (depth <= hi)
        if not mask.any():
            raise ValueError(
                f"interval {lo:g}–{hi:g} m contains no samples in well {well}; "
                f"logged range is {depth.min():.1f}–{depth.max():.1f} m"
            )
        return mask

    # ------------------------------------------------------------------ zones

    def zones(self, well: str, kind: str = "GROUP") -> list[Zone]:
        """Stratigraphic intervals for a well.

        ``kind`` is ``"GROUP"`` or ``"FORMATION"``. Zones are what let a user ask
        about "the Viking Group" instead of supplying depths, which is how a
        petrophysicist actually talks.
        """
        well_id = self._resolve(well)
        group = self._h5[f"wells/{well_id}"]
        if "zones" not in group:
            return []

        wanted = kind.strip().upper()
        out = []
        for row in group["zones"][:]:
            row_kind = row["kind"].decode() if isinstance(row["kind"], bytes) else str(row["kind"])
            if row_kind.upper() != wanted:
                continue
            name = row["name"].decode() if isinstance(row["name"], bytes) else str(row["name"])
            out.append(Zone(kind=row_kind, name=name, top=float(row["top"]), base=float(row["base"])))
        return sorted(out, key=lambda z: z.top)

    def find_zone(self, well: str, zone_name: str) -> Zone | None:
        """Look a zone up by name, tolerantly.

        Accepts "Viking", "VIKING GP." and "viking gp" alike. A user who says
        "the Viking" should not have to know the store spells it "VIKING GP.".
        """
        target = zone_name.strip().upper().removesuffix(" GP.").removesuffix(" FM.").strip()
        for kind in ("GROUP", "FORMATION"):
            for zone in self.zones(well, kind=kind):
                candidate = zone.name.upper().removesuffix(" GP.").removesuffix(" FM.").strip()
                if candidate == target or target in candidate:
                    return zone
        return None

    # --------------------------------------------------------------- metadata

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            key: (value.decode() if isinstance(value, bytes) else value)
            for key, value in self._h5.attrs.items()
        }

    def __len__(self) -> int:
        return len(self._h5["wells"])

    def __repr__(self) -> str:
        return f"<WellStore {len(self)} wells>"
