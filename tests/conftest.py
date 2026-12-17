"""Shared fixtures.

The store fixtures build a small HDF5 file from scratch rather than pointing at
``data/processed/wells.h5``. Tests that depend on a 92 MB download are tests that
do not run in CI, do not run on a fresh clone, and quietly stop being run at all.
Building the fixture in-process takes milliseconds and lets each test state the
exact data it needs — including the awkward cases (a missing curve, an all-null
curve, a washout) that the real data only happens to contain.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

ZONE_DTYPE = np.dtype([("kind", "S12"), ("name", "S40"), ("top", "f8"), ("base", "f8")])

STEP = 0.152  # metres, matching the real FORCE sampling interval


def _write_well(
    root: h5py.Group,
    well_id: str,
    name: str,
    depth: np.ndarray,
    curves: dict[str, np.ndarray],
    zones: list[tuple[str, str, float, float]] | None = None,
    lithology: np.ndarray | None = None,
) -> None:
    group = root.create_group(well_id)
    group.attrs["name"] = name
    group.attrs["depth_min"] = float(depth[0])
    group.attrs["depth_max"] = float(depth[-1])
    group.attrs["n_samples"] = int(depth.size)
    group.attrs["step"] = STEP
    group.create_dataset("depth", data=depth.astype(np.float32))

    curve_group = group.create_group("curves")
    for mnemonic, values in curves.items():
        curve_group.create_dataset(mnemonic, data=np.asarray(values, dtype=np.float32))

    if lithology is not None:
        group.create_dataset("lithology", data=lithology.astype(np.int32))

    if zones:
        table = np.array(
            [(k.encode(), n.encode()[:40], t, b) for k, n, t, b in zones], dtype=ZONE_DTYPE
        )
        group.create_dataset("zones", data=table)


@pytest.fixture(scope="session")
def store_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A two-well store with deliberately awkward corners.

    ``15/9-A1`` is complete and well-behaved: a clean sand at 2500–2520 m inside
    a shale sequence, with known-by-construction values so tests can assert real
    numbers.

    ``15/9-B2`` is missing RDEP entirely — the case where the honest answer to
    "what is the water saturation" is that it cannot be computed here. That
    behaviour is graded in Phase 2, so it needs a fixture.
    """
    path = tmp_path_factory.mktemp("store") / "wells.h5"

    depth = np.arange(2400.0, 2600.0, STEP)
    n = depth.size
    sand = (depth >= 2500.0) & (depth < 2520.0)

    gr = np.where(sand, 20.0, 120.0)
    rhob = np.where(sand, 2.20, 2.55)
    nphi = np.where(sand, 0.18, 0.38)
    rdep = np.where(sand, 40.0, 2.0)
    dtc = np.where(sand, 95.0, 130.0)
    cali = np.full(n, 8.5)

    # A washout: enlarged hole and an impossibly light density reading. Real
    # data has these, and the validator must fire on them.
    washout = (depth >= 2450.0) & (depth < 2455.0)
    cali[washout] = 17.0
    rhob[washout] = 1.35

    # A gap in the sonic, so null handling is exercised on a partly-present curve.
    dtc[(depth >= 2560.0) & (depth < 2580.0)] = np.nan

    lithology = np.where(sand, 30000, 65000).astype(np.int32)

    with h5py.File(path, "w") as h5:
        h5.attrs["source"] = "synthetic test fixture"
        h5.attrs["licence_logs"] = "n/a"
        h5.attrs["created_utc"] = "2026-01-01T00:00:00+00:00"
        root = h5.create_group("wells")

        _write_well(
            root,
            "15_9-A1",
            "15/9-A1",
            depth,
            {
                "GR": gr, "RHOB": rhob, "NPHI": nphi, "RDEP": rdep,
                "DTC": dtc, "CALI": cali,
            },
            zones=[
                ("GROUP", "HORDALAND GP.", 2400.0, 2470.0),
                ("GROUP", "VIKING GP.", 2470.0, 2560.0),
                ("GROUP", "DUNLIN GP.", 2560.0, 2600.0),
                ("FORMATION", "DRAUPNE FM.", 2470.0, 2500.0),
                ("FORMATION", "SOGNEFJORD FM.", 2500.0, 2520.0),
            ],
            lithology=lithology,
        )

        short_depth = np.arange(3000.0, 3050.0, STEP)
        _write_well(
            root,
            "15_9-B2",
            "15/9-B2",
            short_depth,
            {
                "GR": np.full(short_depth.size, 75.0),
                "RHOB": np.full(short_depth.size, 2.45),
                "NPHI": np.full(short_depth.size, 0.25),
                # RDEP deliberately absent
            },
            zones=[("GROUP", "VIKING GP.", 3000.0, 3050.0)],
        )

    return path


@pytest.fixture
def store(store_path: Path):
    from petroagent.core.io import WellStore

    with WellStore.open(store_path) as opened:
        yield opened


@pytest.fixture(scope="session")
def anyio_backend() -> str:
    """Run the async MCP tests on asyncio only.

    anyio's pytest plugin would otherwise parameterise every `@pytest.mark.anyio`
    test across every installed backend. trio is not a dependency here and
    running the same protocol test twice proves nothing extra.
    """
    return "asyncio"
