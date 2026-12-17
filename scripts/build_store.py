"""Convert the FORCE 2020 CSV into the HDF5 well store the agent reads.

    python scripts/build_store.py                 # default 12-well subset
    python scripts/build_store.py --n-wells 20
    python scripts/build_store.py --wells 25/4-5 31/2-8

Why a subset rather than all 98 wells
-------------------------------------
Half the wells in the training file are missing at least one of the four curves
every calculation in this project needs. Carrying them would mean the agent's
first useful action in most conversations is discovering the data is not there.
A curated subset makes the *interesting* failure — a genuinely missing DTS, say —
deliberate and testable rather than ambient noise.

The selection is computed from explicit, recorded criteria and written to
``scripts/well_subset.json`` alongside the reason each well was chosen, so the
choice is reproducible and auditable rather than a hand-picked list nobody can
justify later.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from petroagent.core.io import (  # noqa: E402
    CURVE_UNITS,
    clean_sentinels,
    well_name_to_id,
)

CSV_PATH = REPO_ROOT / "data" / "raw" / "force2020" / "train.csv"
STORE_PATH = REPO_ROOT / "data" / "processed" / "wells.h5"
SUBSET_PATH = Path(__file__).resolve().parent / "well_subset.json"

#: Curves carried into the store. Everything else in the CSV is either almost
#: always absent (RXO, ROPA) or not used by any tool (MUDWEIGHT, ROP).
CURVES = ["GR", "RHOB", "NPHI", "RDEP", "RMED", "DTC", "DTS", "PEF", "CALI", "SP", "DRHO"]

#: A well must have these four to support the full Vsh -> porosity -> Archie
#: chain. Without any one of them the well cannot answer the questions the
#: evaluation harness asks.
ESSENTIAL = ["GR", "RHOB", "NPHI", "RDEP"]

#: Groups that carry reservoir sections on the Norwegian shelf. A well that never
#: enters one of these has nothing interesting to interpret.
RESERVOIR_GROUPS = {"VIKING GP.", "VESTLAND GP.", "DUNLIN GP.", "BAAT GP.", "HEGRE GP."}

MIN_COVERAGE = 0.90
MIN_SAMPLES = 3000


def load_csv() -> pd.DataFrame:
    if not CSV_PATH.exists():
        raise SystemExit(
            f"{CSV_PATH} not found. Run: python scripts/fetch_data.py"
        )
    print(f"Reading {CSV_PATH.name} ({CSV_PATH.stat().st_size / 1e6:.0f} MB)…")
    wanted = ["WELL", "DEPTH_MD", "X_LOC", "Y_LOC", "GROUP", "FORMATION",
              "FORCE_2020_LITHOFACIES_LITHOLOGY", *CURVES]
    df = pd.read_csv(CSV_PATH, sep=";", usecols=lambda c: c in wanted)
    print(f"  {len(df):,} rows, {df['WELL'].nunique()} wells")
    return df


def score_wells(df: pd.DataFrame) -> pd.DataFrame:
    """Rank wells against the selection criteria."""
    grouped = df.groupby("WELL")
    stats = pd.DataFrame({"n_samples": grouped.size()})
    stats["depth_min"] = grouped["DEPTH_MD"].min()
    stats["depth_max"] = grouped["DEPTH_MD"].max()

    for curve in CURVES:
        if curve in df.columns:
            stats[f"cov_{curve}"] = grouped[curve].count() / grouped.size()
        else:
            stats[f"cov_{curve}"] = 0.0

    stats["essential_coverage"] = stats[[f"cov_{c}" for c in ESSENTIAL]].min(axis=1)
    stats["n_curves"] = sum(stats[f"cov_{c}"] > MIN_COVERAGE for c in CURVES)

    reservoir = df[df["GROUP"].isin(RESERVOIR_GROUPS)].groupby("WELL").size()
    stats["reservoir_samples"] = reservoir.reindex(stats.index).fillna(0).astype(int)
    stats["quadrant"] = [str(w).split("/")[0] for w in stats.index]

    return stats


def select_wells(stats: pd.DataFrame, n_wells: int) -> list[str]:
    """Pick a diverse, well-logged subset.

    Two-pass: take the strongest well from each quadrant first so the subset is
    not twelve wells from one field, then fill the remaining slots by overall
    quality. Geographic spread matters because it gives the evaluation harness
    genuinely different rock rather than the same reservoir twelve times.
    """
    eligible = stats[
        (stats["essential_coverage"] >= MIN_COVERAGE)
        & (stats["n_samples"] >= MIN_SAMPLES)
        & (stats["reservoir_samples"] > 0)
    ].copy()

    print(f"  {len(eligible)} of {len(stats)} wells meet the criteria")
    if len(eligible) < n_wells:
        print(f"  WARNING: only {len(eligible)} eligible, requested {n_wells}")

    eligible["rank"] = (
        eligible["essential_coverage"] * 100
        + eligible["n_curves"] * 5
        + np.log10(eligible["reservoir_samples"].clip(lower=1)) * 3
    )
    eligible = eligible.sort_values("rank", ascending=False)

    chosen: list[str] = []
    for _, block in eligible.groupby("quadrant", sort=False):
        chosen.append(str(block.index[0]))
    chosen = sorted(chosen, key=lambda w: -eligible.loc[w, "rank"])[:n_wells]

    for well in eligible.index:
        if len(chosen) >= n_wells:
            break
        if str(well) not in chosen:
            chosen.append(str(well))

    return chosen[:n_wells]


def zones_from_labels(depth: np.ndarray, labels: pd.Series, kind: str) -> list[tuple]:
    """Convert a per-sample label column into (kind, name, top, base) tops.

    Formation tops are how petrophysicists actually address depth. Storing 8,000
    repetitions of "VIKING GP." wastes space and, more importantly, does not let
    anyone ask "where does the Viking start". Run-length encoding turns the
    column into the tops table that makes zone-based questions answerable.
    """
    values = labels.to_numpy()
    known = pd.notna(values)
    if not known.any():
        return []

    rows: list[tuple] = []
    start = None
    current = None
    step = float(np.median(np.diff(depth))) if depth.size > 1 else 0.0

    for i in range(len(values)):
        label = values[i] if known[i] else None
        if label != current:
            if current is not None and start is not None:
                rows.append((kind, str(current), float(depth[start]), float(depth[i - 1]) + step))
            current = label
            start = i if label is not None else None
    if current is not None and start is not None:
        rows.append((kind, str(current), float(depth[start]), float(depth[-1]) + step))

    # Drop slivers below log resolution — they are label noise, not geology.
    return [r for r in rows if r[3] - r[2] >= 1.0]


def build(df: pd.DataFrame, wells: list[str], stats: pd.DataFrame) -> None:
    STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if STORE_PATH.exists():
        try:
            STORE_PATH.unlink()
        except PermissionError:
            # Windows will not delete an open file. An interactive `petroagent
            # chat` holds the store for the life of the session, so rebuilding
            # while one is running fails here with an error that says nothing
            # about chat.
            raise SystemExit(
                f"Cannot rewrite {STORE_PATH.name}: another process has it open.\n"
                "A running `petroagent chat` or `run` session holds the well store "
                "until it exits.\n"
                "Close it with /quit, then run this script again."
            ) from None

    zone_dtype = np.dtype([("kind", "S12"), ("name", "S40"), ("top", "f8"), ("base", "f8")])

    with h5py.File(STORE_PATH, "w") as h5:
        h5.attrs["source"] = "FORCE 2020 / Xeek Machine Predicted Lithology competition"
        h5.attrs["source_url"] = (
            "https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition"
        )
        h5.attrs["licence_logs"] = "NLOD 2.0 (Norwegian Licence for Open Government Data)"
        h5.attrs["licence_labels"] = "CC-BY-4.0"
        h5.attrs["attribution"] = (
            "Well log data released by the Norwegian Offshore Directorate under NLOD 2.0; "
            "lithofacies interpretations CC-BY-4.0 via the FORCE 2020 competition."
        )
        h5.attrs["created_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
        h5.attrs["builder"] = "scripts/build_store.py"
        h5.attrs["n_wells"] = len(wells)

        root = h5.create_group("wells")

        for well in wells:
            block = df[df["WELL"] == well].sort_values("DEPTH_MD")
            depth = block["DEPTH_MD"].to_numpy(dtype=np.float64)

            well_id = well_name_to_id(well)
            group = root.create_group(well_id)
            group.attrs["name"] = well
            group.attrs["depth_min"] = float(depth[0])
            group.attrs["depth_max"] = float(depth[-1])
            group.attrs["n_samples"] = int(depth.size)
            group.attrs["step"] = float(np.median(np.diff(depth))) if depth.size > 1 else 0.0
            for loc in ("X_LOC", "Y_LOC"):
                if loc in block.columns and block[loc].notna().any():
                    group.attrs[loc.lower()] = float(block[loc].dropna().iloc[0])

            group.create_dataset("depth", data=depth.astype(np.float32), compression="gzip")

            curves = group.create_group("curves")
            kept = []
            for curve in CURVES:
                if curve not in block.columns:
                    continue
                values = clean_sentinels(block[curve].to_numpy(dtype=np.float64))
                if not np.isfinite(values).any():
                    continue  # absent in this well: omit rather than store all-NaN
                dataset = curves.create_dataset(
                    curve, data=values.astype(np.float32), compression="gzip"
                )
                dataset.attrs["units"] = CURVE_UNITS.get(curve, "unknown")
                kept.append(curve)

            if "FORCE_2020_LITHOFACIES_LITHOLOGY" in block.columns:
                codes = block["FORCE_2020_LITHOFACIES_LITHOLOGY"].fillna(-1).to_numpy()
                group.create_dataset(
                    "lithology", data=codes.astype(np.int32), compression="gzip"
                )

            rows: list[tuple] = []
            for column, kind in (("GROUP", "GROUP"), ("FORMATION", "FORMATION")):
                if column in block.columns:
                    rows.extend(zones_from_labels(depth, block[column], kind))
            if rows:
                table = np.array(
                    [(k.encode(), n.encode()[:40], t, b) for k, n, t, b in rows],
                    dtype=zone_dtype,
                )
                group.create_dataset("zones", data=table, compression="gzip")

            n_groups = sum(1 for r in rows if r[0] == "GROUP")
            print(
                f"  {well:<12s} {depth.size:>6,d} samples  "
                f"{depth[0]:>6.0f}-{depth[-1]:<6.0f} m  "
                f"{len(kept):>2d} curves  {n_groups:>2d} groups"
            )

    size_mb = STORE_PATH.stat().st_size / 1e6
    print(f"\nWrote {STORE_PATH.relative_to(REPO_ROOT)} ({size_mb:.1f} MB)")

    record = {
        "criteria": {
            "essential_curves": ESSENTIAL,
            "min_coverage": MIN_COVERAGE,
            "min_samples": MIN_SAMPLES,
            "must_penetrate_group": sorted(RESERVOIR_GROUPS),
            "selection": "best-ranked well per quadrant first, then by rank",
        },
        "wells": [
            {
                "well": well,
                "n_samples": int(stats.loc[well, "n_samples"]),
                "depth_m": [
                    round(float(stats.loc[well, "depth_min"]), 1),
                    round(float(stats.loc[well, "depth_max"]), 1),
                ],
                "essential_coverage": round(float(stats.loc[well, "essential_coverage"]), 3),
                "reservoir_samples": int(stats.loc[well, "reservoir_samples"]),
                "quadrant": str(stats.loc[well, "quadrant"]),
            }
            for well in wells
        ],
    }
    SUBSET_PATH.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Recorded selection in {SUBSET_PATH.relative_to(REPO_ROOT)}")


def add_synthetic_wells(store_path: Path) -> list[str]:
    """Append the forward-modelled wells to an existing store.

    These sit alongside the real wells and are read by exactly the same tools, so
    the agent cannot tell them apart and cannot behave differently on them. That
    matters: an evaluation run on data the agent treats specially measures
    nothing.

    Their logs go into the store; their *truth* does not. The wells are
    deterministic from a fixed seed, so the evaluation harness rebuilds them
    in-process and reads the truth from the generator directly. Persisting a
    ground-truth file would create a second copy to drift out of date.
    """
    from petroagent.core import synth

    zone_dtype = np.dtype([("kind", "S12"), ("name", "S40"), ("top", "f8"), ("base", "f8")])
    written: list[str] = []

    with h5py.File(store_path, "a") as h5:
        root = h5["wells"]
        for well in synth.build_all():
            check = synth.verify_recoverability(well)
            if check.get("ok") is False:
                raise SystemExit(
                    f"{well.name} does not recover its own truth ({check}). "
                    "The forward model and the interpretation code disagree; every "
                    "numerical grader built on this well would measure that instead "
                    "of the agent."
                )

            well_id = well_name_to_id(well.name)
            if well_id in root:
                del root[well_id]
            group = root.create_group(well_id)
            group.attrs["name"] = well.name
            group.attrs["depth_min"] = float(well.depth[0])
            group.attrs["depth_max"] = float(well.depth[-1])
            group.attrs["n_samples"] = int(well.depth.size)
            group.attrs["step"] = float(well.step)
            group.attrs["synthetic"] = True

            group.create_dataset(
                "depth", data=well.depth.astype(np.float32), compression="gzip"
            )
            curves = group.create_group("curves")
            for mnemonic, values in well.logs.items():
                dataset = curves.create_dataset(
                    mnemonic, data=values.astype(np.float32), compression="gzip"
                )
                dataset.attrs["units"] = CURVE_UNITS.get(mnemonic, "unknown")

            table = np.array(
                [(k.encode(), n.encode()[:40], t, b) for k, n, t, b in well.zones],
                dtype=zone_dtype,
            )
            group.create_dataset("zones", data=table, compression="gzip")

            written.append(well.name)
            # Report "skipped" rather than a defaulted 0.00000, which reads as a
            # perfect recovery when it actually means nothing was checked.
            if "skipped" in check:
                verdict = f"recovery not checked ({check['skipped']})"
            else:
                verdict = f"mean phi error {check['mean_phi_error']:.5f}"
            print(
                f"  {well.name:<12s} {well.depth.size:>6,d} samples  "
                f"{well.depth[0]:>6.0f}-{well.depth[-1]:<6.0f} m  "
                f"{len(well.logs):>2d} curves  {verdict}"
            )

    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-wells", type=int, default=12, help="how many wells to include")
    parser.add_argument("--wells", nargs="*", help="explicit well names, overriding selection")
    parser.add_argument(
        "--no-synthetic", action="store_true", help="skip the forward-modelled wells"
    )
    args = parser.parse_args()

    df = load_csv()
    stats = score_wells(df)

    if args.wells:
        missing = [w for w in args.wells if w not in stats.index]
        if missing:
            raise SystemExit(f"unknown well(s): {', '.join(missing)}")
        wells = list(args.wells)
    else:
        wells = select_wells(stats, args.n_wells)

    print(f"\nBuilding store with {len(wells)} wells:")
    build(df, wells, stats)

    if not args.no_synthetic:
        print("\nAdding forward-modelled wells (exact ground truth for evaluation):")
        synthetic = add_synthetic_wells(STORE_PATH)
        print(f"  {len(synthetic)} synthetic wells added, store now "
              f"{STORE_PATH.stat().st_size / 1e6:.1f} MB")

    print("\nNext: the tool layer reads this via petroagent.core.io.WellStore")
    return 0


if __name__ == "__main__":
    sys.exit(main())
