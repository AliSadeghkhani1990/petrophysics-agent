"""Download the open well-log data this project runs on.

    python scripts/fetch_data.py            # download and verify
    python scripts/fetch_data.py --force    # re-download even if present

Nothing here is committed to the repository. The data carries its own licence
(see data/README.md) and is far too large to vendor, so it is fetched at build
time and checksummed so that a corrupted or silently-changed download is caught
rather than quietly producing different results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
CHECKSUM_FILE = Path(__file__).resolve().parent / "checksums.json"

FORCE_BASE = (
    "https://raw.githubusercontent.com/bolgebrygg/"
    "Force-2020-Machine-Learning-competition/master/lithology_competition/data"
)


@dataclass(frozen=True)
class Asset:
    name: str
    url: str
    description: str
    unzip_to: str | None = None


ASSETS: list[Asset] = [
    Asset(
        name="train.zip",
        url=f"{FORCE_BASE}/train.zip",
        description=(
            "FORCE 2020 training set: 98 wells from the Norwegian Continental Shelf "
            "with wireline logs and interpreted lithofacies labels."
        ),
        unzip_to="force2020",
    ),
]


def sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checksums() -> dict[str, str]:
    if CHECKSUM_FILE.exists():
        return json.loads(CHECKSUM_FILE.read_text())
    return {}


def save_checksums(checksums: dict[str, str]) -> None:
    CHECKSUM_FILE.write_text(json.dumps(checksums, indent=2, sort_keys=True) + "\n")


def download(url: str, destination: Path) -> None:
    """Stream to a temporary file, then rename.

    Downloading straight to the final path means an interrupted transfer leaves a
    truncated file that looks complete to the next run. Writing to `.part` and
    renaming only on success makes the operation atomic.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")

    request = urllib.request.Request(url, headers={"User-Agent": "petroagent/0.1"})
    started = time.monotonic()

    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
        total = int(response.headers.get("Content-Length", 0))
        downloaded = 0
        with partial.open("wb") as handle:
            while chunk := response.read(1 << 20):
                handle.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = 100 * downloaded / total
                    mb = downloaded / 1e6
                    print(
                        f"\r  {pct:5.1f}%  {mb:7.1f} / {total / 1e6:.1f} MB",
                        end="",
                        flush=True,
                    )

    elapsed = time.monotonic() - started
    print(f"\r  done: {downloaded / 1e6:.1f} MB in {elapsed:.0f}s" + " " * 20)
    partial.replace(destination)


def extract(archive: Path, target_dir: Path) -> list[Path]:
    """Unzip, refusing entries that would escape the target directory.

    A zip entry named `../../etc/passwd` is a real attack against naive
    extraction code. This data source is trusted, but the check costs two lines
    and the habit is worth more than the two lines.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    with zipfile.ZipFile(archive) as zf:
        for member in zf.namelist():
            resolved = (target_dir / member).resolve()
            if not resolved.is_relative_to(target_dir.resolve()):
                raise RuntimeError(f"refusing unsafe zip entry: {member!r}")
        zf.extractall(target_dir)
        written = [target_dir / m for m in zf.namelist() if not m.endswith("/")]

    return written


def fetch(asset: Asset, checksums: dict[str, str], force: bool) -> bool:
    destination = RAW_DIR / asset.name
    print(f"\n{asset.name}")
    print(f"  {asset.description}")

    if destination.exists() and not force:
        print(f"  already present ({destination.stat().st_size / 1e6:.1f} MB)")
    else:
        print(f"  downloading from {asset.url}")
        try:
            download(asset.url, destination)
        except urllib.error.HTTPError as exc:
            print(f"  FAILED: HTTP {exc.code} — the file may have moved upstream")
            return False
        except urllib.error.URLError as exc:
            print(f"  FAILED: could not reach the server ({exc.reason})")
            return False

    digest = sha256(destination)
    expected = checksums.get(asset.name)

    if expected is None:
        # First run on a machine, or a newly added asset: record the hash so
        # every later run is verified against it.
        checksums[asset.name] = digest
        save_checksums(checksums)
        print(f"  sha256 recorded: {digest[:16]}…")
    elif digest != expected:
        print("  FAILED: checksum mismatch — the file is corrupted or has changed upstream")
        print(f"    expected {expected}")
        print(f"    got      {digest}")
        return False
    else:
        print(f"  checksum verified: {digest[:16]}…")

    if asset.unzip_to:
        target = RAW_DIR / asset.unzip_to
        if target.exists() and any(target.iterdir()) and not force:
            print(f"  already extracted to data/raw/{asset.unzip_to}/")
        else:
            print("  extracting…")
            written = extract(destination, target)
            for path in written:
                print(f"    {path.relative_to(RAW_DIR)}  ({path.stat().st_size / 1e6:.1f} MB)")

    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    args = parser.parse_args()

    print("Fetching open well-log data")
    print("Licences: logs NLOD 2.0, labels CC-BY-4.0 — see data/README.md")
    print("-" * 66)

    checksums = load_checksums()
    results = [fetch(asset, checksums, args.force) for asset in ASSETS]

    print("-" * 66)
    if all(results):
        print("All assets present and verified.")
        print("Next: python scripts/build_store.py")
        return 0
    print("Some assets failed. See the messages above.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
