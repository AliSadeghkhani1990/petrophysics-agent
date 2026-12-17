"""Tool 10: a composite log plot.

The plot itself is for the human. The *tool result* is for the agent and the
graders, and they cannot see an image — so the tool returns a file path plus a
textual description of what the plot shows.

That split is deliberate. Letting the agent's answer depend on reading an image
would mean the evaluation harness needs a vision model to grade it, which makes
the grader slower, more expensive and less reliable than the thing it is
grading. Everything the agent needs to reason about is in the text; the PNG is a
deliverable for the user.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display on HPC or in CI; must be set before pyplot
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from petroagent.core.io import CURVE_UNITS  # noqa: E402
from petroagent.tools._common import (  # noqa: E402
    INTERVAL_SCHEMA,
    interval_provenance,
    require_curve,
    resolve_interval,
    resolve_well,
)
from petroagent.tools.registry import ToolContext, ToolError, ToolResult, tool  # noqa: E402

#: Curves conventionally drawn on a logarithmic scale.
LOG_SCALE = {"RDEP", "RMED", "RSHA", "RMIC", "RXO"}

#: Where plots are written. Gitignored; one directory so a user can find them.
OUTPUT_DIR = Path("outputs") / "plots"


@tool(
    name="plot_log_track",
    description=(
        "Draw a composite log plot for an interval and save it as a PNG. Returns the "
        "file path and a text description of what each track shows — you cannot see the "
        "image, so base any statement about the data on the description and on numbers "
        "from other tools, never on the plot itself.\n\n"
        "Use this when the user asks to see, plot or visualise logs. It is a deliverable "
        "for the user, not a way for you to inspect data: use load_curve or "
        "summarize_zone for that."
    ),
    parameters={
        "type": "object",
        "properties": {
            "well": {"type": "string", "description": "Well name, e.g. '35/11-11'."},
            "curves": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Curve mnemonics to plot, one track each, e.g. ['GR', 'RHOB', 'RDEP']. "
                    "Defaults to GR, RHOB, NPHI and RDEP."
                ),
            },
            "result_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Optional computed curve result_ids (e.g. ['VSH_1', 'PHI_1', 'SW_1']) "
                    "to add as extra tracks alongside the raw logs."
                ),
            },
            **INTERVAL_SCHEMA,
        },
        "required": ["well"],
    },
    needs_context=True,
    category="output",
)
def plot_log_track(
    context: ToolContext,
    well: str,
    curves: list[str] | None = None,
    result_ids: list[str] | None = None,
    top: float | None = None,
    base: float | None = None,
    zone: str | None = None,
) -> ToolResult:
    name = resolve_well(context, well)
    top, base, description, warnings = resolve_interval(context, name, top, base, zone)

    requested = [c.strip().upper() for c in (curves or ["GR", "RHOB", "NPHI", "RDEP"])]
    if not requested and not result_ids:
        raise ToolError("nothing to plot", hint="give at least one curve or result_id")

    tracks: list[tuple[str, np.ndarray, np.ndarray, str]] = []
    missing: list[str] = []
    for mnemonic in requested:
        try:
            depth, values = require_curve(context, name, mnemonic, top, base)
        except ToolError:
            missing.append(mnemonic)
            continue
        tracks.append((mnemonic, depth, values, CURVE_UNITS.get(mnemonic, "")))

    for result_id in result_ids or []:
        stored = context.results.get(result_id)
        if stored.well != name:
            raise ToolError(
                f"{result_id} is from well {stored.well}, not {name}",
                hint="curves from different wells cannot share a plot",
            )
        tracks.append((f"{stored.quantity} ({result_id})", stored.depth, stored.values, stored.units))

    if not tracks:
        raise ToolError(
            f"none of the requested curves are available in well {name}",
            hint=f"missing: {', '.join(missing)}. Call get_well_info to see what is logged.",
        )
    if missing:
        warnings.append(f"not plotted because they are absent in this well: {', '.join(missing)}")

    path = _draw(name, description, tracks)

    return ToolResult(
        ok=True,
        value={
            "path": str(path),
            "n_tracks": len(tracks),
            "description": _describe(name, description, tracks),
        },
        provenance=interval_provenance(name, description, top, base, tracks[0][1].size),
        warnings=warnings,
    )


def _draw(well: str, interval: str, tracks: list[tuple[str, np.ndarray, np.ndarray, str]]) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        1, len(tracks), figsize=(2.3 * len(tracks) + 1, 9), sharey=True
    )
    if len(tracks) == 1:
        axes = [axes]

    for ax, (label, depth, values, units) in zip(axes, tracks, strict=True):
        base_mnemonic = label.split(" ")[0]
        ax.plot(values, depth, linewidth=0.6, color="#1f4e79")
        ax.set_xlabel(f"{label}\n[{units}]" if units else label, fontsize=8)
        ax.grid(alpha=0.3, linewidth=0.4)
        ax.tick_params(labelsize=7)
        if base_mnemonic in LOG_SCALE:
            positive = values[np.isfinite(values) & (values > 0)]
            if positive.size:
                ax.set_xscale("log")

    axes[0].set_ylabel("Measured depth (m)", fontsize=9)
    axes[0].invert_yaxis()  # depth increases downward
    fig.suptitle(f"{well} — {interval}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    safe_well = re.sub(r"[^A-Za-z0-9_-]", "_", well)
    safe_interval = re.sub(r"[^A-Za-z0-9_-]", "_", interval)[:40]
    path = OUTPUT_DIR / f"{safe_well}_{safe_interval}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def _describe(
    well: str, interval: str, tracks: list[tuple[str, np.ndarray, np.ndarray, str]]
) -> str:
    """What the plot shows, in words, because the agent cannot see the image."""
    depth = tracks[0][1]
    lines = [
        f"Composite log plot for well {well} over {interval}, "
        f"{len(tracks)} track(s), depth increasing downward from "
        f"{depth.min():.1f} to {depth.max():.1f} m."
    ]
    for label, _, values, units in tracks:
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            lines.append(f"  {label}: no data over this interval.")
            continue
        unit_text = f" {units}" if units else ""
        lines.append(
            f"  {label}: ranges {finite.min():.3g} to {finite.max():.3g}{unit_text}, "
            f"median {np.median(finite):.3g}"
            + (", plotted on a logarithmic scale" if label.split(" ")[0] in LOG_SCALE else "")
            + "."
        )
    return "\n".join(lines)
