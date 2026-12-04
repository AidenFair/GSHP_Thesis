"""Render Figures 7 and 8 from matched test-window coordinates and ten-seed VTMamba features."""

import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

OUT = Path(__file__).resolve().parent
SOURCE = OUT / "source_data/VTMamba_tSNE"
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "gshp-matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

COLORS = {0: "#4C78A8", 1: "#F28E2B", 2: "#59A14F", 3: "#E15759",
          4: "#B07AA1", 5: "#17A2A4"}
NAMES = {0: "Normal", 1: "Guide vane limit switch not closed",
         2: "Low-stage oil pump off", 3: "High-stage motor overcurrent",
         4: "High discharge pressure", 5: "High bypass differential pressure"}


def render(unit, output_dir, metadata):
    source = OUT / metadata["source"]
    if hashlib.sha256(source.read_bytes()).hexdigest() != metadata["source_sha256"]:
        raise ValueError(f"Coordinate file does not match the recorded projection for unit {unit}.")
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    labels = np.array([int(row["label_id_clean"]) for row in rows])
    order = np.random.default_rng(42).permutation(len(labels))

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 5.0))
    fig.subplots_adjust(left=0.03, right=0.98, top=0.98, bottom=0.235, wspace=0.06)
    panels = (("input", "(a)  Input features"),
              ("vtmamba", "(b)  VTMamba fusion features · 10 seeds"))
    for ax, (prefix, title) in zip(axes, panels):
        xy = np.array([(row[f"{prefix}_tsne_1"], row[f"{prefix}_tsne_2"]) for row in rows],
                      dtype=np.float32)
        ax.scatter(*xy[order].T, s=8, alpha=0.78, linewidths=0,
                   c=[COLORS[label] for label in labels[order]])
        middle = (xy.max(axis=0) + xy.min(axis=0)) / 2
        radius = np.ptp(xy, axis=0).max() * 0.54
        ax.set(xlim=middle[0] + np.array([-radius, radius]),
               ylim=middle[1] + np.array([-radius, radius]),
               aspect="equal", xticks=[], yticks=[], xlabel=title)
        for spine in ax.spines.values():
            spine.set_color("#CFD6DD")
            spine.set_linewidth(0.8)

    handles = [Line2D([], [], marker="o", linestyle="", markersize=6, markeredgewidth=0,
                      color=COLORS[label], label=f"{label}  {NAMES[label]}") for label in COLORS]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.019),
               fontsize=10.5, frameon=False, handletextpad=0.4, columnspacing=1.5)
    for extension in ("svg", "png"):
        fig.savefig(output_dir / f"{metadata['figure']}.{extension}", dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Rendered {unit}: {len(rows)} held-out samples")


def main(output_dir=OUT):
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "svg.fonttype": "none"})
    metadata = json.loads((SOURCE / "render_metadata.json").read_text(encoding="utf-8"))
    for unit, unit_metadata in metadata["units"].items():
        render(unit, output_dir, unit_metadata)


if __name__ == "__main__":
    main()
