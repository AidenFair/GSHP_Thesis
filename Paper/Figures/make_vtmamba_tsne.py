"""Render per-unit input/fusion t-SNE comparisons from the saved coordinates.

No retraining or embedding recomputation. Class 7 is hidden only in the plots;
all retained points and the original viewing limits remain unchanged.
"""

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
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
import numpy as np

COLORS = {0: "#4C78A8", 1: "#F28E2B", 2: "#59A14F", 3: "#E15759",
          4: "#B07AA1", 5: "#17A2A4"}
NAMES = {0: "Normal", 1: "Guide vane limit switch not closed",
         2: "Low-stage oil pump off", 3: "High-stage motor overcurrent",
         4: "High discharge pressure", 5: "High bypass differential pressure"}


def main():
    font_path = findfont(FontProperties(family="Times New Roman"), fallback_to_default=False)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11,
                         "svg.fonttype": "none", "axes.unicode_minus": False})
    summary = {"font": "Times New Roman", "font_path": font_path,
               "coordinates_recomputed": False, "excluded_from_display": [7],
               "visible_classes": list(COLORS), "original_axis_limits_preserved": True,
               "samples_include": "training and held-out test partitions",
               "input": "18 current endpoint features",
               "vtmamba": "128-dimensional fusion features from a 30-step window",
               "embedding": "independent per representation and unit; seed=42; perplexity=40; max_iter=1500",
               "units": {}}
    for unit in ("303", "304"):
        source = SOURCE / f"embedding_comparison_{unit}.csv"
        with source.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        labels = np.array([int(row["label_id_clean"]) for row in rows])
        assert set(labels) <= set(COLORS) | {7}
        order = np.random.default_rng(42).permutation(len(labels))
        order = order[labels[order] != 7]
        fig, axes = plt.subplots(1, 2, figsize=(10.2, 5.2))
        fig.subplots_adjust(left=0.045, right=0.99, top=0.985, bottom=0.20, wspace=0.10)
        # Descriptive titles belong in the manuscript caption; retain only
        # panel identifiers below the axes, with the cached data unchanged.
        for ax, kind, panel in zip(axes, ("input", "vtmamba"), ("(a)", "(b)")):
            xy = np.array([[float(row[f"{kind}_tsne_1"]), float(row[f"{kind}_tsne_2"])]
                           for row in rows])
            assert np.isfinite(xy).all()
            ax.scatter(xy[order, 0], xy[order, 1],
                       c=[COLORS[int(k)] for k in labels[order]],
                       s=6, alpha=0.72, linewidths=0)
            ax.set_xlabel("", labelpad=5)
            ax.set_ylabel("", labelpad=5)
            ax.text(0.5, -0.075, panel, transform=ax.transAxes,
                    ha="center", va="top", fontsize=12)
            ax.set_xticks([])
            ax.set_yticks([])
            center = (xy.min(axis=0) + xy.max(axis=0)) / 2
            radius = float(np.ptp(xy, axis=0).max()) * 0.54
            ax.set_xlim(center[0] - radius, center[0] + radius)
            ax.set_ylim(center[1] - radius, center[1] + radius)
            ax.set_aspect("equal", adjustable="box")
            for spine in ax.spines.values():
                spine.set_color("#CFD6DD")
                spine.set_linewidth(0.8)
        handles = [Line2D([], [], marker="o", linestyle="", markersize=6,
                          markerfacecolor=COLORS[k], markeredgewidth=0,
                          label=f"{k}  {NAMES[k]}") for k in COLORS]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.016),
                   ncol=3, frameon=False, fontsize=10.5, handletextpad=0.4,
                   columnspacing=1.5, labelspacing=0.6)
        output = OUT / f"Figure_VTMamba_tSNE_{unit}"
        description = (f"Unit {unit}: independent t-SNE projections of matched current 18-D inputs "
                       "and 128-D VTMamba fusion features from 30-step windows. "
                       "Sampled training and test partitions; classes 0-5 displayed; "
                       "class 7 hidden without recomputing coordinates. Qualitative visualization.")
        fig.savefig(output.with_suffix(".svg"), metadata={"Description": description})
        fig.savefig(output.with_suffix(".png"), dpi=300, metadata={"Description": description})
        plt.close(fig)
        summary["units"][unit] = {
            "source": str(source.relative_to(OUT)),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "embedded_samples": len(labels), "displayed_samples": len(order),
            "displayed_class_counts": {str(k): int((labels == k).sum()) for k in COLORS},
            "figure": output.name}
        print(f"Rendered {output.name}: {len(order)} displayed samples", flush=True)
    (SOURCE / "render_metadata.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
