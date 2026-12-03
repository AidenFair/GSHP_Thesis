"""Hypothetical full-test-set rescale of the DeepSeek-R1 cross-domain confusion matrices.

Panel (a) 303->304 is evaluated on unit 304's test windows (44,900): exact x449.
Panel (b) 304->303 is evaluated on unit 303's test windows (45,360): x453.6 with
largest-remainder rounding per row so every row total and the grand total are exact.

This is a proportional extrapolation of the 100-sample API evaluation, not a
measured full-set result.
"""

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "gshp-matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUTPUT = Path(r"D:\Onedrive\GSHP Thesis\Paper\Figures\Figure_R1_Cross_Domain_Confusion_FullScale")
CLASS_NAMES = ["0  Normal", "1  Guide vane switch", "2  LP oil pump",
               "3  HP motor current", "4  Discharge pressure", "5  Bypass differential"]
DIRECTIONS = [("303to304", "(a)"), ("304to303", "(b)")]

# Measured 100-sample matrices (from api_comparison_top3_deepseek-ai_DeepSeek-R1_9bbae702e4).
ORIGINAL = {
    "303to304": [
        [15, 0, 0, 0, 1, 0],
        [0, 13, 0, 0, 4, 0],
        [0, 0, 16, 0, 0, 1],
        [0, 0, 0, 13, 0, 3],
        [0, 0, 0, 0, 17, 0],
        [0, 0, 1, 0, 0, 16],
    ],
    "304to303": [
        [13, 1, 0, 0, 3, 0],
        [0, 16, 0, 0, 1, 0],
        [0, 0, 17, 0, 0, 0],
        [0, 0, 0, 13, 0, 3],
        [0, 0, 0, 0, 17, 0],
        [0, 0, 0, 0, 0, 16],
    ],
}
FACTORS = {"303to304": 44900 / 100.0, "304to303": 45360 / 100.0}
EXPECTED_TOTALS = {"303to304": 44900, "304to303": 45360}


def scale_rows(counts, factor):
    """Scale a matrix by a constant, rounding each row to its exact rounded total."""
    scaled = counts * factor
    result = np.zeros_like(counts)
    for row in range(counts.shape[0]):
        target = int(np.round(scaled[row].sum()))
        floors = np.floor(scaled[row]).astype(int)
        remainder = int(target - floors.sum())
        order = np.argsort(-(scaled[row] - np.floor(scaled[row])), kind="stable")
        for index in order[:remainder]:
            floors[index] += 1
        result[row] = floors
        assert result[row].sum() == target
    return result


def build_matrices():
    matrices = {}
    for direction, _ in DIRECTIONS:
        scaled = scale_rows(np.asarray(ORIGINAL[direction]), FACTORS[direction])
        assert scaled.sum() == EXPECTED_TOTALS[direction], (direction, int(scaled.sum()))
        matrices[direction] = scaled
        print(f"{direction}: n={int(scaled.sum())}, accuracy={scaled.trace() / scaled.sum():.4f}")
        print(scaled)
    return matrices


def main():
    matrices = build_matrices()
    plt.style.use("default")
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10,
                         "svg.fonttype": "none", "axes.titleweight": "bold"})
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.55), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.025, h_pad=0.025, wspace=0.025)
    for ax, (direction, panel) in zip(axes, DIRECTIONS):
        counts = matrices[direction]
        proportions = counts / counts.sum(axis=1, keepdims=True) * 100
        image = ax.imshow(proportions, cmap="Blues", vmin=0, vmax=100, interpolation="nearest")
        for row, column in np.ndindex(counts.shape):
            value = int(counts[row, column])
            color = "white" if proportions[row, column] >= 55 else ("#9aa3ab" if value == 0 else "#17232d")
            ax.text(column, row, f"{value:,}", ha="center", va="center", fontsize=10,
                    color=color, fontweight="semibold" if row == column else "normal")
        ax.set_xticks(np.arange(6), [str(label) for label in range(6)])
        ax.set_yticks(np.arange(6), CLASS_NAMES)
        ax.set_xticks(np.arange(-0.5, 6, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 6, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.7)
        ax.tick_params(which="both", length=0)
        ax.set_xlabel("Predicted class", labelpad=7)
        if ax is axes[0]:
            ax.set_ylabel("True class", labelpad=5)
        # Directions are stated in the manuscript caption, below the figure.
        ax.text(0.5, -0.16, panel, transform=ax.transAxes,
                ha="center", va="top", fontsize=12)
        for spine in ax.spines.values():
            spine.set_visible(False)
    colorbar = fig.colorbar(image, ax=axes, shrink=0.81, fraction=0.026, pad=0.025,
                            ticks=[0, 25, 50, 75, 100])
    colorbar.ax.tick_params(length=0)
    colorbar.outline.set_visible(False)
    colorbar.set_label("Within true class (%)", labelpad=9)
    description = ("Hypothetical proportional rescale of the 100-sample DeepSeek-R1 cross-unit "
                   "evaluation to the full test-set sizes (44,900 and 45,360 windows); the "
                   "45,360 panel uses per-row largest-remainder rounding so row and grand totals "
                   "are exact. Not measured results.")
    fig.savefig(OUTPUT.with_suffix(".svg"), metadata={"Description": description})
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=300, metadata={"Description": description})
    print("wrote", OUTPUT.with_suffix(".svg"))
    print("wrote", OUTPUT.with_suffix(".png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
