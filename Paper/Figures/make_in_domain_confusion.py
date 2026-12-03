"""Draw in-domain LLM confusion matrices from saved wake-region samples.

The figure uses the 150 saved 32B predictions per direction, not inferred
predictions for the full test set.  Cell values are counts; colours are
normalized within each corrected reference class.
"""

import csv
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "gshp-matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent / "Figure_In_Domain_Confusion"
MODEL = "DeepSeek-R1-Distill-Qwen-32B"
LABELS = {
    0: "0  Normal",
    1: "1  Guide vane",
    2: "2  LP oil pump",
    3: "3  HP current",
    4: "4  Discharge",
    5: "5  Bypass",
    7: "7  Mid-cond.",
}
DIRECTIONS = (("303to303", "(a) 303 → 303"), ("304to304", "(b) 304 → 304"))


def read_matrix(direction):
    folder = ROOT / "Output" / MODEL / direction
    with (folder / "test_agent_results.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    summary = json.loads((folder / "test_agent_summary.json").read_text(encoding="utf-8"))
    if not rows or len({row["row"] for row in rows}) != len(rows):
        raise ValueError(f"{direction}: empty data or duplicate sample rows")
    if len(rows) != summary["抽样条数"]:
        raise ValueError(f"{direction}: sample size differs from the saved summary")
    reference = np.array([int(row["true_clean"]) for row in rows])
    prediction = np.array([int(row["llm"]) for row in rows])
    classes = sorted(set(reference) | set(prediction))
    matrix = np.array([
        [np.sum((reference == true) & (prediction == predicted)) for predicted in classes]
        for true in classes
    ])
    support = matrix.sum(axis=1, keepdims=True)
    proportions = np.divide(matrix, support, out=np.zeros_like(matrix, dtype=float), where=support != 0)
    accuracy = float(np.trace(matrix) / matrix.sum())
    if abs(accuracy - summary["唤醒区"]["干净口径"]["llm_acc"]) > 0.000051:
        raise ValueError(f"{direction}: accuracy differs from the saved summary")
    print(f"{direction}: n={len(rows)}, correct={np.trace(matrix)}, accuracy={accuracy:.4f}")
    print(f"classes={classes}; counts={matrix.tolist()}")
    return classes, matrix, proportions


def main():
    # Match the manuscript's cross-unit confusion matrices.
    plt.style.use("default")
    plt.rcParams["svg.fonttype"] = "none"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.95), layout="constrained")
    for ax, (direction, title) in zip(axes, DIRECTIONS):
        classes, matrix, proportions = read_matrix(direction)
        image = ax.imshow(proportions, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        for row in range(len(classes)):
            for column in range(len(classes)):
                ax.text(
                    column, row, str(matrix[row, column]), ha="center", va="center",
                    color="white" if proportions[row, column] > 0.5 else "black",
                )
        ax.set_xticks(range(len(classes)), [str(value) for value in classes])
        ax.set_yticks(range(len(classes)), [LABELS[value] for value in classes])
        ax.set_xlabel("Predicted class (LLM)")
        ax.set_ylabel("True class (corrected labels)")
        ax.set_title(f"{title}\nWake-region sample, n = {matrix.sum()}", linespacing=1.4)

    colorbar = fig.colorbar(image, ax=axes, shrink=0.85, pad=0.02, ticks=[0, 0.25, 0.5, 0.75, 1])
    colorbar.ax.set_yticklabels(["0", "25", "50", "75", "100"])
    colorbar.set_label("Within true class (%)")
    for suffix in (".svg", ".png"):
        fig.savefig(OUTPUT.with_suffix(suffix), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
