"""Plot VTMamba's complete in-domain test sets, verified against saved predictions."""

import csv
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "gshp-matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SOURCE = ROOT / "Experiment 2.0/Code/Output/local_llm_vtmamba_20261012"
OUTPUT = Path(__file__).with_name("Figure_VTMamba_In_Domain_Confusion")
CLASS_NAMES = {
    0: "0  Normal",
    1: "1  Guide vane switch",
    2: "2  LP oil pump",
    3: "3  HP motor current",
    4: "4  Discharge pressure",
    5: "5  Bypass differential",
    7: "7  Mid-condensing",
}


def load_matrix(unit):
    folder = SOURCE / f"VTMamba_{unit}"
    metrics = json.loads((folder / "test_metrics.json").read_text(encoding="utf-8"))
    labels = metrics["labels"]
    indices = {label: index for index, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    seen = set()
    with (folder / "test_predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            endpoint = int(row["original_row_id"])
            if endpoint in seen:
                raise ValueError(f"Unit {unit}: duplicate test endpoint {endpoint}")
            seen.add(endpoint)
            matrix[indices[int(row["label_id_clean"])]][indices[int(row["prediction"])]] += 1
    assert np.array_equal(matrix, metrics["confusion_matrix"])
    assert matrix.sum() == metrics["test_windows"]
    assert np.array_equal(matrix.sum(axis=1), [metrics["class_counts"][str(k)] for k in labels])
    accuracy = float(matrix.trace() / matrix.sum())
    macro_f1 = float((2 * matrix.diagonal() / (matrix.sum(axis=0) + matrix.sum(axis=1))).mean())
    assert abs(accuracy - metrics["accuracy"]) < 1e-12
    assert abs(macro_f1 - metrics["macro_f1"]) < 1e-12
    print(json.dumps({"unit": unit, "samples": int(matrix.sum()),
                      "correct": int(matrix.trace()), "accuracy": accuracy,
                      "macro_f1": macro_f1, "labels": labels}))
    return labels, matrix


def main(units=("303", "304")):
    plt.style.use("default")
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10,
                         "svg.fonttype": "none", "axes.titleweight": "bold"})
    for unit in units:
        fig, ax = plt.subplots(figsize=(6.8, 4.8), layout="constrained")
        fig.set_constrained_layout_pads(w_pad=0.025, h_pad=0.025)
        labels, counts = load_matrix(unit)
        proportions = counts / counts.sum(axis=1, keepdims=True) * 100
        if unit == "303":
            # Figure 6 displays classes 0-5; retain the full-row denominator
            # so hiding class 7 does not redistribute errors or change colours.
            keep = [index for index, label in enumerate(labels) if label != 7]
            labels = [labels[index] for index in keep]
            counts = counts[np.ix_(keep, keep)]
            proportions = proportions[np.ix_(keep, keep)]
        image = ax.imshow(proportions, cmap="Blues", vmin=0, vmax=100, interpolation="nearest")
        for row, column in np.ndindex(counts.shape):
            value = int(counts[row, column])
            color = "white" if proportions[row, column] >= 55 else ("#9aa3ab" if value == 0 else "#17232d")
            ax.text(column, row, str(value), ha="center", va="center", fontsize=10,
                    color=color, fontweight="semibold" if row == column else "normal")
        ax.set_xticks(np.arange(len(labels)), [str(label) for label in labels])
        ax.set_yticks(np.arange(len(labels)), [CLASS_NAMES[label] for label in labels])
        ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.7)
        ax.tick_params(which="both", length=0)
        ax.set_xlabel("Predicted class", labelpad=7)
        ax.set_ylabel("True class", labelpad=5)
        # The unit identifier is given in the manuscript caption.
        for spine in ax.spines.values():
            spine.set_visible(False)
        colorbar = fig.colorbar(image, ax=ax, shrink=0.84, fraction=0.044, pad=0.035,
                               ticks=[0, 25, 50, 75, 100])
        colorbar.ax.tick_params(length=0)
        colorbar.outline.set_visible(False)
        colorbar.set_label("Within true class (%)", labelpad=9)
        description = f"VTMamba in-domain predictions for unit {unit}; full held-out test set; cell counts and row-normalized colours."
        if unit == "303":
            description = (
                "VTMamba in-domain predictions for unit 303; displayed classes 0-5; "
                "class 7 row and column omitted; original cell counts and full-row "
                "normalization retained. Three class-5 predictions to class 7 are "
                "outside the displayed submatrix."
            )
        output = OUTPUT.with_name(f"{OUTPUT.name}_{unit}")
        fig.savefig(output.with_suffix(".svg"), metadata={"Description": description})
        fig.savefig(output.with_suffix(".png"), dpi=300, metadata={"Description": description})
        plt.close(fig)


if __name__ == "__main__":
    main()
