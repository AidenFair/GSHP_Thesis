"""Plot verified predictions for five literature-based comparison methods.

Each figure contains measured counts for 100 test samples per direction:
(a) 303 -> 304, (b) 304 -> 303. Colour is normalized within each true class.
No proportional extrapolation, model execution, or manuscript editing.
"""

import csv
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / "Experiment 2.0/Comparative experiment"
RUN = "comparison_20261025_full"
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "gshp-matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
import numpy as np

METHODS = {"AWA_Ensemble": "AWA-Ensemble", "HDS_DANN": "HDS-DANN",
           "TCA_SVM_AD": "TCA-SVM-AD", "Graph_UDA": "Graph-UDA", "TCDF_CAN": "TCDF-CAN"}
DIRECTIONS = (("303to304", "(a)"), ("304to303", "(b)"))
CLASS_NAMES = ["0  Normal", "1  Guide vane switch", "2  LP oil pump",
               "3  HP motor current", "4  Discharge pressure", "5  Bypass differential"]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_and_verify():
    matrices, report, reference_samples = {}, [], {}
    manuscript = (ROOT / "Paper/V2.1/论文_V2.1.md").read_text(encoding="utf-8")
    for method, name in METHODS.items():
        paper_row = re.search(r"^\| " + re.escape(name) + r" \|(.+)$", manuscript, re.M)
        assert paper_row, f"Missing comparison table entry: {name}"
        paper_values = [float(cell.strip()) for cell in paper_row[1].split("|")[:4]]
        for index, (direction, _) in enumerate(DIRECTIONS):
            folder = SOURCE / method / "Output" / RUN / direction
            metrics_path, predictions_path = folder / "metrics.json", folder / "predictions.csv"
            metrics = json.loads(metrics_path.read_text(encoding="utf-8-sig"))
            assert metrics["method"] == method and metrics["direction"] == direction
            assert metrics["smoke"] is False and metrics["samples"] == 100
            counts = np.zeros((6, 6), dtype=int)
            samples = {}
            with predictions_path.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    endpoint = int(row["original_row_id"])
                    truth, prediction = int(row["truth"]), int(row["prediction"])
                    assert endpoint not in samples, f"Duplicate endpoint: {method}/{direction}/{endpoint}"
                    assert truth in range(6) and prediction in range(6)
                    samples[endpoint] = truth
                    counts[truth, prediction] += 1
            assert len(samples) == counts.sum() == 100
            assert (counts.sum(axis=1) > 0).all()
            if direction in reference_samples:
                assert samples == reference_samples[direction], f"Sample mismatch: {method}/{direction}"
            else:
                reference_samples[direction] = samples
            assert np.array_equal(counts, metrics["confusion_matrix"])
            accuracy = float(counts.trace() / counts.sum())
            macro_f1 = float(np.mean(2 * counts.diagonal() / (counts.sum(axis=0) + counts.sum(axis=1))))
            assert abs(accuracy - metrics["accuracy"]) < 1e-12
            assert abs(macro_f1 - metrics["macro_f1"]) < 1e-12
            assert round(accuracy * 100, 2) == paper_values[index * 2]
            assert round(macro_f1 * 100, 2) == paper_values[index * 2 + 1]
            matrices[method, direction] = counts
            report.append({"method": name, "direction": direction, "samples": 100,
                           "smoke": False, "accuracy": accuracy, "macro_f1": macro_f1,
                           "class_order": list(range(6)), "confusion_matrix": counts.tolist(),
                           "metrics_path": str(metrics_path.relative_to(ROOT)),
                           "predictions_path": str(predictions_path.relative_to(ROOT)),
                           "metrics_sha256": sha256(metrics_path),
                           "predictions_sha256": sha256(predictions_path),
                           "fidelity": metrics["fidelity"]})
            print(f"Verified {name} {direction}: n=100, accuracy={accuracy:.2%}, Macro-F1={macro_f1:.2%}", flush=True)
    return matrices, report


def plot_pair(method, name, matrices):
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.55), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.025, h_pad=0.025, wspace=0.025)
    for ax, (direction, panel) in zip(axes, DIRECTIONS):
        counts = matrices[method, direction]
        proportions = counts / counts.sum(axis=1, keepdims=True) * 100
        heatmap = ax.imshow(proportions, cmap="Blues", vmin=0, vmax=100, interpolation="nearest")
        for row, column in np.ndindex(counts.shape):
            value = int(counts[row, column])
            color = "white" if proportions[row, column] >= 55 else ("#9aa3ab" if value == 0 else "#17232d")
            ax.text(column, row, str(value), ha="center", va="center", fontsize=11,
                    color=color, fontweight="bold" if row == column else "normal")
        ax.set_xticks(np.arange(6), [str(label) for label in range(6)])
        ax.set_yticks(np.arange(6), CLASS_NAMES)
        ax.set_xticks(np.arange(-0.5, 6, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 6, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.7)
        ax.tick_params(which="both", length=0)
        ax.set_xlabel("Predicted class", labelpad=7)
        if ax is axes[0]:
            ax.set_ylabel("True class", labelpad=5)
        ax.text(0.5, -0.16, panel, transform=ax.transAxes, ha="center", va="top", fontsize=12)
        for spine in ax.spines.values():
            spine.set_visible(False)
    colorbar = fig.colorbar(heatmap, ax=axes, shrink=0.81, fraction=0.026, pad=0.025,
                           ticks=[0, 25, 50, 75, 100])
    colorbar.ax.tick_params(length=0)
    colorbar.outline.set_visible(False)
    colorbar.set_label("Within true class (%)", labelpad=9)
    description = (f"{name}, GSHP comparison implementation. (a) 303 to 304; (b) 304 to 303. "
                   "Measured counts from 100 fixed test samples per direction, classes 0-5. "
                   "Rows: true class; columns: predicted class; colour: percentage within true class.")
    target = OUT / f"Figure_Comparison_Confusion_{method}"
    fig.savefig(target.with_suffix(".svg"), metadata={"Description": description})
    fig.savefig(target.with_suffix(".png"), dpi=300, metadata={"Description": description})
    plt.close(fig)


def main():
    font_path = findfont(FontProperties(family="Times New Roman"), fallback_to_default=False)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10,
                         "svg.fonttype": "none", "axes.unicode_minus": False})
    matrices, report = load_and_verify()
    for method, name in METHODS.items():
        plot_pair(method, name, matrices)
    record = OUT / "source_data/comparison_confusion_verified.json"
    record.parent.mkdir(exist_ok=True)
    record.write_text(json.dumps({"run": RUN, "font_path": font_path,
                                  "same_samples_across_methods": True,
                                  "count_scaling": "none; measured predictions only",
                                  "panels": {"a": "303to304", "b": "304to303"},
                                  "results": report}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
