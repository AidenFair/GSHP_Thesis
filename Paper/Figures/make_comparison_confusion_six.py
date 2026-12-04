"""Six methods in one row, using the recorded 100-sample evaluation only.

One figure per transfer direction. These runs are separate from the ten-seed
accuracy tables in V2.2; no seed identity or full-test-set performance is inferred.
All cells are reconstructed from predictions, without scaling or interpolation.
"""

import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "gshp-matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
BASELINES = ROOT / "Experiment 2.0/Comparative experiment"
RUN = "comparison_20261025_full"
PROPOSED = ROOT / "Experiment 2.0/Code/Output/api_comparison_top3_deepseek-ai_DeepSeek-R1_9bbae702e4"
METHODS = {
    "AWA_Ensemble": "AWA-Ensemble",
    "HDS_DANN": "HDS-DANN",
    "TCA_SVM_AD": "TCA-SVM-AD",
    "Graph_UDA": "Graph-UDA",
    "TCDF_CAN": "TCDF-CAN",
    "Proposed": "Proposed method",
}
DIRECTIONS = ("303to304", "304to303")


def file_record(path):
    return {"path": path.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def counts_from_records(records, id_key):
    counts = np.zeros((6, 6), dtype=int)
    samples = {}
    for row in records:
        endpoint = int(row[id_key])
        truth, prediction = int(row["truth"]), int(row["prediction"])
        assert endpoint not in samples, f"Duplicate test sample {endpoint}"
        assert truth in range(6) and prediction in range(6)
        samples[endpoint] = truth
        counts[truth, prediction] += 1
    assert len(samples) == int(counts.sum()) == 100
    assert np.all(counts.sum(axis=1) > 0)
    return counts, samples


def statistics(counts):
    accuracy = float(counts.trace() / counts.sum())
    macro_f1 = float(np.mean(2 * counts.diagonal() /
                            (counts.sum(axis=0) + counts.sum(axis=1))))
    return accuracy, macro_f1


def load_and_verify():
    matrices, provenance, reference_samples = {}, [], {}
    for method, name in METHODS.items():
        if method == "Proposed":
            continue
        for direction in DIRECTIONS:
            folder = BASELINES / method / "Output" / RUN / direction
            pred_path, metric_path = folder / "predictions.csv", folder / "metrics.json"
            metric = json.loads(metric_path.read_text(encoding="utf-8-sig"))
            assert metric["method"] == method and metric["direction"] == direction
            assert metric["smoke"] is False and metric["samples"] == 100
            with pred_path.open(encoding="utf-8-sig", newline="") as stream:
                counts, samples = counts_from_records(csv.DictReader(stream), "original_row_id")
            assert np.array_equal(counts, metric["confusion_matrix"])
            reference_samples.setdefault(direction, samples)
            assert samples == reference_samples[direction], f"Different samples: {method} {direction}"
            accuracy, macro_f1 = statistics(counts)
            assert abs(accuracy - metric["accuracy"]) < 1e-12
            assert abs(macro_f1 - metric["macro_f1"]) < 1e-12
            matrices[method, direction] = counts
            provenance.append({"method": name, "direction": direction,
                               "sample_count": 100, "accuracy": accuracy,
                               "macro_f1": macro_f1, "confusion_matrix": counts.tolist(),
                               "predictions": file_record(pred_path),
                               "metrics": file_record(metric_path),
                               "implementation_fidelity": metric["fidelity"]})

    pred_path, metric_path = PROPOSED / "responses.jsonl", PROPOSED / "results.json"
    with pred_path.open(encoding="utf-8-sig") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    assert len(records) == 200
    summaries = {row["direction"]: row for row in json.loads(metric_path.read_text(encoding="utf-8-sig"))}
    for direction in DIRECTIONS:
        counts, samples = counts_from_records(
            [row for row in records if row["direction"] == direction], "endpoint")
        assert samples == reference_samples[direction], f"Different proposed-method samples: {direction}"
        summary = summaries[direction]
        assert summary["completed"] == summary["expected"] == 100 and summary["invalid"] == 0
        saved = np.asarray(summary["confusion_matrix"])
        indices = [summary["confusion_labels"].index(label) for label in range(6)]
        assert saved.sum() == counts.sum()
        assert np.array_equal(counts, saved[np.ix_(indices, indices)])
        accuracy, macro_f1 = statistics(counts)
        assert abs(accuracy - summary["combined_accuracy"]) < 1e-12
        assert abs(macro_f1 - summary["macro_f1"]) < 1e-12
        matrices["Proposed", direction] = counts
        provenance.append({"method": METHODS["Proposed"], "direction": direction,
                           "sample_count": 100, "accuracy": accuracy,
                           "macro_f1": macro_f1, "confusion_matrix": counts.tolist(),
                           "predictions": file_record(pred_path),
                           "metrics": file_record(metric_path)})
    return matrices, provenance


def plot_row(direction, matrices):
    fig = plt.figure(figsize=(10.8, 2.48), facecolor="white")
    grid = fig.add_gridspec(1, 7, width_ratios=[1] * 6 + [0.075],
                           left=0.047, right=0.955, bottom=0.31, top=0.96,
                           wspace=0.22)
    for index, (method, name) in enumerate(METHODS.items()):
        ax = fig.add_subplot(grid[0, index])
        counts = matrices[method, direction]
        percent = counts / counts.sum(axis=1, keepdims=True) * 100
        heatmap = ax.imshow(percent, cmap="Blues", vmin=0, vmax=100, interpolation="nearest")
        for row, column in np.ndindex(counts.shape):
            value = int(counts[row, column])
            color = "white" if percent[row, column] >= 55 else ("#9aa3ab" if value == 0 else "#17232d")
            ax.text(column, row, str(value), ha="center", va="center", fontsize=11,
                    color=color, fontweight="bold" if row == column else "normal")
        ax.set_xticks(range(6), [str(value) for value in range(6)])
        ax.set_yticks(range(6), [str(value) for value in range(6)] if index == 0 else [])
        ax.tick_params(which="both", length=0, pad=3, labelsize=10)
        ax.set_xticks(np.arange(-0.5, 6, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 6, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.55)
        if index == 0:
            ax.set_ylabel("True class", fontsize=11, labelpad=5)
        # Method and panel labels sit below the matrices, with no top titles.
        ax.text(0.5, -0.26, f"({chr(97 + index)}) {name}", transform=ax.transAxes,
                ha="center", va="top", fontsize=10)
        for spine in ax.spines.values():
            spine.set_visible(False)
    cax = fig.add_subplot(grid[0, 6])
    colorbar = fig.colorbar(heatmap, cax=cax, ticks=[0, 25, 50, 75, 100])
    colorbar.ax.tick_params(length=0, labelsize=9, pad=3)
    colorbar.outline.set_visible(False)
    colorbar.set_label("Within true class (%)", fontsize=10, labelpad=4)
    fig.text(0.49, 0.03, "Predicted class", ha="center", va="bottom", fontsize=11)
    description = (
        f"{direction}: AWA-Ensemble, HDS-DANN, TCA-SVM-AD, Graph-UDA, TCDF-CAN, proposed method. "
        "Measured counts from the same 100 fixed target-unit samples; no count scaling. "
        "Rows are true classes and columns are predicted classes (0-5); colors are row percentages. "
        "These single-run predictions do not represent any seed or the mean of Tables 4.3/4.4 in V2.2.")
    target = OUT / f"Figure_Comparison_Confusion_Six_{direction}"
    fig.savefig(target.with_suffix(".svg"), metadata={"Description": description})
    fig.savefig(target.with_suffix(".png"), dpi=450, metadata={"Description": description})
    plt.close(fig)


def main():
    font = findfont(FontProperties(family="Times New Roman"), fallback_to_default=False)
    plt.rcParams.update({"font.family": "Times New Roman", "svg.fonttype": "none",
                         "axes.unicode_minus": False})
    matrices, provenance = load_and_verify()
    for direction in DIRECTIONS:
        plot_row(direction, matrices)
    report = {"scope": "Separate measured 100-sample single-run evaluation, not the V2.2 ten-seed table results",
              "same_samples_and_truth_across_all_six_methods": True,
              "count_scaling": "none", "class_order": list(range(6)), "font": font,
              "panels": {chr(97 + index): name for index, name in enumerate(METHODS.values())},
              "results": provenance}
    (OUT / "source_data/comparison_confusion_six_verified.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for item in provenance:
        print(f"{item['direction']} {item['method']}: n={item['sample_count']}, accuracy={item['accuracy']:.2%}")


if __name__ == "__main__":
    main()
