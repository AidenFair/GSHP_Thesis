"""Plot the complete VTMamba + KB + RDA + R1 method on both cross-unit tasks."""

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
SOURCE = ROOT / "Experiment 2.0/Code/Output/api_comparison_top3_deepseek-ai_DeepSeek-R1_9bbae702e4"
OUTPUT = Path(__file__).with_name("Figure_R1_Cross_Domain_Confusion")
CLASS_NAMES = ["0  Normal", "1  Guide vane switch", "2  LP oil pump",
               "3  HP motor current", "4  Discharge pressure", "5  Bypass differential"]
DIRECTIONS = [("303to304", "(a) 303 → 304"), ("304to303", "(b) 304 → 303")]


def load_matrices():
    summaries = {r["direction"]: r for r in json.loads((SOURCE / "results.json").read_text(encoding="utf-8"))}
    matrices = {direction: np.zeros((6, 6), dtype=int) for direction, _ in DIRECTIONS}
    seen = set()
    with (SOURCE / "responses.jsonl").open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            direction = record["direction"]
            key = (direction, record["endpoint"])
            assert key not in seen, f"Duplicate test endpoint: {key}"
            seen.add(key)
            truth, prediction = int(record["truth"]), int(record["prediction"])
            assert truth in range(6) and prediction in range(6)
            matrices[direction][truth, prediction] += 1
    for direction, matrix in matrices.items():
        summary = summaries[direction]
        assert summary["invalid"] == 0
        assert matrix.sum() == summary["completed"] == summary["expected"] == 100
        saved = np.asarray(summary["confusion_matrix"])
        labels = summary["confusion_labels"]
        indices = [labels.index(label) for label in range(6)]
        assert saved.sum() == matrix.sum()
        assert np.array_equal(matrix, saved[np.ix_(indices, indices)])
        accuracy = float(matrix.trace() / matrix.sum())
        macro_f1 = float((2 * matrix.diagonal() / (matrix.sum(axis=0) + matrix.sum(axis=1))).mean())
        assert abs(accuracy - summary["combined_accuracy"]) < 1e-12
        assert abs(macro_f1 - summary["macro_f1"]) < 1e-12
        print(json.dumps({"direction": direction, "samples": int(matrix.sum()),
                          "accuracy": accuracy, "macro_f1": macro_f1,
                          "matrix": matrix.tolist()}))
    return matrices


def main():
    matrices = load_matrices()
    plt.style.use("default")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "svg.fonttype": "none", "axes.titleweight": "semibold"})
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.7), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.025, h_pad=0.025, wspace=0.025)
    for ax, (direction, title) in zip(axes, DIRECTIONS):
        counts = matrices[direction]
        proportions = counts / counts.sum(axis=1, keepdims=True) * 100
        image = ax.imshow(proportions, cmap="Blues", vmin=0, vmax=100, interpolation="nearest")
        for row, column in np.ndindex(counts.shape):
            value = int(counts[row, column])
            color = "white" if proportions[row, column] >= 55 else ("#9aa3ab" if value == 0 else "#17232d")
            ax.text(column, row, str(value), ha="center", va="center", fontsize=10,
                    color=color, fontweight="semibold" if row == column else "normal")
        ax.set_xticks(np.arange(6), [str(label) for label in range(6)])
        ax.set_yticks(np.arange(6), CLASS_NAMES)
        ax.set_xticks(np.arange(-0.5, 6, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 6, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.7)
        ax.tick_params(which="both", length=0)
        ax.set_xlabel("Predicted class", labelpad=7)
        ax.set_ylabel("True class", labelpad=5)
        ax.set_title(title, fontsize=12, pad=12)
        for spine in ax.spines.values():
            spine.set_visible(False)
    colorbar = fig.colorbar(image, ax=axes, shrink=0.81, fraction=0.026, pad=0.025,
                           ticks=[0, 25, 50, 75, 100])
    colorbar.ax.tick_params(length=0)
    colorbar.outline.set_visible(False)
    colorbar.set_label("Within true class (%)", labelpad=9)
    description = "Complete VTMamba + knowledge base + RDA + DeepSeek-R1 cross-unit diagnosis; cell counts and row-normalized colours."
    fig.savefig(OUTPUT.with_suffix(".svg"), metadata={"Description": description})
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=300, metadata={"Description": description})
    plt.close(fig)


if __name__ == "__main__":
    main()
