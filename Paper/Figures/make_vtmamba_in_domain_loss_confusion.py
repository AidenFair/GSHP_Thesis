"""Plot seed-0 loss curves above ten-seed mean confusion matrices."""
import csv
import json
from pathlib import Path

from make_vtmamba_confusion import CLASS_NAMES, ROOT, SOURCE
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle


OUTPUT = Path(__file__).with_name("Figure_VTMamba_In_Domain_Loss_Confusion")
EVALUATIONS = ROOT / "output/vtmamba_in_domain_10seeds_20261127"


def plot_loss(ax, unit):
    with (SOURCE / f"VTMamba_{unit}" / "history.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    epochs = [int(row["epoch"]) for row in rows]
    assert epochs == list(range(1, 101))
    ax.plot(epochs, [float(row["train_loss"]) for row in rows], color="#25649a", linewidth=1)
    ax.set(yscale="log", xlim=(1, 100), ylim=(2e-4, 2), xlabel="Epoch")
    ax.set_xticks([1, 20, 40, 60, 80, 100])
    ax.set_yticks([1e-3, 1e-2, 1e-1, 1.])
    ax.grid(axis="y", which="major", color="#d8e1e7", linewidth=.45)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(which="major", length=2, pad=1.7)
    ax.tick_params(which="minor", length=0)


def mean_confusion(unit):
    labels = list(range(6))
    outputs = labels + ([7] if unit == "303" else [])
    matrices = []
    for seed in range(10):
        path = EVALUATIONS / f"seed_{seed}" / unit / "metrics.json"
        run = json.loads(path.read_text(encoding="utf-8"))
        assert run["unit"] == unit and run["seed"] == seed
        assert run["labels"] == labels and run["output_classes"] == outputs
        matrix = np.asarray(run["confusion_truth_by_prediction"])
        assert matrix.shape == (6, len(outputs)) and matrix.sum() == run["window_count"]
        if matrices:
            assert np.array_equal(matrix.sum(axis=1), matrices[0].sum(axis=1))
            assert run["window_identity_sha256"] == window_hash
        else:
            window_hash = run["window_identity_sha256"]
        matrices.append(matrix)
    counts = np.mean(matrices, axis=0)
    # All predictions, including class 7 for unit 303, enter the denominator.
    proportions = counts[:, :6] / counts.sum(axis=1, keepdims=True) * 100
    return counts[:, :6], proportions


def plot_confusion(ax, unit, cmap, scale):
    counts, proportions = mean_confusion(unit)
    for row, col in np.ndindex(counts.shape):
        percentage = proportions[row, col]
        ax.add_patch(Rectangle((col-.5, row-.5), 1, 1, linewidth=.4, edgecolor="white",
                               facecolor=cmap(scale(percentage))))
        ink = "white" if percentage >= 55 else "#7a8692" if counts[row, col] == 0 else "#17232d"
        label = f"{counts[row, col]:.1f}".removesuffix(".0")
        ax.text(col, row, label, ha="center", va="center", color=ink,
                fontsize=6.4 if len(label) > 6 else 7.5, weight="bold" if row == col else "normal")
    labels = list(range(6))
    ax.set(xlim=(-.5, 5.5), ylim=(5.5, -.5), xlabel="Predicted class")
    ax.set_xticks(labels)
    ax.set_yticks(labels, [CLASS_NAMES[i] for i in labels] if unit == "303" else labels)
    ax.tick_params(length=0, pad=1.7)
    ax.spines[:].set_visible(False)


def main():
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8,
                         "mathtext.fontset": "stix", "axes.linewidth": .55,
                         "axes.labelpad": 2, "svg.fonttype": "none"})
    width, height = 463, 342
    fig = plt.figure(figsize=(width/72, height/72))
    cmap, scale = plt.get_cmap("Blues"), Normalize(0, 100)
    matrix_bottom, matrix_size = 37, 144
    for unit, center, loss_label, matrix_label in [
        ("303", 154, "(a)", "(c)"),
        ("304", 343, "(b)", "(d)"),
    ]:
        loss = fig.add_axes([(center-82)/width, 226/height, 164/width, 108/height])
        plot_loss(loss, unit)
        matrix = fig.add_axes([(center-matrix_size/2)/width, matrix_bottom/height,
                               matrix_size/width, matrix_size/height])
        plot_confusion(matrix, unit, cmap, scale)
        if unit == "303":
            loss.set_ylabel("Training loss (log scale)")
            matrix.set_ylabel("True class")
        for label, y in [(loss_label, 191), (matrix_label, 2)]:
            fig.text(center/width, y/height, label, ha="center", va="bottom", fontsize=9)
    bar = fig.colorbar(plt.cm.ScalarMappable(scale, cmap),
                       cax=fig.add_axes([425/width, matrix_bottom/height, 5/width, matrix_size/height]),
                       ticks=[0, 25, 50, 75, 100])
    bar.ax.tick_params(length=0, pad=1.7)
    bar.outline.set_visible(False)
    bar.set_label("Within true class (%)", labelpad=3)
    description = ("(a,b) Seed-0 training loss for GSHP units 303 and 304. "
                   "(c,d) In-domain confusion matrices averaged over seeds 0-9. "
                   "Cell labels are mean window counts. Colour gives the percentage within "
                   "each true class, including predictions to class 7 in the denominator for unit 303.")
    fig.savefig(OUTPUT.with_suffix(".svg"), metadata={"Description": description, "Date": None})
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=450, metadata={"Description": description})
    plt.close(fig)


if __name__ == "__main__":
    main()
