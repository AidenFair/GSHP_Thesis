"""Matplotlib-default plots of LLM results on the wake samples.

Run this file to generate the three figures used in the paper. Add
``--include-latency`` to also regenerate the separate latency figure.
"""
import argparse
import json
import os
from pathlib import Path
import tempfile

# Keep the font cache writable when running in a restricted workspace.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "gshp-matplotlib"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

plt.style.use("default")
plt.rcParams["svg.fonttype"] = "none"
ROOT = Path(__file__).resolve().parents[2]
MODELS = ["Gemma\n2B-it", "Gemma\n7B-it", "Gemma 2\n9B-it", "Gemma 2\n27B-it", "R1-Distill\n1.5B", "R1-Distill\n7B", "R1-Distill\n14B", "R1-Distill\n32B"]
RUNS = ["gemma-2b-it", "gemma-7b-it", "gemma-2-9b-it", "gemma-2-27b-it", "deepseek-r1_1.5b", "deepseek-r1_7b",
        "DeepSeek-R1-Distill-Qwen-14B", "DeepSeek-R1-Distill-Qwen-32B"]
V6 = [True, True, False, False, False, False, False, False]  # single-MLP wake sample
MAC = [False, False, False, False, True, True, False, False] # Ollama on Mac; latency not comparable
ACC, COR, SPO, FR, FW, LAT = ({"fwd": [], "rev": []} for _ in range(6))
for direction, folder in (("fwd", "303to304"), ("rev", "304to303")):
    for i, run in enumerate(RUNS):
        path = ROOT / "Output" / run / folder / "test_agent_responses.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        wrong = [r for r in rows if r["mlp"] != r["true_clean"]]
        right = [r for r in rows if r["mlp"] == r["true_clean"]]
        rule_right = [r for r in rows if r["rule"] == r["true_clean"]]
        rule_wrong = [r for r in rows if r["rule"] != r["true_clean"]]
        ACC[direction].append(sum(r["llm"] == r["true_clean"] for r in rows) / len(rows))
        COR[direction].append(sum(r["llm"] == r["true_clean"] for r in wrong) / len(wrong))
        SPO[direction].append(sum(r["llm"] != r["true_clean"] for r in right) / len(right))
        FR[direction].append(sum(r["llm"] == r["rule"] for r in rule_right) / len(rule_right))
        FW[direction].append(sum(r["llm"] == r["rule"] for r in rule_wrong) / len(rule_wrong))
        LAT[direction].append(None if MAC[i] else sum(r["seconds"] for r in rows) / len(rows))
DPM = {"fwd": 0.4133, "rev": 0.4533}
COL = {"fwd": "#3C5488", "rev": "#E64B35"}
x = np.arange(len(MODELS)); w = 0.36

def frame(ax):
    ax.set_xticks(x, MODELS)
    ax.set_xlim(-0.65, len(MODELS) - 0.35)
    ax.axvline(1.5, color="0.6", linewidth=1, linestyle=":", zorder=1)

def bars(ax, data, fmt, log=False, inside=False):
    for d, off in (("fwd", -w/2), ("rev", w/2)):
        for i, v in enumerate(data[d]):
            if v is None: continue
            ax.bar(x[i] + off, v, w, color=COL[d], hatch="///" if V6[i] else None,
                   edgecolor="black", linewidth=0.5, zorder=3)
            if inside and v >= 0.15:
                label_y = v - 0.02
                if abs(v - 0.04 - SPO[d][i]) < 0.06:
                    label_y -= 0.10
                ax.text(x[i] + off, label_y, fmt(v), ha="center", va="top", fontsize=8, color="white", zorder=6)
            else:
                label_x = x[i] + off
                if inside and abs(v + 0.025 - SPO[d][i]) < 0.06:
                    label_x -= 0.15
                ax.text(label_x, v * (1.12 if log else 1) + (0 if log else 0.012), fmt(v),
                        ha="right" if (log and d == "fwd") else "left" if (log and d == "rev") else "center",
                        va="bottom", fontsize=8,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.2}, zorder=6)
    frame(ax)

BASE = [Patch(facecolor=COL["fwd"], label="303 → 304 (forward)"), Patch(facecolor=COL["rev"], label="304 → 303 (reverse)"),
        Patch(facecolor="white", hatch="///", edgecolor="black", label="Single-MLP sample")]

def finish(fig, name, handles, ncol=2):
    fig.legend(handles=handles, loc="lower center", ncol=ncol, fontsize=9,
               bbox_to_anchor=(0.5, 0.015), handlelength=2, columnspacing=1.5)
    fig.tight_layout(rect=(0, 0.19, 1, 1))
    out = ROOT / "Paper" / "Figures" / name
    fig.savefig(out.with_suffix(".png"), dpi=300)
    fig.savefig(out.with_suffix(".svg"))
    plt.close(fig); print("written", out)

def main(include_latency=False):
    # Accuracy: dashed lines retain the direction-specific DPM baselines.
    fig, ax = plt.subplots(figsize=(9.4, 4.8))
    bars(ax, ACC, lambda v: f"{v:.2f}")
    for d in ("fwd", "rev"):
        ax.hlines(DPM[d], 1.55, len(MODELS) - 0.35, color=COL[d], linestyle="--", zorder=2)
    ax.set_ylim(0, 0.9)
    ax.set_ylabel("Wake-set accuracy (clean ref.)")
    finish(fig, "Figure_5_Model_Accuracy", BASE + [
        Line2D([], [], color="black", linestyle="--", label="DPM initial prediction (direction colors)")])

    # Correction and spoil rates use the original conditional denominators.
    fig, ax = plt.subplots(figsize=(9.4, 4.8))
    bars(ax, COR, lambda v: f"{v:.2f}", inside=True)
    for d, off in (("fwd", -w/2), ("rev", w/2)):
        ax.scatter(x + off + 0.07, SPO[d], marker="x", s=35, color="black", zorder=5)
    ax.set_ylim(0, 0.9)
    ax.set_ylabel("Rate")
    finish(fig, "Figure_6_Model_Correction", BASE + [
        Line2D([], [], marker="x", linestyle="", color="black", markersize=6,
               label="Spoil rate (×); correction (bars)")])

    # Conditions are paired bars; directions occupy separate panels.
    # Values remain P(LLM follows rule | rule correct / incorrect).
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 4.8), sharey=True)
    for ax, d, title in zip(axes, ("fwd", "rev"),
                            ("(a) 303 → 304 (forward)", "(b) 304 → 303 (reverse)")):
        for values, off, color in ((FR[d], -w/2, COL["fwd"]),
                                   (FW[d], w/2, COL["rev"])):
            ax.bar(x + off, values, w, color=color,
                   edgecolor="black", linewidth=0.5)
            for i, value in enumerate(values):
                ax.text(x[i] + off, value + 0.015, f"{value:.0%}",
                        ha="center", va="bottom", fontsize=9)
        frame(ax)
        ax.set_ylim(0, 1)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.tick_params(axis="y", labelleft=True)
        ax.set_ylabel("LLM follows rule")
        ax.set_title(title)
    fig.legend(handles=[
        Patch(facecolor=COL["fwd"], edgecolor="black", linewidth=0.5, label="Rule correct"),
        Patch(facecolor=COL["rev"], edgecolor="black", linewidth=0.5, label="Rule incorrect")],
        loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=2)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    out = ROOT / "Paper" / "Figures" / "Figure_7_Model_Selectivity"
    fig.savefig(out.with_suffix(".png"), dpi=300)
    fig.savefig(out.with_suffix(".svg"))
    plt.close(fig)
    print("written", out)

    if include_latency:
        fig, ax = plt.subplots(figsize=(9.4, 4.8))
        bars(ax, LAT, lambda v: f"{v:.1f}", log=True)
        ax.set_yscale("log")
        ax.set_ylim(0.5, 80)
        ax.set_ylabel("Latency per row (s, log)")
        ax.text(4.5, 22, "1.5B / 7B: Ollama on a Mac\n7.5 s / 22 s (not comparable)",
                fontsize=8, ha="center", va="bottom")
        finish(fig, "Figure_8_Model_Latency", BASE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-latency", action="store_true")
    main(parser.parse_args().include_latency)
