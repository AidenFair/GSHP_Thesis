"""Figure 3: PCA scatter of core-18 for units 303 and 304 (noisy features, clean labels)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from pathlib import Path

plt.style.use("default")
plt.rcParams["svg.fonttype"] = "none"
ROOT = Path(__file__).resolve().parents[2]
CORE = ["平均低级电机负载", "平均高级电机负载", "冷凝器制冷剂压力", "蒸发器制冷剂压力",
        "HS压缩机制冷剂排放温度", "LS压缩机制冷剂排放温度",
        "冷冻水进水温度", "冷冻水出水温度", "冷凝水进水温度", "冷凝水出水温度",
        "ΔT_chw", "ΔT_cdw", "ΔP_ref", "load_mean", "load_imbalance",
        "superheat_proxy", "subcool_proxy", "is_running"]
# NPG-style class colours; Normal remains a neutral hollow ring.
CLS = {0: ("NO", "#6F6F6F", "o"), 1: ("GV", "#3C5488", "o"), 2: ("LPS", "#00A087", "^"),
       3: ("HVM", "#E64B35", "s"), 4: ("HEP", "#8491B4", "D"), 5: ("HBP", "#7E6148", "v"), 7: ("MCP", "#4DBBD5", "P")}
NAMES = {0: "NO  normal", 1: "GV  guide-vane limit switch not closed", 2: "LPS  LP-stage oil pump not running",
         3: "HVM  HP-stage motor current high (cold idle)", 4: "HEP  high exhaust pressure",
         5: "HBP  high bypass ΔP", 7: "MCP  mid-condensing-pressure operation"}
N, SEED = 15000, 0

def pca2(X):
    Z = (X - X.mean(0)) / X.std(0).clip(1e-9)
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    var = S**2 / (S**2).sum()
    return Z @ Vt[:2].T, var[:2]

for unit, fignum in (("303", 3), ("304", 4)):
    fig, ax = plt.subplots(figsize=(4.8, 5.6), dpi=300)
    df = pd.read_csv(f"{ROOT}/Data/{unit}_修正版/热泵{unit}数据_修正版_噪声.csv",
                     usecols=CORE + ["label_id_clean"], encoding="utf-8-sig")
    X = df[CORE].astype(float).copy()
    X["平均高级电机负载"] = X["平均高级电机负载"].clip(0, 100)
    X = X.fillna(X.median()).to_numpy()
    P, var = pca2(X)                                   # fitted on all rows of this unit
    y = df["label_id_clean"].to_numpy()
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(P), size=min(N, len(P)), replace=False)
    Ps, ys = P[idx], y[idx]
    order = [c for c in (5, 3, 1, 4, 2, 7) if c in set(ys)] + [0]   # big clusters first, Normal on top
    for c in order:
        m = ys == c
        ab, col, mk = CLS[c]
        if c == 0:
            ax.scatter(Ps[m, 0], Ps[m, 1], s=9, marker=mk, facecolors="none", edgecolors=col,
                       linewidths=0.5, alpha=0.85, zorder=4, rasterized=True)
        else:
            ax.scatter(Ps[m, 0], Ps[m, 1], s=5, marker=mk, c=col, alpha=0.45, linewidths=0, zorder=2, rasterized=True)
    OFF = {"303": {1: (0.9, 1.7), 0: (0.9, -2.0), 4: (-1.6, 1.6)},
           "304": {1: (0.9, 1.6), 0: (-0.2, -2.2), 4: (-1.8, 1.3), 2: (1.5, 1.1), 5: (-1.9, 1.2)}}[unit]
    for c in order:                                     # direct labels at cluster medians (offset + leader where crowded)
        m = y == c
        if m.sum() == 0: continue
        cx, cy = np.median(P[m, 0]), np.median(P[m, 1])
        print(unit, CLS[c][0], round(cx, 2), round(cy, 2))
        kw = dict(fontsize=9, ha="center", va="center", zorder=6,
                  path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
        if c in OFF:
            dx, dy = OFF[c]
            ax.annotate(CLS[c][0], xy=(cx, cy), xytext=(cx + dx, cy + dy), **kw,
                        arrowprops=dict(arrowstyle="-", color="black", lw=0.8, shrinkB=1.5))
        else:
            ax.text(cx, cy, CLS[c][0], **kw)
    ax.set_title(f"Unit {unit}  ·  {len(set(ys))} clusters")
    ax.set_xlabel(f"PC1 ({var[0]:.1%})")
    ax.set_ylabel(f"PC2 ({var[1]:.1%})")
    present = [c for c in (0, 1, 2, 3, 4, 5, 7) if c in set(y)]
    handles = [Line2D([], [], marker=CLS[c][2], linestyle="", markersize=5,
                      markerfacecolor="none" if c == 0 else CLS[c][1], markeredgecolor=CLS[c][1],
                      markeredgewidth=0.8, label=NAMES[c]) for c in present]
    fig.legend(handles=handles, loc="lower center", ncol=1, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.015), handletextpad=0.6)
    fig.tight_layout(rect=(0, 0.28 if unit == "303" else 0.25, 1, 1))
    out = f"{ROOT}/Paper/Figures/Figure_{fignum}_PCA_{unit}"
    fig.savefig(out + ".png", dpi=300, facecolor="white")
    fig.savefig(out + ".svg", facecolor="white")
    plt.close(fig)
    print("written", out)
