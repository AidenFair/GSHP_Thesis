"""Distribution views supporting a manual choice of visible class evidence."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Knowledge_Base"
ANALYSIS = OUT / "_analysis"
DATA = json.loads((ANALYSIS / "统计_303.json").read_text(encoding="utf-8"))
assert hashlib.sha256((ROOT / DATA["source"]).read_bytes()).hexdigest() == DATA["sha256"]
font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 10})
classes = DATA["classes"]
features = list(classes["0"]["statistics"])
colors = ["#546e7a", "#1976d2", "#d98b00", "#b33c3c", "#7b48a0", "#15947c", "#cd517f"]


def plot_distributions():
    for page, start in enumerate(range(0, len(features), 8), 1):
        fig, axes = plt.subplots(4, 2, figsize=(13, 14), constrained_layout=True)
        for ax, feature in zip(axes.flat, features[start:start + 8]):
            normal = classes["0"]["statistics"][feature]
            ax.axvspan(normal["p10"], normal["p90"], color="#dde4e9", alpha=0.65)
            boxes = []
            for k, c in classes.items():
                s = c["statistics"][feature]
                boxes.append(dict(label=k, med=s["median"], q1=s["p25"], q3=s["p75"],
                                  whislo=s["p10"], whishi=s["p90"], fliers=[]))
            artists = ax.bxp(boxes, vert=False, patch_artist=True, showfliers=False,
                             medianprops={"color": "black", "linewidth": 1.8}, widths=0.55)
            for box, color in zip(artists["boxes"], colors):
                box.set_facecolor(color)
                box.set_alpha(0.75)
            ax.invert_yaxis()
            ax.set_title(feature, loc="left", fontweight="bold")
            ax.set_ylabel("label_id_clean")
            ax.grid(axis="x", color="#dddddd", linewidth=0.5)
        for ax in list(axes.flat)[len(features[start:start + 8]):]:
            ax.set_visible(False)
        fig.suptitle("303类内分布：线段P10–P90，箱体P25–P75，黑线中位数；灰底为正常区间", fontsize=12)
        path = ANALYSIS / f"直观观察_303_{page}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        print(path)


def write_report():
    # Manually selected after viewing all 23 distributions, not a model ranking.
    selections = {
        "0": [
            ("冷凝器制冷剂压力", "各类中位数中最高。"),
            ("load_mean", "明显区别于类别2、3、5的近零负载；与类别4接近。"),
            ("冷凝水出水温度", "各类中位数中最高，分布较集中。"),
        ],
        "1": [
            ("平均低级电机负载", "集中在正常区间上部及其以上。"),
            ("平均高级电机负载", "同样集中在正常区间上部及其以上。"),
            ("冷凝器制冷剂压力", "典型值低于正常类，分布与正常类部分重叠。"),
        ],
        "2": [
            ("load_mean", "接近零。"),
            ("HS压缩机制冷剂排放温度", "虽低于正常类，但明显高于同为近零负载的类别3、5。"),
            ("冷凝器制冷剂压力", "分布远离正常区间，与类别5有明显重叠。"),
        ],
        "3": [
            ("load_mean", "接近零。"),
            ("HS压缩机制冷剂排放温度", "集中在约21附近，各类中位数中最低。"),
            ("冷冻水出水温度", "集中在约20附近，各类中位数中最高。"),
        ],
        "4": [
            ("load_mean", "与正常类接近，低于类别1的典型水平。"),
            ("冷凝器制冷剂压力", "低于正常类，不能按类别名称认定其压力最高。"),
            ("LS压缩机制冷剂排放温度", "低于正常类，与类别1、2的分布仍有重叠。"),
        ],
        "5": [
            ("load_mean", "接近零。"),
            ("HS压缩机制冷剂排放温度", "类内分布较宽，典型水平介于类别3与类别2之间。"),
            ("冷凝器制冷剂压力", "分布远离正常区间，与类别2有明显重叠。"),
        ],
        "7": [
            ("平均低级电机负载", "集中在正常区间上部及其以上。"),
            ("平均高级电机负载", "接近零，与低级负载形成明显不对称。"),
            ("冷凝器制冷剂压力", "典型水平介于类别2、3、5与类别0、1、4之间。"),
        ],
    }
    levels = json.loads((ANALYSIS / "相对高低_303.json").read_text(encoding="utf-8"))
    assert levels["sha256"] == DATA["sha256"]
    assert set(selections) == set(classes)
    rows = []
    audit = {"source": DATA["source"], "sha256": DATA["sha256"],
             "group": "label_id_clean", "selection_method": "Manual visual inspection of all 23 class distributions (P10, P25, median, P75, P90).",
             "level_definition": levels["level_rules"], "classes": {}}
    for label, items in selections.items():
        assert 1 <= len(items) <= 3
        assert len({feature for feature, _ in items}) == len(items)
        row = [f"{label}：{classes[label]['name']}"]
        audit["classes"][label] = []
        for feature, observation in items:
            s = classes[label]["statistics"][feature]
            level = levels["variables"][feature]["classes"][label]["level"]
            row.append(f"**{feature}**：{level}；中位数{s['median']:.2f}，P10–P90为{s['p10']:.2f}–{s['p90']:.2f}。{observation}")
            audit["classes"][label].append({"feature": feature, "level": level,
                                            "median": s["median"], "p10": s["p10"], "p90": s["p90"],
                                            "observation": observation})
        row.extend(["—"] * (4 - len(row)))
        rows.append(row)
    table = [["类别（label_id_clean）", "明显证据变量1", "明显证据变量2", "明显证据变量3"],
             ["---"] * 4] + rows
    output = OUT / "直观变量证据_303.md"
    output.write_text("\n".join("| " + " | ".join(row) + " |" for row in table) + "\n", encoding="utf-8")
    (ANALYSIS / "直观变量证据_303.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    assert len(output.read_text(encoding="utf-8").splitlines()) == len(classes) + 2
    print(output)


if __name__ == "__main__":
    plot_distributions()
    write_report()
