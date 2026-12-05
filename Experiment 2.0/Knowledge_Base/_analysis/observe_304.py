"""Inspect current 304 class distributions before choosing visible evidence."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Knowledge_Base"
ANALYSIS = OUT / "_analysis"


def prepare_statistics():
    import numpy as np
    import pandas as pd

    levels = json.loads((ANALYSIS / "相对高低_304.json").read_text(encoding="utf-8"))
    source = ROOT / levels["source"]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == levels["sha256"]
    features = list(levels["variables"])
    frame = pd.read_csv(source, encoding="utf-8-sig", usecols=features + ["label_id_clean", "label_clean"])
    assert frame.notna().all().all()
    assert np.isfinite(frame[features].to_numpy()).all()
    assert len(frame) == levels["n"]
    data = {"source": levels["source"], "sha256": levels["sha256"], "n": len(frame), "group": "label_id_clean", "classes": {}}
    for label, group in frame.groupby("label_id_clean", sort=True):
        key = str(int(label))
        assert group["label_clean"].nunique() == 1
        assert len(group) == levels["classes"][key]["n"]
        quantiles = group[features].quantile([0.1, 0.25, 0.5, 0.75, 0.9])
        stats = {}
        for feature in features:
            stats[feature] = {name: float(quantiles.loc[q, feature]) for name, q in
                              [("p10", .1), ("p25", .25), ("median", .5), ("p75", .75), ("p90", .9)]}
            expected = levels["variables"][feature]
            assert np.isclose(stats[feature]["median"], expected["classes"][key]["median"], atol=1e-10, rtol=0)
            if key == "0":
                assert np.isclose(stats[feature]["p10"], expected["normal_p10"], atol=1e-10, rtol=0)
                assert np.isclose(stats[feature]["p90"], expected["normal_p90"], atol=1e-10, rtol=0)
        data["classes"][key] = {"name": str(group["label_clean"].iloc[0]), "n": len(group), "statistics": stats}
    (ANALYSIS / "统计_304.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified {len(frame)} rows, {len(data['classes'])} classes, {len(features)} variables.")


def plot_distributions():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    data = json.loads((ANALYSIS / "统计_304.json").read_text(encoding="utf-8"))
    font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 10})
    classes = data["classes"]
    features = list(classes["0"]["statistics"])
    colors = ["#546e7a", "#1976d2", "#d98b00", "#b33c3c", "#7b48a0", "#15947c"]
    for page, start in enumerate(range(0, len(features), 8), 1):
        fig, axes = plt.subplots(4, 2, figsize=(13, 14), constrained_layout=True)
        for ax, feature in zip(axes.flat, features[start:start + 8]):
            normal = classes["0"]["statistics"][feature]
            ax.axvspan(normal["p10"], normal["p90"], color="#dde4e9", alpha=.65)
            boxes = []
            for label, group in classes.items():
                s = group["statistics"][feature]
                boxes.append(dict(label=label, med=s["median"], q1=s["p25"], q3=s["p75"],
                                  whislo=s["p10"], whishi=s["p90"], fliers=[]))
            artists = ax.bxp(boxes, vert=False, patch_artist=True, showfliers=False,
                             medianprops={"color": "black", "linewidth": 1.8}, widths=.55)
            for box, color in zip(artists["boxes"], colors):
                box.set_facecolor(color)
                box.set_alpha(.75)
            ax.invert_yaxis()
            ax.set_title(feature, loc="left", fontweight="bold")
            ax.set_ylabel("label_id_clean")
            ax.grid(axis="x", color="#dddddd", linewidth=.5)
        for ax in list(axes.flat)[len(features[start:start + 8]):]:
            ax.set_visible(False)
        fig.suptitle("304类内分布：线段P10–P90，箱体P25–P75，黑线中位数；灰底为正常区间", fontsize=12)
        path = ANALYSIS / f"直观观察_304_{page}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        print(path)


def write_report():
    # Chosen manually after inspecting all 23 distributions for 304 itself.
    selections = {
        "0": [
            ("load_mean", "典型水平与类别1接近，明显区别于类别2、3的近零负载。"),
            ("HS压缩机制冷剂排放温度", "典型水平低于类别1、2、4，与类别5的分布重叠。"),
            ("蒸发器制冷剂饱和温度", "各类中位数中最高；类内低值部分与其他类别仍有重叠。"),
        ],
        "1": [
            ("load_mean", "集中在正常区间上部，典型水平高于类别4。"),
            ("HS压缩机制冷剂排放温度", "主要分布高于正常区间，与类别4明显重叠。"),
            ("LS压缩机制冷剂排放温度", "各类中位数中最高，主要分布明显偏离正常区间。"),
        ],
        "2": [
            ("load_mean", "接近零。"),
            ("HS压缩机制冷剂排放温度", "典型水平高于同为低负载主群的类别3、5；与类别5的较高温部分重叠。"),
            ("冷凝器制冷剂压力", "主要分布远离正常区间，与类别5明显重叠。"),
        ],
        "3": [
            ("load_mean", "接近零。"),
            ("HS压缩机制冷剂排放温度", "各类中位数中最低，主要分布低于正常区间，类内跨度仍较大。"),
            ("冷冻水出水温度", "各类中位数中最高，主要分布明显高于正常区间。"),
        ],
        "4": [
            ("load_mean", "典型水平低于正常类和类别1，仍明显区别于近零负载主群。"),
            ("load_imbalance", "各类中位数中最大，分布向较大差值延伸；与正常类仍有重叠。"),
            ("HS压缩机制冷剂排放温度", "主要分布高于正常区间，与类别1明显重叠。"),
        ],
        "5": [
            ("load_mean", "主群接近零，P75为3.14；同时存在较高负载尾部，不能用中位数概括全类。"),
            ("HS压缩机制冷剂排放温度", "类内分布较宽，典型水平介于类别3与类别2之间，与正常类重叠。"),
            ("冷凝器制冷剂压力", "主要分布低于正常区间，与类别2明显重叠，并有向较大数值延伸的尾部。"),
        ],
    }
    data = json.loads((ANALYSIS / "统计_304.json").read_text(encoding="utf-8"))
    levels = json.loads((ANALYSIS / "相对高低_304.json").read_text(encoding="utf-8"))
    assert data["sha256"] == levels["sha256"]
    assert hashlib.sha256((ROOT / data["source"]).read_bytes()).hexdigest() == data["sha256"]
    classes = data["classes"]
    assert set(selections) == set(classes)
    rows = []
    audit = {"source": data["source"], "sha256": data["sha256"], "group": "label_id_clean",
             "selection_method": "Manual visual inspection of all 23 class distributions (P10, P25, median, P75, P90).",
             "reference_class": "304 label_id_clean=0", "level_definition": levels["level_rules"], "classes": {}}
    for label, items in selections.items():
        assert 1 <= len(items) <= 3
        assert len({feature for feature, _ in items}) == len(items)
        row = [f"{label}：{classes[label]['name']}"]
        audit["classes"][label] = []
        for feature, observation in items:
            stats = classes[label]["statistics"][feature]
            level = levels["variables"][feature]["classes"][label]["level"]
            row.append(f"**{feature}**：{level}；中位数{stats['median']:.2f}，P10–P90为{stats['p10']:.2f}–{stats['p90']:.2f}。{observation}")
            audit["classes"][label].append({"feature": feature, "level": level, **stats, "observation": observation})
        row.extend(["—"] * (4 - len(row)))
        rows.append(row)
    table = [["类别（label_id_clean）", "明显证据变量1", "明显证据变量2", "明显证据变量3"], ["---"] * 4] + rows
    output = OUT / "直观变量证据_304.md"
    output.write_text("\n".join("| " + " | ".join(row) + " |" for row in table) + "\n", encoding="utf-8")
    (ANALYSIS / "直观变量证据_304.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    saved = output.read_text(encoding="utf-8").splitlines()
    assert len(saved) == len(classes) + 2
    assert all(len(line.split("|")) == 6 for line in saved)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["statistics", "plot", "report"])
    args = parser.parse_args()
    if args.action == "statistics":
        prepare_statistics()
    elif args.action == "plot":
        plot_distributions()
    elif args.action == "report":
        write_report()
