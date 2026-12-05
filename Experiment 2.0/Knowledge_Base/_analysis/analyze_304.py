"""Classify 304 class medians against its own normal range, as for 303."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Knowledge_Base"
SRC = ROOT / "Data/304_修正版/热泵304数据_修正版_噪声.csv"
EXPECTED_SHA256 = "71b89b673ff5e4894dab62d825710e071ab18149f01933c4be3563f322f1198f"


def main():
    template = json.loads((OUT / "_analysis/相对高低_303.json").read_text(encoding="utf-8"))
    features = list(template["variables"])
    fraction = template["severity_fraction"]
    assert fraction == 0.2
    digest = hashlib.sha256(SRC.read_bytes()).hexdigest()
    assert digest == EXPECTED_SHA256, "Source changed; review before regenerating."
    frame = pd.read_csv(SRC, encoding="utf-8-sig", usecols=features + ["label_id_clean", "label_clean"])
    assert len(frame) == 235919
    assert frame.notna().all().all()
    assert np.isfinite(frame[features].to_numpy()).all()
    assert frame["label_id_clean"].eq(frame["label_id_clean"].astype(int)).all()
    groups = frame.groupby("label_id_clean", sort=True)
    assert groups["label_clean"].nunique().eq(1).all()
    classes = {str(int(k)): {"name": str(g["label_clean"].iloc[0]), "n": len(g)} for k, g in groups}
    assert classes["0"]["name"] == "正常"
    normal = frame.loc[frame["label_id_clean"].eq(0), features]
    bounds = normal.quantile([0.1, 0.9])
    medians = groups[features].median()
    zero_boundaries = [v for v in features if (bounds[v] == 0).any()]
    assert not zero_boundaries, f"Review zero reference boundaries: {zero_boundaries}"
    result = {
        "source": str(SRC.relative_to(ROOT)),
        "sha256": digest,
        "n": len(frame),
        "group": "label_id_clean",
        "reference_class": 0,
        "reference_interval": template["reference_interval"],
        "class_representative": template["class_representative"],
        "classes": classes,
        "variables": {},
        "severity_fraction": fraction,
        "severity_basis": template["severity_basis"],
        "level_rules": template["level_rules"],
        "zero_boundary_check": "All 23 normal lower and upper boundaries are nonzero; no zero fallback used.",
        "scope": template["scope"],
    }
    rows = []
    for feature in features:
        lower, upper = map(float, bounds[feature])
        very_low = lower - fraction * abs(lower)
        very_high = upper + fraction * abs(upper)
        assert very_low < lower <= upper < very_high
        values = {}
        row = [feature]
        for label in classes:
            median = float(medians.loc[int(label), feature])
            if median < very_low:
                level = "很低"
            elif median < lower:
                level = "低"
            elif median <= upper:
                level = "正常范围内"
            elif median <= very_high:
                level = "高"
            else:
                level = "很高"
            values[label] = {"median": median, "level": level}
            row.append(level)
        assert values["0"]["level"] == "正常范围内"
        result["variables"][feature] = {
            "normal_p10": lower,
            "normal_p90": upper,
            "classes": values,
            "very_low_threshold": very_low,
            "very_high_threshold": very_high,
        }
        rows.append(row)
    headers = ["变量"] + [f"{k}：{v['name']}" for k, v in classes.items()]
    table = [headers, ["---"] * len(headers)] + rows
    markdown = "\n".join("| " + " | ".join(row) + " |" for row in table) + "\n"
    output = OUT / "数据特征_304.md"
    output.write_text(markdown, encoding="utf-8")
    (OUT / "_analysis/相对高低_304.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    saved = output.read_text(encoding="utf-8").splitlines()
    assert len(saved) == len(features) + 2
    assert all(len(line.split("|")) == len(headers) + 2 for line in saved)
    counts = Counter(level for row in rows for level in row[1:])
    assert sum(counts.values()) == len(features) * len(classes)
    print(json.dumps({"output": str(output), "n": len(frame), "classes": classes,
                      "features": len(features), "levels": counts}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
