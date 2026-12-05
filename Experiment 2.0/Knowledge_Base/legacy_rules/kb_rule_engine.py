# -*- coding: utf-8 -*-
"""
Expert-rule engine for GSHP process-corrected KB (v2).
Usage:
  from kb_rule_engine import load_kb, predict_row, predict_dataframe
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

KB_PATH = Path(__file__).resolve().parent / "gshp_fault_kb.json"

ID2NAME = {
    0: "正常",
    1: "导流叶片限位开关未关闭",
    2: "低压级油泵未运行",
    3: "高压级电机电流高",
    4: "排气压力高",
    5: "旁路压差高",
    7: "中冷凝压力运行",
}


def load_kb(path: Optional[Path] = None) -> dict:
    path = path or KB_PATH
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _get_field(row: Dict[str, Any], field: str) -> float:
    if field.startswith("abs(") and "-" in field:
        inner = field[4:-1]
        a, b = [x.strip() for x in inner.split("-", 1)]
        return abs(float(row[a]) - float(row[b]))
    return float(row[field])


def _eval_cond(row: Dict[str, Any], cond: dict) -> bool:
    v = _get_field(row, cond["field"])
    op = cond["op"]
    val = cond["value"]
    if op == "<=":
        return v <= val
    if op == ">=":
        return v >= val
    if op == "<":
        return v < val
    if op == ">":
        return v > val
    if op == "==":
        return v == val
    if op == "between":
        lo, hi = val
        return lo <= v <= hi
    raise ValueError(f"unknown op {op}")


def _match_rule(row: Dict[str, Any], rule: dict) -> bool:
    if "all" in rule:
        return all(_eval_cond(row, c) for c in rule["all"])
    if "any_groups" in rule:
        for group in rule["any_groups"]:
            if all(_eval_cond(row, c) for c in group):
                return True
        return False
    return False


def predict_row(
    row: Dict[str, Any],
    kb: Optional[dict] = None,
    unit: Optional[str] = None,
) -> Tuple[int, str, float, str]:
    """Returns: (label_id, label_name, confidence, rule_id)."""
    kb = kb or load_kb()
    unit = unit or str(row.get("unit_id") or row.get("unit") or "")
    rules = sorted(kb["expert_rules"], key=lambda r: r["priority"])
    for rule in rules:
        ru = rule.get("unit")
        if ru and unit and str(ru) != str(unit):
            continue
        # unit-specific rules without unit context: skip to avoid wrong branch
        if ru and not unit:
            continue
        if _match_rule(row, rule):
            lid = int(rule["target_label_id"])
            return lid, ID2NAME[lid], float(rule.get("confidence", 0.7)), rule["id"]
    return 5, ID2NAME[5], 0.4, "DEFAULT_BYPASS"


def predict_dataframe(df: pd.DataFrame, kb: Optional[dict] = None, unit_col: str = "unit_id") -> pd.DataFrame:
    kb = kb or load_kb()
    out = []
    for _, r in df.iterrows():
        d = r.to_dict()
        unit = str(d.get(unit_col, "")) if unit_col in d else None
        lid, name, conf, rid = predict_row(d, kb, unit=unit)
        out.append({"rule_label_id": lid, "rule_label": name, "rule_confidence": conf, "rule_id": rid})
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(out)], axis=1)


def class_card(label_id: int, kb: Optional[dict] = None) -> dict:
    kb = kb or load_kb()
    for c in kb["classes"]:
        if c["label_id"] == label_id:
            return c
    raise KeyError(label_id)


def confusion_advice(label_a: int, label_b: int, kb: Optional[dict] = None) -> Optional[dict]:
    kb = kb or load_kb()
    for p in kb["confusion_pairs"]:
        if {p["a"], p["b"]} == {label_a, label_b}:
            return p
    return None


def agent_tools_schema() -> List[dict]:
    """JSON-serializable tool list for LLM Agent function-calling."""
    return [
        {
            "name": "rule_predict",
            "description": "用专家规则对单行过程测点预测工况标签",
            "parameters": {"row": "dict of process measurements", "unit": "303 or 304"},
        },
        {
            "name": "class_card",
            "description": "返回类别语义、指纹、易混类与运维建议",
            "parameters": {"label_id": "int"},
        },
        {
            "name": "confusion_advice",
            "description": "返回两个类别的区分建议",
            "parameters": {"label_a": "int", "label_b": "int"},
        },
        {
            "name": "list_priority_rules",
            "description": "返回按优先级排序的专家规则列表",
            "parameters": {},
        },
    ]


if __name__ == "__main__":
    kb = load_kb()
    demos = [
        ({"平均低级电机负载": 63, "平均高级电机负载": 70, "冷凝器制冷剂压力": 195,
          "蒸发器制冷剂压力": 57, "HS压缩机制冷剂排放温度": 72, "冷冻水出水温度": 10}, "303"),
        ({"平均低级电机负载": 87, "平均高级电机负载": 88, "冷凝器制冷剂压力": 170,
          "蒸发器制冷剂压力": 48, "HS压缩机制冷剂排放温度": 48, "冷冻水出水温度": 8}, "304"),
        ({"平均低级电机负载": 0, "平均高级电机负载": 0, "冷凝器制冷剂压力": 83,
          "蒸发器制冷剂压力": 83, "HS压缩机制冷剂排放温度": 21, "冷冻水出水温度": 20}, "303"),
    ]
    for row, unit in demos:
        # print(unit, predict_row(row, kb, unit=unit))
        print(predict_row(row, kb, unit))
    # print("classes", len(kb["classes"]), "rules", len(kb["expert_rules"]))
