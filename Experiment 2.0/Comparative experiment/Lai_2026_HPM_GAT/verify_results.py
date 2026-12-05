"""Audit both complete GSHP predictions and generate a report from saved outputs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "Ji_2026_PIA_ECA_ResNet" / "gshp_data"


def audit(source, target, seed=42):
    run = HERE / "runs" / f"{source}to{target}_s{seed}_b1024"
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    history = json.loads((run / "history.json").read_text(encoding="utf-8"))
    assert [r["epoch"] for r in history] == list(range(1, 51))
    assert metrics["best_source_val_macro_f1"] == max(r["val_macro_f1"] for r in history)
    target_rows = pd.read_csv(run / "target_predictions.csv")
    with np.load(CACHE / target / "test.npz") as test:
        endpoint = test["endpoint"]
        truth = test["label"]
    assert np.array_equal(target_rows.endpoint, endpoint)
    assert len(np.unique(endpoint)) == len(endpoint) == metrics["samples"]
    cm = np.zeros((6, 6), dtype=int)
    np.add.at(cm, (truth, target_rows.prediction), 1)
    np.testing.assert_array_equal(cm, metrics["confusion"])
    hits = cm.diagonal()
    metrics_check = {
        "accuracy": hits.sum() / cm.sum(),
        "macro_precision": (hits / cm.sum(0).clip(min=1)).mean(),
        "macro_recall": (hits / cm.sum(1).clip(min=1)).mean(),
        "macro_f1": (2 * hits / (cm.sum(0) + cm.sum(1)).clip(min=1)).mean(),
        "normal_far": cm[0, 1:].sum() / cm[0].sum(),
        "missed_fault_rate": cm[1:, 0].sum() / cm[1:].sum(),
    }
    for key, value in metrics_check.items():
        np.testing.assert_allclose(metrics[key], value)
    with np.load(run / "target_interpretation.npz") as saved:
        np.testing.assert_array_equal(saved["endpoint"], endpoint)
        adjacency = saved["adjacency"]
        attention = saved["attention"]
        assert adjacency.shape == attention.shape == (len(endpoint), 4, 4)
        np.testing.assert_allclose(adjacency.transpose(0, 2, 1), adjacency)
        assert ((adjacency > 0).sum(-1) <= 3).all()
        assert (attention[adjacency == 0] == 0).all()
        for field in ["attention", "node_class_probability", "node_contribution"]:
            np.testing.assert_allclose(saved[field].sum(-1), 1, atol=1e-5)
        assert saved["gate_offset"].shape == (len(endpoint), 12)
        assert np.isfinite(saved["gate_offset"]).all()
    return metrics, np.argmax([r["val_macro_f1"] for r in history]) + 1


if __name__ == "__main__":
    rows = []
    for src, tgt in [("303", "304"), ("304", "303")]:
        result, epoch = audit(src, tgt)
        row = [f"{src} → {tgt}", result["train_windows"], result["val_windows"], result["samples"],
               epoch, *(f"{100 * result[key]:.2f}" for key in ["accuracy", "macro_precision",
                     "macro_recall", "macro_f1", "normal_far", "missed_fault_rate"])]
        rows.append("| " + " | ".join(map(str, row)) + " |")
    lines = [
        "# Lai HPM-GAT 地源热泵适配实测",
        "",
        "两个迁移方向各含一次独立的种子 42 实验，均训练 50 轮。最优轮次仅由源机组验证集 Macro-F1 确定。指标以百分数表示。",
        "",
        "| 源 → 目标 | 源训练数 | 源验证数 | 目标测试数 | 最优轮次 | 准确率 | Macro-Precision | Macro-Recall | Macro-F1 | 正常误报率 | 故障漏检率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *rows,
        "",
        "正常误报率为正常窗口被判为任一故障的比例。故障漏检率为故障窗口被判为正常的比例。故障类别间的误判计入六类准确率和 Macro-F1。",
        "",
        "已用逐窗预测和留出测试标签独立复算上述指标，核对全部端点及解释文件中的图对称性、邻居数、注意力归一化和门控记录。原 VRF 实验室数据保密。这里的数值来自四部件 GSHP 适配，传感器与物理约束见 [README](README.md)。",
    ]
    (HERE / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for row in rows:
        print(row)
