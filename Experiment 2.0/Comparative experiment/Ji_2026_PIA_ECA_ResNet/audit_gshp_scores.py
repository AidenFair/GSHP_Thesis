"""Recount the final two transfer tasks using the released predictions and original split."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "Output" / "figure1_he"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def recount(direction):
    source, target = direction.split("to")
    run = OUTPUT / "seed_0" / direction
    predictions = pd.read_csv(run / "predictions.csv")
    with np.load(HERE / "gshp_data" / target / "test.npz") as test:
        truth = test["label"]
        np.testing.assert_array_equal(test["endpoint"], predictions.endpoint)
    assert predictions.endpoint.is_unique and len(predictions) == len(truth)
    flags = predictions.stage2_ran.to_numpy()
    threshold = read(run / "thresholds.json")
    np.testing.assert_array_equal(flags, predictions.abnormal_probability.to_numpy(np.float32) > threshold["t_low"])
    assert (predictions.prediction[~flags] == 0).all()
    assert np.array_equal(flags, predictions.fault_confidence.notna())
    confusion = np.zeros((6, 6), dtype=int)
    np.add.at(confusion, (truth, predictions.prediction), 1)
    diag, by_true, by_pred = confusion.diagonal(), confusion.sum(1), confusion.sum(0)
    assert np.all(by_true > 0)
    metrics = {
        "accuracy": diag.sum() / confusion.sum(),
        "macro_precision": (diag / by_pred.clip(min=1)).mean(),
        "macro_recall": (diag / by_true).mean(),
        "macro_f1": (2 * diag / (by_true + by_pred)).mean(),
        "normal_far": 1 - diag[0] / by_true[0],
        "missed_fault_rate": confusion[1:, 0].sum() / by_true[1:].sum(),
    }
    official = read(run / "metrics.json")
    np.testing.assert_array_equal(confusion, official["confusion"])
    for name, measure in metrics.items():
        np.testing.assert_allclose(measure, official[name], atol=1e-12)
    check = read(run / "verification.json")
    assert check["replay_matches"] and check["routing"]["stage2_rows"] == flags.sum()
    frozen = read(OUTPUT / "protocol_freeze.json")["sha256"]
    for file in ("model.py", "train.py", "routed_inference.py", "gshp_protocol.py"):
        assert frozen[file] == check["sha256"][file]
    epochs = []
    for stage in (1, 2):
        history = read(run / f"stage{stage}_history.json")
        assert [x["epoch"] for x in history] == list(range(1, 31))
        epochs.append(max(history, key=lambda x: x["val_balanced_accuracy"])["epoch"])
    return dict(source=source, target=target, windows=len(truth),
                stage2_forward_windows=int(flags.sum()), stage2_bypassed=int((~flags).sum()),
                best_epoch_stage1_stage2=epochs, metrics=metrics, confusion=confusion.tolist(),
                independent_recount_matches=True, frozen_program_matches=True)


if __name__ == "__main__":
    report = [recount(d) for d in ("303to304", "304to303")]
    (OUTPUT / "gshp_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# Ji 等方法的地源热泵跨机组实验",
        "",
        "四阶段 ECA 核宽为 3、5、5、7。每个方向使用种子 0 从头训练两个分类器，各训练 30 轮，仅依据源机组验证集选模和确定阈值。测点按照源训练数据做标准化。指标以百分数表示。",
        "",
        "| 方向 | 目标测试窗口 | 准确率 | Macro-Precision | Macro-Recall | Macro-F1 | 正常误报率 | 故障漏检率 | 一级 / 二级最佳轮次 | 进入二级 | 提前返回 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report:
        values = [f"{row['source']} → {row['target']}", f"{row['windows']:,}"]
        values.extend(f"{100 * n:.2f}" for n in row["metrics"].values())
        values += [" / ".join(map(str, row["best_epoch_stage1_stage2"])),
                   f"{row['stage2_forward_windows']:,}", f"{row['stage2_bypassed']:,}"]
        lines.append("| " + " | ".join(values) + " |")
        print(row["source"], row["target"], row["metrics"])
    lines += ["", "已回放四份最优权重，核验所有测试窗口的最终类别和进入第二阶段的实际数量，并检查核心程序 SHA-256 与冻结记录一致。再按留出测试标签独立计算六类混淆矩阵及以上指标。",
              "", "正常误报率为正常样本被判为任一故障的比例，故障漏检率为故障样本被判为正常的比例。错分为其他故障的样本也计入多类准确率和 Macro-F1。数据及采样适配详见 [方法说明](../../README.md)。"]
    (OUTPUT / "GSHP_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
