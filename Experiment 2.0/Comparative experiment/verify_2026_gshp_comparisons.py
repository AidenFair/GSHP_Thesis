"""Recompute four published-in-this-directory GSHP runs from their endpoint predictions."""
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
JI = ROOT / "Ji_2026_PIA_ECA_ResNet"
LAI = ROOT / "Lai_2026_HPM_GAT"


def verify(path, labels):
    cm = np.zeros((6, 6), dtype=np.int64)
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            endpoint, prediction = int(row["endpoint"]), int(row["prediction"])
            if endpoint in seen or not 0 <= prediction < 6:
                raise ValueError(f"Invalid entry for {endpoint} in {path}")
            cm[labels[endpoint], prediction] += 1
            seen.add(endpoint)
    if seen != labels.keys():
        raise ValueError(f"Incomplete endpoint coverage in {path}")
    true_count, predicted_count = cm.sum(axis=1), cm.sum(axis=0)
    correct = cm.diagonal()
    metrics = dict(
        accuracy=correct.sum() / cm.sum(),
        macro_precision=(correct / predicted_count.clip(min=1)).mean(),
        macro_recall=(correct / true_count).mean(),
        macro_f1=(2 * correct / (true_count + predicted_count)).mean(),
        normal_far=cm[0, 1:].sum() / true_count[0],
        missed_fault_rate=cm[1:, 0].sum() / true_count[1:].sum(),
    )
    saved = json.loads(path.with_name("metrics.json").read_text(encoding="utf8"))
    if not np.array_equal(cm, saved["confusion"]) or any(
        not np.isclose(value, saved[key], rtol=0, atol=1e-12) for key, value in metrics.items()
    ):
        raise ValueError(f"Metric discrepancy for {path}")
    return dict(samples=int(cm.sum()), normal=int(true_count[0]), false_alarms=int(cm[0, 1:].sum()),
                missed_faults=int(cm[1:, 0].sum()), **metrics)


def main():
    results = []
    for direction in ("303to304", "304to303"):
        source, target = direction.split("to")
        with np.load(JI / "gshp_data" / target / "test.npz") as held:
            labels = dict(zip(held["endpoint"].tolist(), held["label"].tolist()))
            assert len(labels) == len(held["endpoint"])
        paths = [
            ("Ji PIA-ECA-ResNet", 0, JI / "Output" / "figure1_he" / "seed_0" / direction / "predictions.csv"),
            ("Lai HPM-GAT", 42, LAI / "runs" / f"{direction}_s42_b1024" / "target_predictions.csv"),
        ]
        for method, seed, path in paths:
            row = dict(method=method, source=source, target=target, seed=seed, **verify(path, labels))
            results.append(row)
    with (ROOT / "2026_GSHP_comparison_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
