"""Replay saved models, re-check Fig. 1 selections and independently score every test class."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from run import CACHE, HERE, library, write_json


def replay(source, target, seed):
    out = HERE / "Output" / f"seed_{seed}" / f"{source}to{target}"
    selection = json.loads((out / "feature_selection.json").read_text(encoding="utf8"))
    report = json.loads((out / "metrics.json").read_text(encoding="utf8"))
    matrix = np.asarray(selection["redundancy_bits"])
    masks = np.asarray(selection["ssri_retained"], dtype=bool)
    norm = np.asarray(selection["normalized"])
    composite = (masks * norm).sum(axis=1) * masks.sum(axis=1) / 6
    assert np.allclose(composite, selection["composite"])
    for keep in masks.T:
        sub = matrix[np.ix_(keep, keep)]
        assert (sub <= selection["ssri_threshold"]).all()
    selected = selection["selected"]
    assert (matrix[np.ix_(selected, selected)] <= selection["msri_threshold"]).all()

    with np.load(CACHE / target / "test.npz") as part:
        endpoints, truth = part["endpoint"], part["label"]
    n_expected = {"303": 43778, "304": 44900}[target]
    assert len(endpoints) == len(set(endpoints)) == n_expected
    predicted = pd.read_csv(out / "predictions.csv")
    assert predicted.endpoint.is_unique and np.array_equal(predicted.endpoint, endpoints)
    pred = predicted.prediction.to_numpy()
    assert set(pred).issubset(range(6))
    artifact = joblib.load(out / "model.joblib")
    raw = library(target, endpoints)
    x = np.where(np.isnan(raw), artifact["medians"], raw)
    assert np.array_equal(pred, artifact["model"].predict(x[:, artifact["selected"]]))
    cm = np.bincount(6 * truth + pred, minlength=36).reshape(6, 6)
    diag = cm.diagonal()
    actual = cm.sum(axis=1)
    positive = cm.sum(axis=0)
    score = {
        "accuracy": diag.sum() / cm.sum(),
        "macro_precision": np.divide(diag, positive, out=np.zeros(6), where=positive>0).mean(),
        "macro_recall": (diag/actual).mean(),
        "macro_f1": (2*diag/(actual+positive)).mean(),
        "normal_far": (actual[0]-diag[0]) / actual[0],
        "missed_fault_rate": (positive[0]-diag[0]) / actual[1:].sum()
    }
    assert np.array_equal(cm, report["target_test"]["confusion"])
    assert all(np.isclose(val, report["target_test"][key]) for key, val in score.items())
    files = [out / "model.joblib", out / "predictions.csv", out / "feature_selection.json",
             CACHE / source / "train.npz", CACHE / source / "val.npz", CACHE / target / "test.npz",
             HERE / "run.py", *sorted((HERE / "sources").glob("*.pdf"))]
    hashes = {str(p.relative_to(HERE.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    return report, dict(test_rows=len(truth), model_replay_matches=True, scores_verified=score, hashes=hashes)


def check(source, target):
    report, audit = replay(source, target, 0)
    write_json(HERE / "Output" / "seed_0" / f"{source}to{target}" / "audit.json", audit)
    return report


if __name__ == "__main__":
    rows = []
    for source, target in [("303", "304"), ("304", "303")]:
        r = check(source, target)
        rows.append(dict(direction=r["direction"], seed=r["seed"],
                         **{k:v for k,v in r["target_test"].items() if k != "confusion"}))
    pd.DataFrame(rows).to_csv(HERE / "Output" / "summary.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
