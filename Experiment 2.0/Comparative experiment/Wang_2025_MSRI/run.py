"""Wang et al. (2025), Fig. 1, evaluated on the existing GSHP endpoint splits."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "Ji_2026_PIA_ECA_ResNet" / "gshp_data"
METHODS = ["MI", "IG", "GR", "GI_reciprocal", "chi_squared", "Relief_F"]
SSRI_THRESHOLD, MSRI_THRESHOLD = 0.2, 0.3


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
                    encoding="utf-8")
    temp.replace(path)


def library(unit, endpoints):
    values = np.load(CACHE / unit / "features.npy", mmap_mode="r")[endpoints].astype(np.float64)
    evaporation_temperature = values[:, 4] - values[:, 15]
    entering = values[:, 6] - evaporation_temperature
    leaving = values[:, 7] - evaporation_temperature
    # Positive driving temperature at both ends is required for the evaporating duty.
    valid = (entering > 0) & (leaving > 0)
    equal = valid & np.isclose(entering, leaving, rtol=1e-9, atol=1e-12)
    different = valid & ~equal
    lmtd = np.full(len(values), np.nan)
    lmtd[equal] = (entering[equal] + leaving[equal]) / 2
    lmtd[different] = (entering[different] - leaving[different]) / (
        np.log(entering[different]) - np.log(leaving[different]))
    return np.column_stack([values, leaving, lmtd])


def entropy(probabilities):
    nonzero = probabilities[probabilities > 0]
    return -np.sum(nonzero * np.log2(nonzero))


def table(left, right):
    n_right = int(right.max()) + 1
    n_left = int(left.max()) + 1
    return np.bincount(left.astype(np.int64) * n_right + right,
                       minlength=n_left * n_right).reshape(n_left, n_right)


def information(counts):
    prob = counts / counts.sum()
    expected = prob.sum(axis=0)[None, :] * prob.sum(axis=1)[:, None]
    used = prob > 0
    return np.sum(prob[used] * np.log2(prob[used] / expected[used]))


def quantiles(values):
    columns, edges = [], []
    for col in values.T:
        cuts = np.unique(np.quantile(col, np.arange(1, 16) / 16))
        if np.unique(col).size <= 16:
            unique = np.unique(col)
            cuts = (unique[1:] + unique[:-1]) / 2
        else:
            cuts = cuts[(cuts > col.min()) & (cuts < col.max())]
        columns.append(np.searchsorted(cuts, col, side="right"))
        edges.append(cuts.tolist())
    return np.stack(columns, axis=1).astype(np.uint8), edges


def relief_f(values, labels, seed, reference_count=4096, k=10):
    """Sample reference instances as in Relief-F. Every source instance is a neighbour candidate."""
    scale = np.ptp(values, axis=0)
    unit = (values - np.min(values, axis=0)) / np.where(scale == 0, 1, scale)
    indices = np.random.default_rng(seed).choice(len(unit), min(reference_count, len(unit)), replace=False)
    priors = np.bincount(labels) / len(labels)
    queries = unit[indices]
    scores = np.zeros(values.shape[1])
    for label, prior in enumerate(priors):
        pool = np.flatnonzero(labels == label)
        tree = cKDTree(unit[pool])
        for start in range(0, len(indices), 256):
            ix = indices[start:start+256]
            q = queries[start:start+256]
            _, local = tree.query(q, k=k + 1, p=1, workers=3)
            neighbours = pool[local]
            # Remove the reference by its row ID, even when duplicates tie at distance zero.
            masks = (neighbours != ix[:, None])
            take = masks & (np.cumsum(masks, axis=1) <= k)
            near = neighbours[take].reshape(-1, k)
            diff = np.abs(q[:, None, :] - unit[near]).mean(axis=1)
            weights = np.where(labels[ix] == label, -1., prior / (1. - priors[labels[ix]]))
            scores += (diff * weights[:, None]).sum(axis=0)
    return scores / len(indices)


def prune(ranking, redundancy, threshold):
    selected = []
    for feature in ranking:
        if all(redundancy[feature, old] <= threshold for old in selected):
            selected.append(int(feature))
    return selected


def select(values, labels, seed):
    binned, edges = quantiles(values)
    n = values.shape[1]
    raw = np.zeros((n, 6))
    redundancy = np.zeros((n, n))
    for i, feature in enumerate(binned.T):
        counts = table(feature, labels)
        prob = counts / counts.sum()
        freq = prob.sum(axis=1)
        live = freq > 0
        conditional = prob[live] / freq[live, None]
        marg = prob.sum(axis=0)
        ig = entropy(marg) - sum(weight * entropy(row) for weight, row in zip(freq[live], conditional))
        gini = sum(freq[live] * (1 - np.sum(conditional**2, axis=1)))
        expected = counts.sum(axis=1)[:, None] * marg[None, :]
        used = expected > 0
        raw[i, :5] = [information(counts), ig, ig / max(entropy(freq), 1e-12),
                      1 / max(gini, 1e-12), np.sum((counts[used] - expected[used])**2 / expected[used])]
        for j in range(i):
            redundancy[i, j] = redundancy[j, i] = information(table(feature, binned[:, j]))
    raw[:, 5] = relief_f(values, labels, seed)
    span = np.ptp(raw, axis=0)
    scores = (raw - raw.min(axis=0)) / np.where(span > 0, span, 1)
    if not np.allclose(scores[:, 0], scores[:, 1], atol=1e-10):
        raise AssertionError("Empirical MI and IG differ")
    masks = np.zeros_like(scores, dtype=bool)
    variable = np.flatnonzero(np.ptp(values, axis=0) > 0)
    for j in range(6):
        order = variable[np.argsort(-scores[variable, j], kind="stable")]
        kept = prune(order, redundancy, SSRI_THRESHOLD)
        masks[kept, j] = True
    times = masks.sum(axis=1)
    composite = (scores * masks).sum(axis=1) * (times / 6)
    union = np.flatnonzero(times > 0)
    order = union[np.argsort(-composite[union], kind="stable")]
    selected = prune(order, redundancy, MSRI_THRESHOLD)
    return selected, dict(quantile_edges=edges, raw=raw.tolist(), normalized=scores.tolist(),
                          ssri_retained=masks.tolist(), times=times.tolist(), composite=composite.tolist(),
                          redundancy_bits=redundancy.tolist(), ssri_threshold=SSRI_THRESHOLD,
                          msri_threshold=MSRI_THRESHOLD, methods=METHODS)


def metrics(truth, predictions):
    cm = confusion_matrix(truth, predictions, labels=range(6))
    prec, rec, f1, _ = precision_recall_fscore_support(truth, predictions, labels=range(6),
                                                       average="macro", zero_division=0)
    return dict(samples=int(cm.sum()), accuracy=cm.trace()/cm.sum(), macro_precision=prec, macro_recall=rec,
                macro_f1=f1, normal_far=cm[0, 1:].sum()/cm[0].sum(),
                missed_fault_rate=cm[1:, 0].sum()/cm[1:].sum(), confusion=cm.tolist())


def run(source, seed):
    target = "304" if source == "303" else "303"
    out = HERE / "Output" / f"seed_{seed}" / f"{source}to{target}"
    out.mkdir(exist_ok=True, parents=True)
    names = json.loads((CACHE / "protocol.json").read_text(encoding="utf-8"))["features"]
    names += ["evaporator_approach", "evaporator_LMTD"]
    with np.load(CACHE / source / "train.npz") as part:
        train_ep, ytrain = part["endpoint"], part["label"]
    train = library(source, train_ep)
    medians = np.nanmedian(train, axis=0)
    missing = {"source_train": np.isnan(train).sum(axis=0).tolist()}
    train = np.where(np.isnan(train), medians, train)
    if not np.isfinite(train).all():
        raise ValueError("Source library contains unusable inputs")
    print(f"{source} feature ranking on {len(train)} training examples", flush=True)
    selected, details = select(train, ytrain, seed)
    write_json(out / "feature_selection.json", dict(names=names, medians=medians.tolist(),
               selected=selected, selected_features=[names[i] for i in selected], **details))
    print(f"{source} selected {selected}; fitting random forest", flush=True)
    rf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)
    rf.fit(train[:, selected], ytrain)
    artifact = dict(model=rf, medians=medians, selected=selected, feature_names=names)
    joblib.dump(artifact, out / "model.joblib", compress=2)
    with np.load(CACHE / source / "val.npz") as part:
        val = library(source, part["endpoint"])
        missing["source_val"] = np.isnan(val).sum(axis=0).tolist()
        pred = rf.predict(np.where(np.isnan(val), medians, val)[:, selected])
        val_scores = metrics(part["label"], pred)
    with np.load(CACHE / target / "test.npz") as part:
        endpoint = part["endpoint"]  # Target labels are accessed only after predictions are written.
    test = library(target, endpoint)
    missing["target_test"] = np.isnan(test).sum(axis=0).tolist()
    pred = rf.predict(np.where(np.isnan(test), medians, test)[:, selected])
    predictions = out / "predictions.csv"
    pd.DataFrame(dict(endpoint=endpoint, prediction=pred)).to_csv(predictions, index=False)
    with np.load(CACHE / target / "test.npz") as part:
        assert np.array_equal(endpoint, part["endpoint"])
        test_scores = metrics(part["label"], pred)
    report = dict(direction=f"{source}to{target}", seed=seed, source_fit_samples=len(train),
                  source_validation=val_scores, target_test=test_scores, features=names,
                  missing_by_partition=missing, selected_features=[names[i] for i in selected],
                  predictions_sha256=hashlib.sha256(predictions.read_bytes()).hexdigest())
    write_json(out / "metrics.json", report)
    print(f"{source}to{target} {test_scores}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["303", "304", "both"], default="both")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    for unit in ("303", "304") if args.source == "both" else [args.source]:
        run(unit, args.seed)
