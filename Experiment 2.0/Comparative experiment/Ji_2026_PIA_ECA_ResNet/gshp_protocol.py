"""Prepare the existing six-class GSHP split, and evaluate predictions by endpoint.

Stores rows and endpoints separately. The raw inputs retain their engineering units.
Apply model-specific transformations fitted on source training rows in the model code.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def prepare(cache):
    cache.mkdir(parents=True, exist_ok=True)
    inventory = {}
    original_hashes = json.loads((common.REQUESTS.parent / "protocol.json").read_text(encoding="utf-8-sig"))["data"]
    for unit in ("303", "304"):
        frame = common.load_frame(unit)
        csv_hash = common.sha256(common.resolve_csv(unit))
        if original_hashes[unit] != csv_hash:
            raise ValueError(f"Input checksum differs from the reference for unit {unit}")
        mask, train_pool, test = common.checked_split(unit, frame)
        labels = frame.label_id_clean.to_numpy(np.int64)
        shared = np.isin(labels, common.CLASSES)
        validation_mask = np.zeros(len(frame), dtype=bool)
        for label in common.CLASSES:
            rows = np.flatnonzero(mask & (labels == label))
            n_validate = max(common.WINDOW, int(len(rows) * 0.1))
            validation_mask[rows[-n_validate:]] = True
        train = common.inside(train_pool, mask & shared & ~validation_mask)
        val = common.inside(train_pool, validation_mask)
        test = common.inside(test, ~mask & shared)
        if len(test) != {"303": 43778, "304": 44900}[unit]:
            raise ValueError(f"Unexpected full holdout for {unit}")
        sets = dict(train=train, val=val, test=test)
        raw_masks = [common.covered_rows(ep, len(frame)) for ep in sets.values()]
        if np.any(np.sum(raw_masks, axis=0) > 1):
            raise ValueError("A raw row is shared between partitions")
        for key, ep in sets.items():
            if len(set(ep)) != len(ep) or set(labels[ep]) != set(common.CLASSES):
                raise ValueError(f"Duplicate endpoints or missing classes in {unit} {key}")
        directory = cache / unit
        directory.mkdir(exist_ok=True)
        np.save(directory / "features.npy", frame[common.CORE].to_numpy(dtype=np.float32))
        for key, ep in sets.items():
            np.savez(directory / f"{key}.npz", endpoint=ep, label=labels[ep],
                     original_row=frame.original_row_id.to_numpy()[ep])
        inventory[unit] = dict(csv_sha256=csv_hash,
                               split_sha256=common.sha256(common.SPLITS / f"split_{unit}.npz"),
                               counts={key: np.bincount(labels[ep], minlength=6) for key, ep in sets.items()})
    common.save_json(cache / "protocol.json", dict(window=common.WINDOW, features=common.CORE,
                     class_ids=common.CLASSES, normal_class=0, overlaps=0, units=inventory))


def evaluate(cache, target, predictions):
    """The prediction file must contain exactly one integer class per test endpoint."""
    submitted = pd.read_csv(predictions)
    with np.load(cache / target / "test.npz") as held:
        truth = pd.DataFrame({"endpoint": held["endpoint"], "truth": held["label"]})
    if len(submitted) != len(truth) or set(submitted.endpoint) != set(truth.endpoint):
        raise ValueError("Predictions must cover every test endpoint exactly once")
    merged = truth.merge(submitted[["endpoint", "prediction"]], on="endpoint", validate="one_to_one")
    if not np.isin(merged.prediction, common.CLASSES).all():
        raise ValueError("Prediction outside six-class task")
    cm = confusion_matrix(merged.truth, merged.prediction, labels=common.CLASSES)
    prec, recall, f1, _ = precision_recall_fscore_support(
        merged.truth, merged.prediction, labels=common.CLASSES, average="macro", zero_division=0)
    return dict(samples=int(cm.sum()), accuracy=float(cm.trace() / cm.sum()), macro_precision=prec,
                macro_recall=recall, macro_f1=f1, normal_far=float(cm[0, 1:].sum() / cm[0].sum()),
                missed_fault_rate=float(cm[1:, 0].sum() / cm[1:].sum()), confusion=cm.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=HERE / "gshp_data")
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("prepare")
    score = subcommands.add_parser("score")
    score.add_argument("--target", choices=("303", "304"), required=True)
    score.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.cache)
    else:
        print(json.dumps(evaluate(args.cache, args.target, args.predictions), indent=2))
