"""Shared GSHP protocol. Test labels never enter a paper's fit_predict function."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PACKAGES = ROOT / "Code/.venv/Lib/site-packages"
if PACKAGES.is_dir():
    sys.path.insert(0, str(PACKAGES))
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, classification_report
from Code.data import CORE, Preprocessor, load_frame, resolve_csv

SPLITS = ROOT / "Code/Output/local_llm_vtmamba_20261012"
REQUESTS = ROOT / "Code/Output/cross_engine_dual_top3_results_only_both_100_20261013/requests.json"
WINDOW, CLASSES = 30, np.arange(6)
METHODS = ("TCDF_CAN", "AWA_Ensemble", "Graph_UDA", "TCA_SVM_AD", "HDS_DANN")


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def convert(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        if isinstance(x, Path): return str(x)
        raise TypeError(type(x).__name__)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=convert,
                                    allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()


def progress(epoch, total, loss):
    print(f"epoch {epoch}/{total} loss={loss:.6f}", flush=True)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def covered_rows(endpoints, n, window=WINDOW):
    """Raw rows consumed by windows, computed without expanding N x window."""
    diff = np.zeros(n + 1, dtype=np.int64)
    np.add.at(diff, endpoints - window + 1, 1)
    np.add.at(diff, endpoints + 1, -1)
    return diff[:-1].cumsum() > 0


def inside(endpoints, mask, window=WINDOW):
    prefix = np.r_[0, mask.astype(np.int64).cumsum()]
    return endpoints[(prefix[endpoints + 1] - prefix[endpoints - window + 1]) == window]


def balanced_subset(endpoints, labels, maximum, rng):
    if not maximum or len(endpoints) <= maximum: return endpoints.copy()
    classes = np.unique(labels[endpoints])
    if maximum < len(classes): raise ValueError("Source cap must cover every class")
    selected = []
    pools = [rng.permutation(endpoints[labels[endpoints] == c]).tolist() for c in classes]
    while len(selected) < maximum and any(pools):
        for pool in pools:
            if pool and len(selected) < maximum: selected.append(pool.pop())
    return np.sort(selected).astype(np.int64)


def labeled_budget(endpoints, labels, per_class, rng, forbidden=None):
    """Select independently labeled windows; selected windows share no raw row."""
    used = np.zeros(len(labels), dtype=bool) if forbidden is None else forbidden.copy()
    selected = []
    for label in CLASSES:
        count = 0
        for ep in rng.permutation(endpoints[labels[endpoints] == label]):
            lo = ep - WINDOW + 1
            if used[lo:ep + 1].any(): continue
            used[lo:ep + 1] = True
            selected.append(int(ep)); count += 1
            if count == per_class: break
        if count < per_class:
            raise ValueError(f"Class {label}: only {count} non-overlapping target windows, need {per_class}")
    return np.array(selected, dtype=np.int64), used


def checked_split(unit, frame):
    """Reuse the exact VTMamba split, checking its data hash and every window."""
    with np.load(SPLITS / f"split_{unit}.npz") as saved:
        mask, train, test = (saved[k].copy() for k in ("raw_train_mask", "train", "test"))
    if len(mask) != len(frame): raise ValueError("Saved split length differs from current CSV")
    labels = frame.label_id_clean.to_numpy(np.int64)
    expected = np.zeros(len(frame), dtype=bool)
    for label in np.unique(labels):
        rows = np.flatnonzero(labels == label)
        expected[rows[:int(.8 * len(rows))]] = True
    if not np.array_equal(mask, expected): raise ValueError("Saved split is not the agreed per-class 80:20 split")
    for ep, allowed in ((train, mask), (test, ~mask)):
        if not np.array_equal(inside(ep, allowed), ep): raise ValueError("A saved window crosses the split")
        minutes = frame.Timestamp.diff().dt.total_seconds().to_numpy() / 60
        gaps = np.cumsum((minutes <= 0) | (minutes > 2))
        if np.any(gaps[ep] != gaps[ep - WINDOW + 1]): raise ValueError("A window bridges a time gap")
    return mask, train, test


def prepare(direction, method, cfg):
    source, target = direction.split("to")
    fs, ft = load_frame(source), load_frame(target)
    ys, yt = fs.label_id_clean.to_numpy(np.int64), ft.label_id_clean.to_numpy(np.int64)
    ms, es, _ = checked_split(source, fs)
    mt, et, test_pool = checked_split(target, ft)
    requests = json.loads(REQUESTS.read_text(encoding="utf-8"))
    selected = [r for r in requests if r["direction"] == direction]
    test = np.array([r["endpoint"] for r in selected], dtype=np.int64)
    truth = np.array([r["truth"] for r in selected], dtype=np.int64)
    if len(test) != 100 or len(np.unique(test)) != 100:
        raise ValueError("Expected the original 100 unique frozen test samples per direction")
    if not np.isin(test, test_pool).all() or not np.array_equal(yt[test], truth):
        raise ValueError("Frozen requests do not match the saved holdout and current labels")
    # Check CSV provenance against the protocol already used by these requests.
    old_protocol = json.loads((REQUESTS.parent / "protocol.json").read_text(encoding="utf-8"))
    hashes = {u: sha256(resolve_csv(u)) for u in (source, target)}
    if any(hashes[u] != old_protocol["data"][u] for u in hashes):
        raise ValueError("CSV changed since the original comparison; create a new reviewed test protocol")
    rng = np.random.default_rng(cfg.seed)
    shared_s, shared_t = np.isin(ys, CLASSES), np.isin(yt, CLASSES)
    # Reserve the last 10% of SOURCE training rows per class for validation.
    val_mask = np.zeros(len(fs), dtype=bool)
    for label in CLASSES:
        rows = np.flatnonzero(ms & (ys == label))
        n = max(WINDOW, int(len(rows) * .1))
        val_mask[rows[-n:]] = True
    fit_mask = ms & shared_s & ~val_mask
    s_train = inside(es, fit_mask)
    s_val = inside(es, val_mask)
    # A window must contain only the shared closed-set classes, including history.
    t_train = inside(et, mt & shared_t)
    s_train = balanced_subset(s_train, ys, cfg.max_train, rng)
    if cfg.smoke:
        s_train = balanced_subset(s_train, ys, 192, rng)
        s_val = balanced_subset(s_val, ys, 96, rng)
    if set(ys[s_train]) != set(CLASSES) or set(ys[s_val]) != set(CLASSES):
        raise ValueError("Source training/validation must cover all six shared classes")
    if (covered_rows(s_train, len(fs)) & covered_rows(s_val, len(fs))).any():
        raise ValueError("Source training and validation windows overlap")
    target_labeled = target_val = np.array([], dtype=np.int64)
    target_policy = "unlabeled target adaptation windows"
    if method == "AWA_Ensemble":
        target_labeled, used = labeled_budget(t_train, yt, cfg.target_labels_per_class, rng)
        target_val, _ = labeled_budget(t_train, yt, cfg.target_val_per_class, rng, used)
        t_train = inside(t_train, ~covered_rows(target_val, len(ft)))
        target_policy = "separate labeled target train/validation; remaining unlabeled pool supplied but unused by current method"
    if method == "HDS_DANN":
        t_train = inside(t_train, yt == 0)
        target_policy = "certified normal target adaptation windows only"
    elif method == "Graph_UDA":
        target_policy += " + certified normal target baseline"
    cap = min(cfg.max_target or len(t_train), 192) if cfg.smoke else cfg.max_target
    if cap and len(t_train) > cap:
        t_train = np.sort(rng.choice(t_train, cap, replace=False))  # no label-stratified UDA sampling
    if len(t_train) == 0: raise ValueError("No target adaptation data")
    if (covered_rows(t_train, len(ft)) & covered_rows(test, len(ft))).any():
        raise ValueError("Target adaptation and final test windows overlap")
    prep = Preprocessor().fit(fs.loc[fit_mask])
    source_values, target_values = prep.transform(fs), prep.transform(ft)
    def windows(values, endpoints):
        return np.ascontiguousarray(values[endpoints[:, None] + np.arange(-WINDOW + 1, 1)])
    data = dict(x_source=windows(source_values, s_train), y_source=ys[s_train],
                x_source_val=windows(source_values, s_val), y_source_val=ys[s_val],
                x_target=windows(target_values, t_train), x_test=windows(target_values, test),
                features=list(CORE), classes=CLASSES.copy(), preprocessor=prep.to_dict())
    normal_endpoints = {}
    if method in ("HDS_DANN", "Graph_UDA", "TCDF_CAN"):
        for name, values, ep, labels, n in (("source", source_values, s_train, ys, len(fs)),
                                          ("target", target_values, t_train, yt, len(ft))):
            if method == "TCDF_CAN" and name == "target": continue
            normal = inside(ep, labels == 0)
            # Unlabeled smoke caps can omit normal rows: baseline is independently certified.
            if name == "target" and method == "Graph_UDA":
                normal = inside(et, mt & (yt == 0))
            if cfg.smoke and len(normal) > 96:
                normal = np.sort(rng.choice(normal, 96, replace=False))
            if not len(normal): raise ValueError(f"No certified normal baseline for {name}")
            data[f"x_{name}_normal"] = windows(values, normal)
            normal_endpoints[name] = normal.tolist()
    if method == "AWA_Ensemble":
        data.update(x_target_labeled=windows(target_values, target_labeled),
                    y_target_labeled=yt[target_labeled], x_target_val=windows(target_values, target_val),
                    y_target_val=yt[target_val])
    counts = lambda values: {str(int(k)): int(v) for k,v in zip(*np.unique(values, return_counts=True))}
    audit = dict(protocol="GSHP closed-set adaptation, fixed original 100 test windows per direction",
                 source=source, target=target, classes=CLASSES.tolist(), window=WINDOW,
                 features=list(CORE), label_column="label_id_clean", csv_sha256=hashes,
                 requests_sha256=sha256(REQUESTS), request_ids=[r["id"] for r in selected],
                 split_files={u: str(SPLITS / f"split_{u}.npz") for u in (source, target)},
                 target_information=target_policy, source_train_counts=counts(ys[s_train]),
                 source_val_counts=counts(ys[s_val]), target_adaptation_count=len(t_train),
                 target_labeled_counts=counts(yt[target_labeled]), target_val_counts=counts(yt[target_val]),
                 source_train_endpoints=s_train, source_val_endpoints=s_val,
                 target_train_endpoints=t_train, target_labeled_endpoints=target_labeled,
                 target_val_endpoints=target_val, certified_normal_endpoints=normal_endpoints,
                 test_endpoints=test, test_counts=counts(truth),
                 target_train_test_shared_raw_rows=0, source_train_val_shared_raw_rows=0,
                 scaler_scope="source fit rows, excluding source validation and test",
                 preprocessor=prep.to_dict(), smoke=cfg.smoke,
                 limitation="Historical R1 knowledge may use different target information; accuracy is not an equal-information causal comparison.")
    evaluation = dict(endpoint=test, truth=truth, original_row_id=ft.original_row_id.to_numpy()[test],
                      timestamp=ft.Timestamp.astype(str).to_numpy()[test])
    return data, evaluation, audit


def cli(folder):
    folder = Path(folder).resolve()
    name = folder.name
    if name not in METHODS: raise ValueError(f"Unknown method folder: {name}")
    spec = importlib.util.spec_from_file_location(f"{name}_method", folder / "method.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(folder))
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    parser = argparse.ArgumentParser(description=f"{name}: 303/304 paper-method adaptation")
    parser.add_argument("--direction", choices=("303to304", "304to303", "both"), default="both")
    parser.add_argument("--run-name", default=time.strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-train", type=int, default=0, help="0: all eligible source windows")
    parser.add_argument("--max-target", type=int, default=0, help="0: all eligible target windows")
    parser.add_argument("--max-steps", type=int, default=0, help="0: full epoch; a limit is for debugging")
    parser.add_argument("--target-labels-per-class", type=int, default=20)
    parser.add_argument("--target-val-per-class", type=int, default=10)
    parser.add_argument("--smoke", action="store_true", help="Two short epochs; not a scientific result")
    parser.add_argument("--prepare-only", action="store_true")
    if hasattr(module, "configure"): module.configure(parser)
    cfg = parser.parse_args()
    if not cfg.run_name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in cfg.run_name):
        parser.error("run-name must contain only letters, numbers, hyphens or underscores")
    if min(cfg.epochs, cfg.batch_size, cfg.threads, cfg.target_labels_per_class, cfg.target_val_per_class) < 1:
        parser.error("Epochs, batch size, threads and label budgets must be positive")
    if min(cfg.max_train, cfg.max_target, cfg.max_steps) < 0 or cfg.lr <= 0:
        parser.error("Invalid training limit or learning rate")
    if cfg.device == "auto": cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    if cfg.device == "cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA is unavailable")
    if cfg.smoke: cfg.epochs, cfg.max_steps = 2, 2
    torch.set_num_threads(cfg.threads)
    directions = ("303to304", "304to303") if cfg.direction == "both" else (cfg.direction,)
    for direction in directions:
        output = folder / "Output" / cfg.run_name / direction
        if (output / "metrics.json").exists():
            raise FileExistsError(f"Completed run already exists: {output}. Choose a different --run-name.")
        output.mkdir(parents=True, exist_ok=True)
        seed_everything(cfg.seed)
        save_json(output / "config.json", vars(cfg))
        environment = dict(python=sys.version, executable=sys.executable, torch=str(torch.__version__),
                           numpy=np.__version__, device=cfg.device, gpu=torch.cuda.get_device_name(0)
                           if cfg.device == "cuda" else None, method_sha256=sha256(folder / "method.py"),
                           common_sha256=sha256(__file__))
        save_json(output / "environment.json", environment)
        save_json(output / "status.json", dict(state="preparing", method=name, direction=direction))
        try:
            print(f"{name} {direction}: preparing independent train/validation/test partitions", flush=True)
            data, evaluation, audit = prepare(direction, name, cfg)
            save_json(output / "protocol.json", audit)
            if cfg.prepare_only:
                save_json(output / "status.json", dict(state="prepared", smoke=cfg.smoke))
                continue
            save_json(output / "status.json", dict(state="training", smoke=cfg.smoke))
            started = time.perf_counter()
            result = module.fit_predict(data, cfg, output)
            elapsed = time.perf_counter() - started
            details = result.get("details", {}) if isinstance(result, dict) else {}
            resumed_seconds = float(details.get("resumed_training_seconds", 0.0))
            if not np.isfinite(resumed_seconds) or resumed_seconds < 0:
                raise ValueError("Invalid resumed training duration")
            prediction = np.asarray(result["predictions"] if isinstance(result, dict) else result)
            if prediction.shape != evaluation["truth"].shape or not np.isin(prediction, CLASSES).all():
                raise ValueError("Method returned invalid prediction shape or class IDs")
            truth = evaluation["truth"]
            table = pd.DataFrame({**evaluation, "prediction": prediction, "correct": prediction == truth})
            table.to_csv(output / "predictions.csv", index=False, encoding="utf-8-sig")
            metrics = dict(method=name, direction=direction, samples=len(truth), smoke=cfg.smoke,
                           fidelity="framework_adaptation_pending_fulltext" if name in ("AWA_Ensemble", "HDS_DANN")
                           else "verified_method_with_documented_GSHP_adaptations",
                           accuracy=float(accuracy_score(truth, prediction)),
                           macro_f1=float(f1_score(truth, prediction, labels=CLASSES, average="macro", zero_division=0)),
                           confusion_matrix=confusion_matrix(truth, prediction, labels=CLASSES),
                           classification_report=classification_report(truth, prediction, labels=CLASSES,
                                                                       output_dict=True, zero_division=0),
                           fit_and_predict_seconds=elapsed + resumed_seconds,
                           current_invocation_seconds=elapsed, resumed_training_seconds=resumed_seconds,
                           details=details)
            save_json(output / "metrics.json", metrics)
            save_json(output / "status.json", dict(state="completed", smoke=cfg.smoke))
            print(f"{name} {direction}: {'SMOKE ONLY ' if cfg.smoke else ''}accuracy={metrics['accuracy']:.2%}, {elapsed:.1f}s", flush=True)
            del data, result
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        except BaseException as exc:
            save_json(output / "status.json", dict(state="failed", error=f"{type(exc).__name__}: {exc}"))
            traceback.print_exc()
            raise
