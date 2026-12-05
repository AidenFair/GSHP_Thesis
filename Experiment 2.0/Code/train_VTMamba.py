"""Local CUDA training for VTMamba_303 / VTMamba_304 on all valid 80/20 windows."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import gc, hashlib, json, os, random, sys, time, traceback
from pathlib import Path
# The conda llm interpreter is read-only on this computer. Use project-local
# CUDA packages installed for the same Python 3.10 ABI, ahead of user CPU torch.
LOCAL_PACKAGES = Path(__file__).resolve().parent / ".venv/Lib/site-packages"
if os.name == "nt" and LOCAL_PACKAGES.is_dir():
    sys.path.insert(0, str(LOCAL_PACKAGES))
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, classification_report
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Code.data import CORE, Preprocessor, load_frame, resolve_csv
from Code.model import DualBranchClassifier, ModelConfig
from Code.predict import SequencePredictor
UNITS = ("303", "304")
WINDOW = 30


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def status(args, state, **values):
    record = {"state": state, "pid": os.getpid(), "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **values}
    save_json(args.output / "status.json", record)
    print(json.dumps(record, ensure_ascii=False), flush=True)


def split_windows(frame, fraction=.8, window=WINDOW):
    """Partition raw rows first; reject every window crossing a partition/gap."""
    labels = frame.label_id_clean.to_numpy(dtype=np.int64)
    train = np.zeros(len(frame), dtype=bool)
    for label in np.unique(labels):
        rows = np.flatnonzero(labels == label)
        cut = int(len(rows) * fraction)
        if cut == 0 or cut == len(rows):
            raise ValueError(f"Class {label} cannot be split")
        train[rows[:cut]] = True
    endpoints = np.arange(window - 1, len(frame))
    prefix = np.r_[0, train.cumsum()]
    train_counts = prefix[endpoints + 1] - prefix[endpoints - window + 1]
    minutes = frame.Timestamp.diff().dt.total_seconds().to_numpy() / 60
    bad = (minutes <= 0) | (minutes > 2)
    bad[0] = False
    gaps = np.cumsum(bad)
    continuous = gaps[endpoints] == gaps[endpoints - window + 1]
    parts = {"train": endpoints[continuous & (train_counts == window)],
             "test": endpoints[continuous & (train_counts == 0)]}
    expected = set(np.unique(labels))
    for name, ep in parts.items():
        if set(labels[ep]) != expected:
            raise ValueError(f"{name} valid windows omit classes: {expected - set(labels[ep])}")
    return train, parts


def counts(values):
    labels, amounts = np.unique(values, return_counts=True)
    return {str(int(k)): int(v) for k, v in zip(labels, amounts)}


def checkpoint_path(args, unit):
    return args.model_output / f"VTMamba_{unit}.pt"


def tune_batch(args, config, windows, labels, criterion, out):
    """Benchmark disposable models; never use test data or retain trial updates."""
    total_memory = torch.cuda.get_device_properties(0).total_memory
    free_memory, _ = torch.cuda.mem_get_info()
    budget = min(total_memory * args.memory_target, free_memory * .8 + torch.cuda.memory_allocated())
    maximum = min(len(windows), args.max_batch_size)
    candidates = [b for b in (256, 512, 1024, 2048, 4096, 8192) if b <= maximum]
    if args.batch_size: candidates = [args.batch_size]
    if not candidates: candidates = [maximum]
    trials = []
    for batch in candidates:
        torch.cuda.empty_cache()
        probe = optimizer = loss = x = y = None
        try:
            probe = DualBranchClassifier(config).cuda().train()
            optimizer = torch.optim.AdamW(probe.parameters(), lr=.003, weight_decay=.0001, fused=True)
            x, y = windows[:batch], labels[:batch]
            torch.cuda.reset_peak_memory_stats()
            times = []
            for trial in range(3):
                torch.cuda.synchronize(); tick = time.monotonic()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16): loss = criterion(probe(x), y)
                loss.backward(); optimizer.step()
                torch.cuda.synchronize()
                if trial: times.append(time.monotonic() - tick)
            peak = torch.cuda.max_memory_allocated()
            row = {"batch_size": batch, "peak_allocated_gib": peak / 2**30,
                "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                "samples_per_second": batch / float(np.mean(times)),
                "within_memory_target": peak <= budget}
            trials.append(row); print("GPU_BATCH_TRIAL", row, flush=True)
            if peak > budget: break
        except torch.cuda.OutOfMemoryError:
            trials.append({"batch_size": batch, "out_of_memory": True}); break
        finally:
            del probe, optimizer, loss, x, y
            gc.collect(); torch.cuda.empty_cache()
    valid = [r for r in trials if r.get("within_memory_target")]
    if not valid: raise RuntimeError("No benchmark batch fits the requested memory budget")
    chosen = max(valid, key=lambda r: r["batch_size"])
    save_json(out / "gpu_tuning.json", {"trials": trials, "selected": chosen,
        "device": torch.cuda.get_device_name(0), "total_gib": total_memory / 2**30,
        "memory_target": args.memory_target, "budget_gib": budget / 2**30})
    return chosen["batch_size"]


@torch.no_grad()
def test_full_holdout(args, unit, model, prep, frame, parts, classes, out, batch_size):
    """Evaluate every valid window from the complete 20% held-out raw rows."""
    model.eval()
    values = torch.as_tensor(prep.transform(frame), device="cuda")
    view = values.unfold(0, WINDOW, 1).permute(0, 2, 1)
    endpoints = parts["test"]
    probabilities = []
    for start in range(0, len(endpoints), min(batch_size, 8192)):
        selected = endpoints[start:start + min(batch_size, 8192)]
        x = view.index_select(0, torch.as_tensor(selected - WINDOW + 1, device="cuda"))
        with torch.autocast("cuda", dtype=torch.bfloat16): logits = model(x)
        probabilities.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    probabilities = np.concatenate(probabilities)
    predictions = np.asarray(classes)[probabilities.argmax(axis=1)]
    truth = frame.label_id_clean.to_numpy()[endpoints]
    result = {"unit": unit, "test_windows": len(truth), "accuracy": float(accuracy_score(truth, predictions)),
        "macro_f1": float(f1_score(truth, predictions, labels=classes, average="macro", zero_division=0)),
        "labels": classes, "class_counts": counts(truth),
        "confusion_matrix": confusion_matrix(truth, predictions, labels=classes).tolist(),
        "per_class": classification_report(truth, predictions, labels=classes, output_dict=True, zero_division=0)}
    save_json(out / "test_metrics.json", result)
    table = frame.iloc[endpoints][["original_row_id", "Timestamp", "label_id_clean"]].copy()
    table["prediction"] = predictions
    for i, cls in enumerate(classes): table[f"prob_{cls}"] = probabilities[:, i]
    table.to_csv(out / "test_predictions.csv", index=False)
    print("FULL_HOLDOUT", json.dumps(result, ensure_ascii=False), flush=True)
    return result


def prepare(args):
    protocol = {"seed": args.seed, "epochs": args.epochs, "window": WINDOW,
        "training_stride": 1, "label_column": "label_id_clean",
        "split": "Within every class: chronological first 80% raw rows train, remaining 20% test; windows cannot cross partitions or gaps >2 minutes.",
        "training": "Every valid training window, no sampling; training-only preprocessing; fixed final epoch, no test selection.",
        "evaluation": "Every valid window within the full held-out 20%; no 100-case limit.",
        "batch_size": args.batch_size, "max_batch_size": args.max_batch_size,
        "memory_target": args.memory_target, "precision": "BF16 autocast, FP32 SSM accumulation",
        "optimizer": "AdamW lr .003; warmup 5 epochs; cosine decay to .0001; weight decay .0001; inverse sqrt class weights",
        "data_sha256": {u: sha256(resolve_csv(u)) for u in UNITS},
        "code_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in [Path(__file__), ROOT/'Code/data.py', ROOT/'Model/VTMamba/model.py']},
        "label_caveat": "Dataset reference labels, not independent physical fault verification."}
    path = args.output / "protocol.json"
    if path.exists() and read_json(path) != protocol:
        raise ValueError("Existing run uses a different protocol. Select another --run-id.")
    save_json(path, protocol)
    frames, splits = {}, {}
    for unit in UNITS:
        frame = load_frame(unit)
        mask, parts = split_windows(frame)
        labels = frame.label_id_clean.to_numpy()
        # Independently check every raw row used by each window belongs to its side.
        for part, endpoints in parts.items():
            for offset in range(WINDOW):
                if not (mask[endpoints - offset] == (part == "train")).all():
                    raise AssertionError("A training/test window crosses the partition")
        summary = {"unit": unit, "total_rows": len(frame),
            "raw_train_rows": int(mask.sum()), "raw_test_rows": int((~mask).sum()),
            "raw_train_class_counts": counts(labels[mask]), "raw_test_class_counts": counts(labels[~mask]),
            "train_windows": len(parts["train"]), "test_windows": len(parts["test"]),
            "train_class_counts": counts(labels[parts["train"]]),
            "test_class_counts": counts(labels[parts["test"]]), "shared_training_test_input_rows": 0}
        save_json(args.output / f"split_{unit}.json", summary)
        np.savez_compressed(args.output / f"split_{unit}.npz", raw_train_mask=mask, **parts)
        print("SPLIT", json.dumps(summary), flush=True)
        frames[unit], splits[unit] = frame, (mask, parts)
    return frames, splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="local_llm_vtmamba_20261012")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=0, help="0 = benchmark and select automatically")
    parser.add_argument("--max-batch-size", type=int, default=8192)
    parser.add_argument("--memory-target", type=float, default=.65)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--check-only", action="store_true", help="Verify full-data split without training")
    args = parser.parse_args()
    import re
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id): parser.error("Invalid run-id")
    if args.epochs < 1 or args.max_batch_size < 1 or args.batch_size < 0 or not 0 < args.memory_target < .9:
        parser.error("Invalid epochs/batch/memory settings")
    args.device = "cuda"
    args.output = ROOT / "Code/Output" / args.run_id
    args.model_output = ROOT / "Model/VTMamba"
    args.output.mkdir(parents=True, exist_ok=True)
    args.model_output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    # Lock shared model destination, not only the run directory: prevent overwrites
    # from two different run IDs. Windows closes/releases this lock on process exit.
    lock = (args.model_output / "training.lock").open("a+b")
    if lock.seek(0, 2) == 0: lock.write(b"0"); lock.flush()
    lock.seek(0)
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        status(args, "preparing", queue=list(UNITS), host="local")
        frames, splits = prepare(args)
        if args.check_only:
            status(args, "split_verified", queue=list(UNITS)); return
        if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable. Use Code/.venv/Scripts/python.exe; CPU fallback is disabled.")
        if not torch.cuda.is_bf16_supported(): raise RuntimeError("This configuration requires BF16 GPU support")
        save_json(args.output / "environment.json", {"python": sys.version, "executable": sys.executable,
            "torch": str(torch.__version__), "torch_path": torch.__file__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0), "total_gib": torch.cuda.get_device_properties(0).total_memory / 2**30,
            "pid": os.getpid(), "queue": list(UNITS), "host": "local"})
        results = {}
        for unit in UNITS:
            results[unit] = train_unit(args, unit, frames[unit], splits[unit])
            save_json(args.output / "results.json", results)
        status(args, "completed", models=[str(checkpoint_path(args, u)) for u in UNITS], results=results)
    except BaseException as exc:
        status(args, "failed", error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc(); raise
    finally:
        lock.close()


def train_unit(args, unit, frame, split):
    out = args.output / f"VTMamba_{unit}"
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_path(args, unit)
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["protocol_sha256"] != sha256(args.output / "protocol.json"):
            raise ValueError("Checkpoint protocol mismatch")
        if (out / "test_metrics.json").exists():
            print("REUSE_COMPLETED_CHECKPOINT", unit, flush=True)
            return read_json(out / "test_metrics.json")
        predictor = SequencePredictor(checkpoint, device="cuda")
        return test_full_holdout(args, unit, predictor.model, predictor.preprocessor, frame, split[1], list(map(int, predictor.classes_)), out, 4096)
    if args.device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required; this script never falls back to CPU training")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    mask, parts = split
    prep = Preprocessor().fit(frame.loc[mask])
    classes = sorted(int(c) for c in frame.label_id_clean.unique())
    labels = frame.label_id_clean.to_numpy()
    ep = parts["train"]  # Every valid training endpoint: no subsampling or stride.
    mapped = np.searchsorted(classes, labels[ep])
    frequencies = np.bincount(mapped, minlength=len(classes))
    if not (frequencies > 0).all():
        raise AssertionError("Training omitted a class")
    weights = 1 / np.sqrt(frequencies.astype(float)); weights /= weights.mean()
    config = ModelConfig(n_features=len(CORE), n_classes=len(classes), window=WINDOW)
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=args.device))
    # Keep all training windows and targets on the local GPU; no DataLoader/PCIe bottleneck.
    values = torch.as_tensor(prep.transform(frame), device="cuda")
    windows = values.unfold(0, WINDOW, 1).permute(0, 2, 1).index_select(0, torch.as_tensor(ep - WINDOW + 1, device="cuda")).contiguous()
    targets = torch.as_tensor(mapped, device="cuda")
    del values
    status(args, "gpu_benchmark", unit=unit, training_windows=len(ep), device=torch.cuda.get_device_name(0))
    batch_size = tune_batch(args, config, windows, targets, criterion, out)
    # Discard benchmark updates and restore the seed before creating the real model.
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    model = DualBranchClassifier(config).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001, fused=True)
    torch.cuda.reset_peak_memory_stats()
    history = []
    for epoch in range(1, args.epochs + 1):
        status(args, "training", unit=unit, epoch=epoch, epochs=args.epochs, batch_size=batch_size, training_windows=len(ep), device=torch.cuda.get_device_name(0), class_counts=dict(zip(map(str, classes), map(int, frequencies))))
        lr = .003 * epoch / 5 if epoch <= 5 else .0001 + .0029 * .5 * (1 + np.cos(np.pi * (epoch - 5) / max(1, args.epochs - 5)))
        for group in optimizer.param_groups: group["lr"] = lr
        model.train(); total = denominator = 0.; start = time.monotonic()
        order = torch.randperm(len(ep), device="cuda")
        for start_index in range(0, len(ep), batch_size):
            index = order[start_index:start_index + batch_size]
            x, y = windows[index], targets[index]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16): loss = criterion(model(x), y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            weight = float(criterion.weight[y].sum())
            total += float(loss.detach()) * weight; denominator += weight
        history.append({"epoch": epoch, "train_loss": total / denominator, "lr": lr,
            "seconds": time.monotonic() - start, "windows": len(ep), "batch_size": batch_size,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30})
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        print("EPOCH", unit, history[-1], flush=True)
        if epoch % 10 == 0:
            latest = out / "training_state.pt.tmp"
            torch.save({"epoch": epoch, "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(), "history": history,
                "batch_size": batch_size, "protocol_sha256": sha256(args.output / "protocol.json")}, latest)
            latest.replace(out / "training_state.pt")
    temporary = checkpoint.with_suffix(".pt.tmp")
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_config": asdict(config), "classes": classes, "preprocessor": prep.to_dict(),
        "temperature": 1., "features": CORE, "max_gap_minutes": 2., "source": unit,
        "training_label": "label_id_clean", "epochs_completed": args.epochs,
        "protocol_sha256": sha256(args.output / "protocol.json")}, temporary)
    temporary.replace(checkpoint)
    save_json(out / "training.json", {"source_unit": unit, "classes": classes,
        "epochs_completed": args.epochs, "train_window_counts": counts(labels[ep]), "training_stride": 1,
        "batch_size": batch_size, "precision": "bfloat16 autocast with float32 SSM accumulation",
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "training_seconds": sum(r["seconds"] for r in history), "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(0), "checkpoint_sha256": sha256(checkpoint)})
    del optimizer, criterion, windows, targets, x, y, loss
    gc.collect(); torch.cuda.empty_cache()
    result = test_full_holdout(args, unit, model, prep, frame, parts, classes, out, batch_size)
    del model
    gc.collect(); torch.cuda.empty_cache()
    return result


if __name__ == "__main__":
    main()
