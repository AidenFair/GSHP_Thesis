"""Run supervised source training on observed snapshots; score all target holdout endpoints."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from model import HPMGAT, gshp_penalties, training_loss

HERE = Path(__file__).resolve().parent
JI = HERE.parent / "Ji_2026_PIA_ECA_ResNet"
sys.path.insert(0, str(JI))
from gshp_protocol import common, evaluate

CACHE = JI / "gshp_data"
DIMS = (4, 4, 2, 2)
SAT_COLUMNS = ["蒸发器制冷剂饱和温度", "冷凝器制冷剂饱和温度"]


def atomic_save(value, path):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def snapshot_rows(unit):
    # CORE18 omits the two direct saturation temperatures. Read them by timestamp
    # from the same hash-verified CSV, then check cached/original pressure alignment.
    cache_meta = json.loads((CACHE / "protocol.json").read_text(encoding="utf-8"))
    source = common.resolve_csv(unit)
    if common.sha256(source) != cache_meta["units"][unit]["csv_sha256"]:
        raise ValueError("Original file no longer matches shared split")
    extra = pd.read_csv(source, usecols=["Timestamp", *SAT_COLUMNS, "蒸发器制冷剂压力"])
    extra["Timestamp"] = pd.to_datetime(extra["Timestamp"], errors="raise")
    extra = extra.sort_values("Timestamp", kind="stable")
    raw = np.load(CACHE / unit / "features.npy", mmap_mode="r")
    if not np.array_equal(raw[:, 3], extra["蒸发器制冷剂压力"].to_numpy(np.float32)):
        raise ValueError("Cache and saturation channels do not match by row")
    cols = [raw[:, 3], extra[SAT_COLUMNS[0]], raw[:, 6], raw[:, 7],
            raw[:, 2], extra[SAT_COLUMNS[1]], raw[:, 8], raw[:, 9],
            raw[:, 0], raw[:, 5], raw[:, 1], raw[:, 4]]
    result = np.column_stack(cols).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Missing measurement")
    return result


def subset(unit, name):
    with np.load(CACHE / unit / (name + ".npz")) as saved:
        return saved["endpoint"], saved["label"]


def prepare(x, ep, mean, std, device):
    return torch.from_numpy((x[ep] - mean) / std).to(device)


def nodes(x):
    return tuple(group[:, None, :] for group in x.split(DIMS, dim=-1))


@torch.inference_mode()
def validate(model, x, labels, size):
    model.eval()
    yhat = torch.cat([model(nodes(batch))["logits"].argmax(1) for batch in x.split(size)])
    cm = torch.bincount(labels * 6 + yhat, minlength=36).reshape(6, 6).float()
    return float((2 * cm.diag() / (cm.sum(1) + cm.sum(0)).clamp_min(1)).mean())


class BatchStep:
    """Optionally replay the same forward, backward and AdamW operations on CUDA."""
    def __init__(self, model, optimizer, batch, capture):
        self.model = model
        self.optimizer = optimizer
        self.batch = batch
        self.capture = capture
        self.count = 0
        self.graph = None
        self.stream = torch.cuda.Stream() if capture else None

    def eager(self, x, y):
        self.optimizer.zero_grad(set_to_none=True)
        result = self.model(nodes(x))
        loss = training_loss(result, y, gshp_penalties(result["gates"]))
        loss.backward()
        self.optimizer.step()
        return loss.detach()

    def __call__(self, x, y):
        if not self.capture or len(y) != self.batch:
            return self.eager(x, y)
        if self.count < 3:
            self.count += 1
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                loss = self.eager(x, y)
            torch.cuda.current_stream().wait_stream(self.stream)
            return loss
        if self.graph is None:
            self.x, self.y = x.clone(), y.clone()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.result = self.eager(self.x, self.y)
        else:
            self.x.copy_(x)
            self.y.copy_(y)
        self.graph.replay()
        return self.result


def one_direction(args, source, target):
    folder = HERE / "runs" / f"{source}to{target}_s{args.seed}_b{args.batch}"
    folder.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    x = snapshot_rows(source)
    train_ep, train_label = subset(source, "train")
    val_ep, val_label = subset(source, "val")
    mean = x[train_ep].mean(0, dtype=np.float64).astype(np.float32)
    std = x[train_ep].std(0, dtype=np.float64).clip(1e-6).astype(np.float32)
    train_x, val_x = (prepare(x, ep, mean, std, dev) for ep in (train_ep, val_ep))
    tr_y, va_y = (torch.as_tensor(y, device=dev) for y in (train_label, val_label))
    model = HPMGAT(DIMS, 6).to(dev)
    capture = getattr(args, "capture", False)
    if capture and dev.type != "cuda":
        raise ValueError("CUDA graph capture requires CUDA")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.01, **({"fused": True, "capturable": capture} if dev.type == "cuda" else {}))
    history = []
    best_score = -1.
    checkpoint = folder / "last.pt"
    best = folder / "best.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=dev, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, best_score = state["history"], state["best"]
    torch.set_float32_matmul_precision("high")
    step = BatchStep(model, optimizer, args.batch, capture)
    print(f"{source}->{target}: {len(train_ep)} train, {len(val_ep)} validation, {dev}", flush=True)
    for epoch in range(len(history) + 1, args.epochs + 1):
        start = time.monotonic()
        torch.manual_seed(args.seed + 997 * epoch)
        indices = torch.randperm(len(train_x), device=dev)
        model.train()
        epoch_loss = torch.zeros((), device=dev)
        for index in indices.split(args.batch):
            loss = step(train_x[index], tr_y[index])
            epoch_loss += loss * len(index)
        score = validate(model, val_x, va_y, args.batch)
        recorded_loss = float(epoch_loss / len(train_ep))
        if not np.isfinite(recorded_loss):
            raise RuntimeError(f"Non-finite training loss in epoch {epoch}")
        if score > best_score:
            best_score = score
            atomic_save({"model": model.state_dict(), "epoch": epoch, "val_macro_f1": score,
                         "mean": torch.from_numpy(mean), "std": torch.from_numpy(std)}, best)
        history.append(dict(epoch=epoch, loss=recorded_loss, val_macro_f1=score,
                            seconds=round(time.monotonic() - start, 2)))
        atomic_save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                         history=history, best=best_score), checkpoint)
        common.save_json(folder / "history.json", history)
        print(history[-1], flush=True)

    model.load_state_dict(torch.load(best, map_location=dev, weights_only=True)["model"])
    model.eval()
    # Open target features only after epoch selection. Open target labels only in evaluate().
    with np.load(CACHE / target / "test.npz") as held:
        test_ep = held["endpoint"]
    test_x = prepare(snapshot_rows(target), test_ep, mean, std, dev)
    predicted = []
    node_probabilities = []
    learned_edges, attentions, contributions, gates = [], [], [], []
    with torch.inference_mode():
        for batch in test_x.split(args.batch):
            output = model(nodes(batch))
            predicted.append(output["logits"].argmax(1).cpu().numpy())
            node_probabilities.append(output["node_logits"].softmax(-1).cpu().numpy())
            learned_edges.append(output["graph_edges"].cpu().numpy())
            attentions.append(output["attention"].mean(1).cpu().numpy())
            contributions.append(output["weights"].cpu().numpy())
            gates.append(torch.cat([g.squeeze(1) for g in output["gates"]], 1).cpu().numpy())
        source_normal = train_x[tr_y == 0]
        reference = torch.cat([torch.cat([g.squeeze(1) for g in model(nodes(batch))["gates"]], 1)
                               for batch in source_normal.split(args.batch)]).mean(0).cpu().numpy()
    predictions = folder / "target_predictions.csv"
    pd.DataFrame(dict(endpoint=test_ep, prediction=np.concatenate(predicted))).to_csv(predictions, index=False)
    np.savez_compressed(folder / "target_interpretation.npz", endpoint=test_ep, adjacency=np.concatenate(learned_edges),
                        attention=np.concatenate(attentions), node_class_probability=np.concatenate(node_probabilities),
                        node_contribution=np.concatenate(contributions), source_normal_gate_mean=reference,
                        gate_offset=np.concatenate(gates) - reference)
    report = evaluate(CACHE, target, predictions)
    report.update(dict(source=source, target=target, seed=args.seed, epochs=len(history), batch=args.batch,
                       train_windows=len(train_ep), val_windows=len(val_ep), best_source_val_macro_f1=best_score))
    common.save_json(folder / "metrics.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--capture", action="store_true", help="Replay fixed-size GPU batches with a CUDA graph")
    parser.add_argument("--directions", nargs="+", default=["303to304", "304to303"],
                        choices=["303to304", "304to303"])
    args = parser.parse_args()
    for direction in args.directions:
        one_direction(args, *direction.split("to"))
