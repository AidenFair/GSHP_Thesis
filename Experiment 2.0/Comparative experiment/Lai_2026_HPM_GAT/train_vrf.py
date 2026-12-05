"""Train Figure 5 on owner-supplied VRF samples and disjoint authors' splits."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from model import HPMGAT, training_loss, vrf_penalties


@torch.inference_mode()
def predict(model, inputs, subset, batch_size):
    model.eval()
    predictions = []
    for ids in subset.split(batch_size):
        predictions.append(model([x[ids] for x in inputs])["logits"].argmax(1))
    return torch.cat(predictions)


def run(args):
    torch.manual_seed(args.seed)
    with np.load(args.data, allow_pickle=False) as data:
        ou = np.asarray(data["outdoor"], dtype=np.float32)
        iu = np.asarray(data["indoor"], dtype=np.float32)
        labels = data["label"]
        splits = [data[name] for name in ("train", "val", "test")]
    if ou.ndim != 2 or ou.shape[1] != 10 or iu.shape != (len(ou), args.indoor_units, 5):
        raise ValueError("Table 4 requires 10 outdoor sensors and 5 per indoor unit")
    if labels.shape != (len(ou),) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("One integer system label is required per snapshot")
    if not np.isin(labels, np.arange(4)).all() or not np.isfinite(ou).all() or not np.isfinite(iu).all():
        raise ValueError("Invalid measurements or labels")
    if any(idx.ndim != 1 or not len(idx) or not np.issubdtype(idx.dtype, np.integer) for idx in splits):
        raise ValueError("Expected nonempty integer indices for train/val/test")
    all_idx = np.concatenate(splits)
    if len(np.unique(all_idx)) != len(all_idx) or min(all_idx) < 0 or max(all_idx) >= len(ou):
        raise ValueError("Split indices overlap, repeat or are out of range")
    train, val, test = splits
    device = torch.device(args.device)
    inputs = []
    normalization = []
    for values in (ou[:, None, :], iu):
        stats = values[train].reshape(-1, values.shape[-1]).astype(np.float64)
        mean = stats.mean(0).astype(np.float32)
        std = stats.std(0).clip(1e-6).astype(np.float32)
        inputs.append(torch.tensor((values - mean) / std, device=device))
        normalization.append({"mean": mean.tolist(), "std": std.tolist()})
    y = torch.tensor(labels, dtype=torch.long, device=device)
    train, val, test = [torch.as_tensor(idx, device=device) for idx in splits]
    model = HPMGAT((10, 5), 4, top_k=args.top_k).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.01)
    args.output.mkdir(parents=True, exist_ok=True)
    best = -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        for ids in train[torch.randperm(len(train), device=device)].split(args.batch):
            out = model([x[ids] for x in inputs])
            loss = training_loss(out, y[ids], vrf_penalties(out["gates"]))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        val_pred = predict(model, inputs, val, args.batch)
        val_cm = torch.bincount(y[val] * 4 + val_pred, minlength=16).reshape(4, 4)
        val_f1 = float((2 * val_cm.diag() / (val_cm.sum(0) + val_cm.sum(1)).clamp_min(1)).mean())
        if val_f1 > best:
            best = val_f1
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_macro_f1": best,
                        "normalization": normalization}, args.output / "selected.pt")
    model.load_state_dict(torch.load(args.output / "selected.pt", map_location=device, weights_only=True)["model"])
    pred = predict(model, inputs, test, args.batch).cpu().numpy()
    truth = y[test].cpu().numpy()
    cm = confusion_matrix(truth, pred, labels=np.arange(4))
    p, r, f1, _ = precision_recall_fscore_support(truth, pred, labels=np.arange(4), average="macro", zero_division=0)
    metrics = dict(samples=len(truth), accuracy=float((truth == pred).mean()), macro_precision=p,
                   macro_recall=r, macro_f1=f1, cm=cm.tolist(), best_source_val_macro_f1=best)
    np.savez_compressed(args.output / "predictions.npz", row=test.cpu().numpy(), prediction=pred)
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--indoor-units", type=int, required=True, choices=(3, 4, 5))
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--batch", type=int, default=64)
    cli.add_argument("--epochs", type=int, default=50)
    cli.add_argument("--top-k", type=int, default=3)
    run(cli.parse_args())
