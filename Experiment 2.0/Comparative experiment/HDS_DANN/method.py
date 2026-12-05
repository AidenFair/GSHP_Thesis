"""Normal-target DANN with explicit GSHP heterogeneous-data adaptation.

Zhu et al. (2021), DOI 10.1016/j.buildenv.2021.107957. The primary abstract
verifies target-normal-only transfer. Published section snippets verify a
Savitzky-Golay steady-state detector (K=3, M=10). The actual thresholds, full
standardization equations and network sizes were not available. See README.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import torch
from scipy.signal import savgol_filter
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from common import save_json


def configure(parser):
    parser.add_argument("--domain-weight", type=float, default=0.1)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--steady-threshold", type=float, default=0.1,
                        help="GSHP choice: max SG-smoothed temperature change per sample in last 10 points")
    parser.add_argument("--no-steady-filter", action="store_true",
                        help="Diagnostic ablation only: keep all source/normal-target training samples")
    parser.add_argument("--domain-source", choices=("normal", "all"), default="normal",
                        help="Default aligns comparable normal states; this detail is not verified in the paper")


class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.weight = weight
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.weight * grad, None


class DANN(nn.Module):
    def __init__(self, inputs, hidden, classes):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(),
                                     nn.Linear(hidden, hidden // 2), nn.ReLU())
        self.classifier = nn.Linear(hidden // 2, classes)
        self.domain = nn.Sequential(nn.Linear(hidden // 2, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, x):
        return self.classifier(self.encoder(x))


def steady_mask(windows, preprocessor, threshold):
    """Temperature proxy from *past* data only; never smooth between windows.

    The original T_EO sensor is unavailable as a verified mapping in GSHP; use
    chilled-water outlet temperature (CORE index 7). Polynomial order 3 and
    half-width 10 follow the snippet, but threshold and proxy are local choices.
    A sample interval is treated as one step, not asserted to be one second.
    """
    temperature = windows[:, :, 7] * preprocessor["std"][7] + preprocessor["mean"][7]
    delta = np.diff(temperature, axis=1)
    width = min(21, delta.shape[1] if delta.shape[1] % 2 else delta.shape[1] - 1)
    if width < 5:
        raise ValueError("Steady-state detector requires at least 6 history points")
    smoothed = savgol_filter(delta, window_length=width, polyorder=3, axis=1, mode="interp")
    return np.max(np.abs(smoothed[:, -10:]), axis=1) <= threshold


def loader(x, y, batch_size, shuffle=True):
    return DataLoader(TensorDataset(torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32),
                                    torch.as_tensor(y, dtype=torch.long)),
                      batch_size=batch_size, shuffle=shuffle, num_workers=0)


@torch.no_grad()
def evaluate_loss(model, x, y, cfg):
    model.eval()
    total = 0.0
    for xb, yb in loader(x, y, cfg.batch_size, False):
        total += float(F.cross_entropy(model(xb.to(cfg.device)), yb.to(cfg.device), reduction="sum"))
    return total / len(y)


def fit_predict(data, cfg, outdir: Path):
    if cfg.hidden < 4 or cfg.domain_weight < 0 or cfg.steady_threshold <= 0:
        raise ValueError("hidden >= 4, domain-weight >= 0 and steady-threshold > 0 required")
    xs, ys = data["x_source"], data["y_source"]
    # The common loader provides only certified-normal target training windows.
    xt = data["x_target_normal"]
    sn = data["x_source_normal"]
    filtering = not cfg.no_steady_filter and not cfg.smoke
    sm = steady_mask(xs, data["preprocessor"], cfg.steady_threshold) if filtering else np.ones(len(xs), bool)
    tm = steady_mask(xt, data["preprocessor"], cfg.steady_threshold) if filtering else np.ones(len(xt), bool)
    nm = steady_mask(sn, data["preprocessor"], cfg.steady_threshold) if filtering else np.ones(len(sn), bool)
    if set(ys[sm]) != set(data["classes"]) or not tm.any() or not nm.any():
        raise ValueError("Steady-state selection removed a class or a normal domain. Inspect the threshold using training data; do not tune it on final test labels.")
    xs, ys, xt, sn = xs[sm, -1, :], ys[sm], xt[tm, -1, :], sn[nm, -1, :]
    domain_source = sn if cfg.domain_source == "normal" else xs
    train = loader(xs, ys, cfg.batch_size)
    target = loader(xt, np.zeros(len(xt), dtype=np.int64), cfg.batch_size)
    normal = loader(domain_source, np.zeros(len(domain_source), dtype=np.int64), cfg.batch_size)
    model = DANN(xs.shape[-1], cfg.hidden, len(data["classes"])).to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    best, state, history = math.inf, None, []
    steps = min(len(train), cfg.max_steps) if cfg.max_steps else len(train)
    for epoch in range(cfg.epochs):
        model.train()
        target_iter, normal_iter = iter(target), iter(normal)
        totals = np.zeros(2)
        count = 0
        for step, (xb, yb) in enumerate(train):
            if step >= steps:
                break
            try:
                tb, _ = next(target_iter)
            except StopIteration:
                target_iter = iter(target)
                tb, _ = next(target_iter)
            try:
                nb, _ = next(normal_iter)
            except StopIteration:
                normal_iter = iter(normal)
                nb, _ = next(normal_iter)
            xb, yb, tb, nb = xb.to(cfg.device), yb.to(cfg.device), tb.to(cfg.device), nb.to(cfg.device)
            classification = F.cross_entropy(model(xb), yb)
            fs, ft = model.encoder(nb), model.encoder(tb)
            progress = (epoch * steps + step + 1) / max(1, cfg.epochs * steps)
            reversal = 2 / (1 + math.exp(-10 * progress)) - 1
            domain_labels = torch.cat((torch.zeros(len(fs), dtype=torch.long), torch.ones(len(ft), dtype=torch.long))).to(cfg.device)
            domain = F.cross_entropy(model.domain(Reverse.apply(torch.cat((fs, ft)), reversal)), domain_labels)
            loss = classification + cfg.domain_weight * domain
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            totals += [float(classification.detach()), float(domain.detach())]
            count += 1
        val = evaluate_loss(model, data["x_source_val"][:, -1, :], data["y_source_val"], cfg)
        if val < best:
            best, state = val, copy.deepcopy(model.state_dict())
        history.append(dict(epoch=epoch + 1, class_loss=totals[0] / count,
                            domain_loss=totals[1] / count, source_validation_loss=val))
        print(f"  normal_target_dann: epoch {epoch + 1}/{cfg.epochs}, class={totals[0] / count:.4f}, domain={totals[1] / count:.4f}, val={val:.4f}", flush=True)
    model.load_state_dict(state)
    model.eval()
    probabilities = []
    with torch.no_grad():
        for batch in np.array_split(data["x_test"][:, -1, :], max(1, math.ceil(len(data["x_test"]) / cfg.batch_size))):
            xb = torch.as_tensor(np.ascontiguousarray(batch), dtype=torch.float32, device=cfg.device)
            probabilities.append(model(xb).softmax(-1).cpu().numpy())
    probabilities = np.concatenate(probabilities)
    np.save(outdir / "probabilities.npy", probabilities)
    torch.save(dict(state_dict=model.state_dict(), inputs=xs.shape[-1], hidden=cfg.hidden,
                    classes=data["classes"].tolist(), preprocessor=data["preprocessor"]), outdir / "model.pt")
    save_json(outdir / "history.json", history)
    details = dict(fidelity="partial method adaptation; unavailable physical HDS formula and neural hyperparameters are not claimed reproduced",
                   source="10.1016/j.buildenv.2021.107957", target_fault_labels_used=0,
                   target_normal_training=len(xt), source_training=len(ys),
                   source_steady_kept=int(sm.sum()), source_steady_total=len(sm),
                   target_steady_kept=int(tm.sum()), target_steady_total=len(tm),
                   steady_filter_applied=filtering, smoke_skips_steady_filter=cfg.smoke,
                   steady_proxy="CORE7 chilled-water outlet; SG polynomial 3, length 21; local threshold per sample",
                   domain_alignment_source=cfg.domain_source,
                   units="No unverified pressure/refrigerant conversion; same CORE18 schema, source-train z-score",
                   validation="source validation only; final test set is never filtered")
    return dict(predictions=data["classes"][probabilities.argmax(-1)], scores=probabilities, details=details)
