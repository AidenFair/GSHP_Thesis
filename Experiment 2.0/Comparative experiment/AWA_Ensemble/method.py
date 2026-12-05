"""FT + supervised DANN + sample-wise learned probability fusion.

The high-level method is verified in Chen et al., E&B 325 (2024), 115007.
The hidden widths, gate equation and training schedule below are explicit GSHP
implementation choices; the accepted manuscript could not be retrieved. This
must be reported as a method adaptation, not an exact author-code reproduction.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from common import save_json


def configure(parser):
    parser.add_argument("--domain-weight", type=float, default=0.1)
    parser.add_argument("--target-weight", type=float, default=1.0)
    parser.add_argument("--hidden", type=int, default=128)


class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.weight = weight
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.weight * grad, None


class Expert(nn.Module):
    """Static sensor-vector encoder; no temporal feature is implicitly added."""
    def __init__(self, inputs, hidden, classes):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(),
                                     nn.Linear(hidden, hidden // 2), nn.ReLU())
        self.classifier = nn.Linear(hidden // 2, classes)
        self.domain = nn.Sequential(nn.Linear(hidden // 2, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, x):
        return self.classifier(self.encoder(x))


class AdaptiveFusion(nn.Module):
    """Local reconstruction: a softmax gate learns one expert weight per sample."""
    def __init__(self, ft, dann, inputs, classes):
        super().__init__()
        self.ft, self.dann = ft, dann
        for expert in (self.ft, self.dann):
            expert.requires_grad_(False)
        self.gate = nn.Sequential(nn.Linear(inputs + 2 * classes, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, x, return_weights=False):
        with torch.no_grad():
            p_ft, p_dann = self.ft(x).softmax(-1), self.dann(x).softmax(-1)
        weights = self.gate(torch.cat((x, p_ft, p_dann), dim=-1)).softmax(-1)
        probability = weights[:, :1] * p_ft + weights[:, 1:] * p_dann
        return (probability, weights) if return_weights else probability


def tensor(x):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)


def loader(x, y, batch_size, shuffle=True):
    return DataLoader(TensorDataset(tensor(x), torch.as_tensor(y, dtype=torch.long)),
                      batch_size=batch_size, shuffle=shuffle, num_workers=0)


@torch.no_grad()
def validation_loss(model, x, y, cfg, probability=False):
    model.eval()
    total = 0.0
    for xb, yb in loader(x, y, cfg.batch_size, False):
        prediction = model(xb.to(cfg.device))
        loss = F.nll_loss(prediction.clamp_min(1e-8).log(), yb.to(cfg.device), reduction="sum") if probability else F.cross_entropy(prediction, yb.to(cfg.device), reduction="sum")
        total += float(loss)
    return total / len(y)


def supervised(model, x, y, xv, yv, cfg, stage, history, probability=False):
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=cfg.lr)
    train = loader(x, y, cfg.batch_size)
    best, state = math.inf, None
    for epoch in range(cfg.epochs):
        model.train()
        total = count = 0
        for step, (xb, yb) in enumerate(train):
            if cfg.max_steps and step >= cfg.max_steps:
                break
            xb, yb = xb.to(cfg.device), yb.to(cfg.device)
            out = model(xb)
            loss = F.nll_loss(out.clamp_min(1e-8).log(), yb) if probability else F.cross_entropy(out, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(xb)
            count += len(xb)
        val = validation_loss(model, xv, yv, cfg, probability)
        if val < best:
            best, state = val, copy.deepcopy(model.state_dict())
        history.append(dict(stage=stage, epoch=epoch + 1, train_loss=total / count, validation_loss=val))
        print(f"  {stage}: epoch {epoch + 1}/{cfg.epochs}, loss={total / count:.4f}, val={val:.4f}", flush=True)
    model.load_state_dict(state)


def train_dann(model, xs, ys, xt, yt, xv, yv, cfg, history):
    source = loader(xs, ys, cfg.batch_size)
    target = loader(xt, yt, cfg.batch_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    best, state = math.inf, None
    steps = min(len(source), cfg.max_steps) if cfg.max_steps else len(source)
    for epoch in range(cfg.epochs):
        model.train()
        target_iter = iter(target)
        totals = np.zeros(3)
        count = 0
        for step, (xb, yb) in enumerate(source):
            if step >= steps:
                break
            try:
                tb, ty = next(target_iter)
            except StopIteration:
                target_iter = iter(target)
                tb, ty = next(target_iter)
            xb, yb, tb, ty = xb.to(cfg.device), yb.to(cfg.device), tb.to(cfg.device), ty.to(cfg.device)
            fs, ft = model.encoder(xb), model.encoder(tb)
            # Source and scarce target labels both train the class predictor.
            ls = F.cross_entropy(model.classifier(fs), yb)
            lt = F.cross_entropy(model.classifier(ft), ty)
            progress = (epoch * steps + step + 1) / max(1, cfg.epochs * steps)
            reversal = 2 / (1 + math.exp(-10 * progress)) - 1
            features = torch.cat((fs, ft))
            domain_labels = torch.cat((torch.zeros(len(fs), dtype=torch.long), torch.ones(len(ft), dtype=torch.long))).to(cfg.device)
            ld = F.cross_entropy(model.domain(Reverse.apply(features, reversal)), domain_labels)
            loss = ls + cfg.target_weight * lt + cfg.domain_weight * ld
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            totals += [float(ls.detach()), float(lt.detach()), float(ld.detach())]
            count += 1
        val = validation_loss(model, xv, yv, cfg)
        if val < best:
            best, state = val, copy.deepcopy(model.state_dict())
        history.append(dict(stage="supervised_dann", epoch=epoch + 1,
                            source_loss=totals[0] / count, target_loss=totals[1] / count,
                            domain_loss=totals[2] / count, validation_loss=val))
        print(f"  supervised_dann: epoch {epoch + 1}/{cfg.epochs}, val={val:.4f}", flush=True)
    model.load_state_dict(state)


def fit_predict(data, cfg, outdir: Path):
    if cfg.hidden < 4 or cfg.domain_weight < 0 or cfg.target_weight < 0:
        raise ValueError("hidden >= 4 and non-negative loss weights are required")
    xs, ys = data["x_source"][:, -1, :], data["y_source"]
    xt, yt = data["x_target_labeled"][:, -1, :], data["y_target_labeled"]
    xv, yv = data["x_target_val"][:, -1, :], data["y_target_val"]
    history = []
    base = Expert(xs.shape[-1], cfg.hidden, len(data["classes"])).to(cfg.device)
    supervised(base, xs, ys, data["x_source_val"][:, -1, :], data["y_source_val"], cfg, "source_pretrain", history)
    ft, dann = copy.deepcopy(base), copy.deepcopy(base)
    supervised(ft, xt, yt, xv, yv, cfg, "fine_tune", history)
    train_dann(dann, xs, ys, xt, yt, xv, yv, cfg, history)
    fusion = AdaptiveFusion(ft, dann, xs.shape[-1], len(data["classes"])).to(cfg.device)
    supervised(fusion, xt, yt, xv, yv, cfg, "adaptive_fusion", history, probability=True)
    fusion.eval()
    scores, weights = [], []
    with torch.no_grad():
        for batch in np.array_split(data["x_test"][:, -1, :], max(1, math.ceil(len(data["x_test"]) / cfg.batch_size))):
            p, w = fusion(tensor(batch).to(cfg.device), return_weights=True)
            scores.append(p.cpu().numpy())
            weights.append(w.cpu().numpy())
    scores, weights = np.concatenate(scores), np.concatenate(weights)
    np.save(outdir / "expert_weights.npy", weights)
    np.save(outdir / "probabilities.npy", scores)
    torch.save(dict(state_dict=fusion.state_dict(), inputs=xs.shape[-1], hidden=cfg.hidden,
                    classes=data["classes"].tolist(), preprocessor=data["preprocessor"]), outdir / "model.pt")
    save_json(outdir / "history.json", history)
    details = dict(fidelity="verified high-level method; gate/backbone/schedule are GSHP reconstruction choices",
                   source="10.1016/j.enbuild.2024.115007", target_labeled_train=len(yt),
                   target_labeled_validation=len(yv), unlabeled_target_used=False,
                   validation_policy="source validation for pretraining; target validation for FT, DANN and gate",
                   gate="softmax(MLP(concat(x,p_ft,p_dann))); p=sum(weight_i*p_i)",
                   sample_input="18 endpoint values; 30-row history is not used by the classifier",
                   severity_task="omitted: GSHP has class labels but no verified severity labels")
    return dict(predictions=data["classes"][scores.argmax(-1)], scores=scores, details=details)
