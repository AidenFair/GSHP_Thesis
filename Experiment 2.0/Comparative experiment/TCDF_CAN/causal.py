"""TCDF-style attention, depthwise temporal prediction and PIVM.

Independent implementation of Nauta et al.'s published algorithm. The adaptation
uses batches of individually continuous windows; it never joins disconnected days.
See README for the differences from the original full-day training protocol.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class CausalPredictor(nn.Module):
    def __init__(self, features, layers=3, kernel=3):
        super().__init__()
        self.attention = nn.Parameter(torch.ones(features))
        self.convs = nn.ModuleList([
            nn.Conv1d(features, features, kernel, dilation=2 ** i,
                      groups=features) for i in range(layers)
        ])
        self.activations = nn.ModuleList([nn.PReLU(features) for _ in range(layers - 1)])
        self.mix = nn.Linear(features, features)
        self.readout = nn.Conv1d(features, 1, 1)
        for conv in self.convs:
            nn.init.normal_(conv.weight, 0, .1)

    def forward(self, x):
        h = x.transpose(1, 2) * self.attention.softmax(0)[None, :, None]
        for i, conv in enumerate(self.convs):
            z = conv(F.pad(h, ((conv.kernel_size[0] - 1) * conv.dilation[0], 0)))
            if i == 0:
                h = self.activations[i](z)
            elif i == len(self.convs) - 1:
                h = self.mix((z + h).transpose(1, 2)).transpose(1, 2)
            else:
                h = self.activations[i](z + h)
        return self.readout(h).squeeze(1)


def potential_causes(scores):
    """Attention's large-gap split in TCDF, before permutation validation."""
    order = np.argsort(-scores)
    if len(scores) <= 5:
        return order[scores[order] > 1]
    ranked = scores[order]
    candidates = [(ranked[i] - ranked[i + 1], i)
                  for i in range(len(ranked) - 1)
                  if ranked[i] >= 1 and 0 < i < (len(ranked) - 1) / 2]
    cut = max(candidates, default=(0, 0))[1]
    return order[:cut + 1]


def discover_graph(windows, cfg, outdir, name):
    """Return adjacency[cause,effect] and measured PIVM strength.

    Source or target normal windows ONLY. Within a prediction window the target
    channel is shifted by one step; other channels may carry contemporaneous data,
    matching TCDF's preparedata protocol. No labels enter the predictors.
    """
    from common import save_json
    if getattr(cfg, 'tcdf_max_windows', 4096) < 1 or getattr(cfg, 'tcdf_epochs', 30) < 1:
        raise ValueError('TCDF window limit and epochs must be positive')
    if windows.ndim != 3 or min(windows.shape) < 1 or windows.shape[1] < 2:
        raise ValueError('TCDF needs nonempty windows with at least two time steps')
    rng = np.random.default_rng(cfg.seed)
    cap = 128 if cfg.smoke else getattr(cfg, 'tcdf_max_windows', 4096)
    use = rng.choice(len(windows), min(cap, len(windows)), replace=False)
    raw = np.asarray(windows[use], dtype=np.float32)
    low, high = raw.min(axis=(0, 1)), raw.max(axis=(0, 1))
    raw = (raw - low) / np.maximum(high - low, 1e-6)
    n, length, features = raw.shape
    graph = np.zeros((features, features), dtype=np.float32)
    strength = np.zeros_like(graph)
    report = []
    epochs = min(2, getattr(cfg, 'tcdf_epochs', 30)) if cfg.smoke else getattr(cfg, 'tcdf_epochs', 30)
    significance = getattr(cfg, 'tcdf_significance', .9)
    if not 0 < significance <= 1:
        raise ValueError('tcdf-significance must be in (0,1]')
    batch = min(128, cfg.batch_size)
    for effect in range(features):
        torch.manual_seed(cfg.seed + effect)
        model = CausalPredictor(features).to(cfg.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=.01)
        x = raw.copy()
        y = raw[:, :, effect].copy()
        x[:, 1:, effect] = raw[:, :-1, effect]
        x[:, 0, effect] = 0

        def objective(values):
            total = 0.
            model.eval()
            with torch.no_grad():
                for start in range(0, n, batch):
                    xb = torch.from_numpy(values[start:start + batch]).to(cfg.device)
                    yb = torch.from_numpy(y[start:start + batch]).to(cfg.device)
                    # Ignore padding boundary, which is not observed history.
                    total += float(F.mse_loss(model(xb)[:, 1:], yb[:, 1:], reduction='sum'))
            return total / (n * (length - 1))

        first = objective(x)
        for _ in range(epochs):
            model.train()
            for step, start in enumerate(range(0, n, batch)):
                if cfg.max_steps and step >= cfg.max_steps:
                    break
                ix = rng.choice(n, min(batch, n), replace=False)
                xb = torch.from_numpy(x[ix]).to(cfg.device)
                yb = torch.from_numpy(y[ix]).to(cfg.device)
                optimizer.zero_grad(set_to_none=True)
                loss = F.mse_loss(model(xb)[:, 1:], yb[:, 1:])
                loss.backward()
                optimizer.step()
        ground = objective(x)
        scores = model.attention.detach().cpu().numpy()
        candidates = potential_causes(scores)
        interventions = {}
        for cause in candidates:
            shuffled = x.copy()
            values = shuffled[:, :, cause].reshape(-1).copy()
            rng.shuffle(values)
            shuffled[:, :, cause] = values.reshape(n, length)
            intervention = objective(shuffled)
            interventions[str(int(cause))] = intervention
            improvement = first - ground
            if improvement > 0 and first - intervention <= significance * improvement:
                graph[cause, effect] = 1
                strength[cause, effect] = max(0., (intervention - ground) / max(improvement, 1e-8))
        report.append({'effect': effect, 'initial_loss': first, 'ground_loss': ground,
                       'attention': scores.tolist(), 'intervention_losses': interventions,
                       'validated_causes': np.flatnonzero(graph[:, effect]).tolist()})
        print(f'[{name}] TCDF {effect + 1}/{features}: {int(graph[:, effect].sum())} edges', flush=True)
    save_json(outdir / f'{name}_causal_graph.json', {
        'adjacency_cause_effect': graph.tolist(), 'strength': strength.tolist(),
        'normal_windows_used': n, 'significance': significance,
        'normal_min': low.tolist(), 'normal_max': high.tolist(), 'predictors': report,
        'training_protocol': 'independent continuous windows, not concatenated daily series'})
    return graph, strength


def feature_order(graph, strength):
    """Deterministic graph traversal replacing the paper's manual AHU ordering."""
    weight = np.maximum(strength, strength.T) * np.maximum(graph, graph.T)
    unused, order = set(range(len(graph))), []
    while unused:
        if not order:
            node = max(unused, key=lambda i: (weight[i].sum(), -i))
        else:
            node = max(unused, key=lambda i: (weight[order[-1], i], weight[i].sum(), -i))
        unused.remove(node)
        order.append(node)
    return np.asarray(order, dtype=np.int64)
