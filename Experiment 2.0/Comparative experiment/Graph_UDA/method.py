"""Fault-specific TCDF graphs, signed baseline residuals, GCN and linear MMD."""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
from TCDF_CAN.causal import discover_graph


def configure(parser):
    parser.add_argument('--tcdf-epochs', type=int, default=30)
    parser.add_argument('--tcdf-max-windows', type=int, default=4096)
    parser.add_argument('--tcdf-significance', type=float, default=.9)
    parser.add_argument('--operation-modes', type=int, default=3)
    parser.add_argument('--rf-threshold', type=float, default=.01)
    parser.add_argument('--rf-max-windows', type=int, default=20000)
    parser.add_argument('--normal-bank-size', type=int, default=2048)
    parser.add_argument('--mmd-weight', type=float, default=.1)
    parser.add_argument('--disturbance-indices', default='6,8',
                        help='GSHP adaptation: entering chilled/condenser water temperatures')


class NormalReference:
    """Match operating conditions to TRAINING normal windows only.

    The paper has paired baseline runs; GSHP does not. Nearest normal references
    are a declared data adaptation, not claimed to be measured counterfactuals.
    """
    def __init__(self, normal, indices, limit, seed):
        rng = np.random.default_rng(seed)
        ix = rng.choice(len(normal), min(limit, len(normal)), replace=False)
        self.bank = np.asarray(normal[ix], dtype=np.float32)
        self.indices = indices
        coordinates = self.bank[:, :, indices].mean(1)
        self.low = coordinates.min(0)
        self.span = np.maximum(coordinates.max(0) - self.low, 1e-6)
        self.search = NearestNeighbors(n_neighbors=1).fit((coordinates - self.low) / self.span)

    def match(self, windows):
        coords = (windows[:, :, self.indices].mean(1) - self.low) / self.span
        index = self.search.kneighbors(coords, return_distance=False)[:, 0]
        return self.bank[index]

    def residuals_and_mask(self, windows):
        reference = self.match(windows)
        mu, sigma = reference.mean(1), np.maximum(reference.std(1), 1e-6)
        # Strict majority, and strict outside: exactly half is not abnormal.
        mask = (np.abs(windows - mu[:, None, :]) > 2 * sigma[:, None, :]).mean(1) > .5
        return windows - reference, mask


def signed_scale_fit(*arrays):
    positive = np.maximum.reduce([np.maximum(a, 0).max(axis=(0, 1)) for a in arrays])
    negative = np.maximum.reduce([np.maximum(-a, 0).max(axis=(0, 1)) for a in arrays])
    return np.maximum(positive, 1e-6), np.maximum(negative, 1e-6)


def signed_scale(array, positive, negative):
    return (array / np.where(array >= 0, positive, negative)).astype(np.float32)


def collapse_graph(parent, keep):
    """Retain active nodes, bridging paths whose intermediate nodes were removed."""
    keep = np.asarray(keep, bool)
    edges = parent.astype(bool).copy()
    for node in np.flatnonzero(~keep):
        incoming, outgoing = edges[:, node].copy(), edges[node, :].copy()
        edges |= incoming[:, None] & outgoing[None, :]
        edges[node, :] = False
        edges[:, node] = False
    edges &= keep[:, None] & keep[None, :]
    # Spectral GCN uses an undirected operator; preserve causal direction in saved parent graph.
    adjacency = (edges | edges.T).astype(np.float32)
    adjacency[np.diag_indices(len(parent))] = keep.astype(np.float32)
    degree = adjacency.sum(1)
    inv = np.zeros_like(degree)
    inv[degree > 0] = degree[degree > 0] ** -.5
    return adjacency * inv[:, None] * inv[None, :]


class GraphEncoder(nn.Module):
    def __init__(self, window, classes=6):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(window, 64), nn.Linear(64, 64), nn.Linear(64, 64)])
        self.classifier = nn.Linear(64, classes)

    def forward(self, values, adjacency, mask):
        h = values.transpose(1, 2) * mask[:, :, None]
        for layer in self.layers:
            h = F.relu(layer(torch.bmm(adjacency, h))) * mask[:, :, None]
        embedding = h.sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        return self.classifier(embedding), embedding


def source_feature_masks(source, labels, normal, cfg, disturbance):
    rng = np.random.default_rng(cfg.seed)
    baseline_coordinates = normal[:, :, disturbance].mean(1)
    low, span = baseline_coordinates.min(0), np.maximum(np.ptp(baseline_coordinates, axis=0), 1e-6)
    n_modes = min(cfg.operation_modes, len(normal))
    clustering = KMeans(n_clusters=n_modes, random_state=cfg.seed, n_init=10)
    clustering.fit((baseline_coordinates - low) / span)
    modes = clustering.predict((source[:, :, disturbance].mean(1) - low) / span)
    normal_modes = clustering.labels_
    masks, feature_scores = {}, {}
    limit = 64 if cfg.smoke else cfg.rf_max_windows
    features = source.shape[2]
    for mode in range(n_modes):
        healthy = normal[normal_modes == mode]
        if not len(healthy):
            healthy = normal
        for label in np.unique(labels):
            if label == 0:
                continue
            ix = np.flatnonzero((labels == label) & (modes == mode))
            fallback = len(ix) == 0
            if fallback:
                ix = np.flatnonzero(labels == label)
            if limit and len(ix) > limit:
                ix = rng.choice(ix, limit, replace=False)
            hi = rng.choice(len(healthy), min(len(healthy), len(ix)), replace=False)
            fault, healthy_subset = source[ix], healthy[hi]
            x = np.concatenate((fault, healthy_subset))
            y = np.r_[np.ones(len(fault)), np.zeros(len(healthy_subset))]
            low_rf = x.min(axis=(0, 1))
            span_rf = np.maximum(np.ptp(x, axis=(0, 1)), 1e-6)
            x = ((x - low_rf) / span_rf).reshape(len(x), -1)
            rf = RandomForestClassifier(n_estimators=8 if cfg.smoke else 100, max_depth=12,
                                        min_samples_leaf=2, class_weight='balanced',
                                        random_state=cfg.seed, n_jobs=1)
            rf.fit(x, y)
            importance = rf.feature_importances_.reshape(source.shape[1], features).sum(0)
            masks[(mode, int(label))] = importance > cfg.rf_threshold
            feature_scores[f'{mode}:{int(label)}'] = {'importance': importance.tolist(),
                                                     'selected': np.flatnonzero(importance > cfg.rf_threshold).tolist(),
                                                     'used_all_modes_fallback': fallback,
                                                     'fault_samples': len(fault), 'normal_samples': len(healthy_subset)}
    source_mask = np.ones((len(source), features), dtype=bool)
    for i, (mode, label) in enumerate(zip(modes, labels)):
        if label != 0:
            source_mask[i] = masks[(int(mode), int(label))]
    state = {'disturbance_indices': disturbance, 'disturbance_min': low.tolist(),
             'disturbance_span': span.tolist(), 'centers': clustering.cluster_centers_.tolist(),
             'rf_threshold': cfg.rf_threshold, 'case_features': feature_scores}
    return source_mask, state


def fit_predict(data, cfg, outdir):
    from common import save_json
    if min(cfg.operation_modes, cfg.rf_max_windows, cfg.normal_bank_size) < 1:
        raise ValueError('Operation modes, RF limit and normal bank size must be positive')
    if cfg.mmd_weight < 0 or not 0 <= cfg.rf_threshold < 1:
        raise ValueError('MMD weight must be nonnegative and RF threshold in [0,1)')
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    source, target, ys = data['x_source'], data['x_target'], data['y_source']
    normal_s, normal_t = data['x_source_normal'], data['x_target_normal']
    disturbance = [int(i) for i in cfg.disturbance_indices.split(',')]
    if not disturbance or min(disturbance) < 0 or max(disturbance) >= source.shape[2]:
        raise ValueError('Invalid disturbance indices')
    parent_s, _ = discover_graph(normal_s, cfg, outdir, 'source')
    parent_t, _ = discover_graph(normal_t, cfg, outdir, 'target')
    cap = 64 if cfg.smoke else cfg.normal_bank_size
    ref_s = NormalReference(normal_s, disturbance, cap, cfg.seed)
    ref_t = NormalReference(normal_t, disturbance, cap, cfg.seed + 1)
    source_masks, mask_state = source_feature_masks(source, ys, normal_s, cfg, disturbance)

    def prepare(windows, reference):
        residuals, masks = [], []
        for start in range(0, len(windows), 2048):
            residual, mask = reference.residuals_and_mask(windows[start:start + 2048])
            residuals.append(residual)
            masks.append(mask)
        return np.concatenate(residuals), np.concatenate(masks)

    rs, normal_mask = prepare(source, ref_s)
    rt, target_masks = prepare(target, ref_t)
    # The AHU paper classified faults. Our task additionally contains healthy label 0.
    source_masks[ys == 0] = normal_mask[ys == 0]
    pos, neg = signed_scale_fit(rs, rt)
    rs, rt = signed_scale(rs, pos, neg), signed_scale(rt, pos, neg)
    model = GraphEncoder(source.shape[1]).to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    batch = cfg.batch_size
    caches = [{}, {}]

    def batch_graph(x, masks, indices, domain):
        selected = masks[indices]
        matrices = []
        cache = caches[domain]
        for mask in selected:
            key = mask.tobytes()
            if key not in cache:
                cache[key] = collapse_graph(parent_s if domain == 0 else parent_t, mask)
            matrices.append(cache[key])
        return (torch.as_tensor(np.ascontiguousarray(x[indices]), device=cfg.device),
                torch.as_tensor(np.stack(matrices), device=cfg.device),
                torch.as_tensor(selected, dtype=torch.float32, device=cfg.device))

    history = []
    epochs = min(cfg.epochs, 2) if cfg.smoke else cfg.epochs
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(source))
        losses, mmds = [], []
        for step, start in enumerate(range(0, len(source), batch)):
            if cfg.max_steps and step >= cfg.max_steps:
                break
            si = order[start:start + batch]
            ti = rng.choice(len(target), len(si), replace=len(si) > len(target))
            optimizer.zero_grad(set_to_none=True)
            logits, fs = model(*batch_graph(rs, source_masks, si, 0))
            _, ft = model(*batch_graph(rt, target_masks, ti, 1))
            ce = F.cross_entropy(logits, torch.as_tensor(ys[si], device=cfg.device).long())
            # Eq.(5) uses squared distance between embedding means (linear MMD).
            mmd = (fs.mean(0) - ft.mean(0)).square().sum()
            loss = ce + cfg.mmd_weight * mmd
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            losses.append(float(ce.detach()))
            mmds.append(float(mmd.detach()))
        row = {'epoch': epoch + 1, 'ce': float(np.mean(losses)), 'linear_mmd': float(np.mean(mmds))}
        history.append(row)
        print(f'[Graph_UDA] {epoch + 1}/{epochs} CE={row["ce"]:.4f} MMD={row["linear_mmd"]:.4f}', flush=True)
        save_json(outdir / 'training_history.json', history)
    rx, test_mask = prepare(data['x_test'], ref_t)
    rx = signed_scale(rx, pos, neg)
    model.eval()
    scores = []
    with torch.no_grad():
        for start in range(0, len(rx), batch):
            ix = np.arange(start, min(start + batch, len(rx)))
            logits, _ = model(*batch_graph(rx, test_mask, ix, 1))
            scores.append(logits.softmax(1).cpu().numpy())
    scores = np.concatenate(scores)
    save_json(outdir / 'source_feature_selection.json', mask_state)
    save_json(outdir / 'graph_diagnostics.json', {
        'source_active_nodes_mean': float(source_masks.sum(1).mean()),
        'target_adaptation_active_nodes_mean': float(target_masks.sum(1).mean()),
        'test_active_nodes_mean': float(test_mask.sum(1).mean()),
        'target_adaptation_empty_graphs': int((target_masks.sum(1) == 0).sum()),
        'test_empty_graphs': int((test_mask.sum(1) == 0).sum()),
        'signed_positive_max': pos.tolist(), 'signed_negative_max': neg.tolist(),
        'normal_reference_matching': 'nearest training normal window by entering-water temperature means'})
    torch.save({'state_dict': model.cpu().state_dict(), 'source_parent': parent_s,
                'target_parent': parent_t, 'source_normal_bank': ref_s.bank,
                'target_normal_bank': ref_t.bank, 'disturbance_indices': disturbance,
                'signed_positive_max': pos, 'signed_negative_max': neg,
                'features': data['features'], 'preprocessor': data.get('preprocessor')}, outdir / 'model.pt')
    return {'predictions': scores.argmax(1), 'scores': scores,
            'details': {'implementation': 'paper-method adaptation', 'target_fault_labels_used': 0,
                        'target_known_normal_windows': len(normal_t), 'target_normal_bank': len(ref_t.bank),
                        'epochs': epochs, 'baseline_pairing': 'nearest normal training window'}}
