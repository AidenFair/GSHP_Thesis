"""TCDF-CAN on GSHP windows: ResNet-18 + spherical clustering + CDD."""
from __future__ import annotations

import math
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from TCDF_CAN.causal import discover_graph, feature_order


def configure(parser):
    parser.add_argument('--tcdf-epochs', type=int, default=30)
    parser.add_argument('--tcdf-max-windows', type=int, default=4096)
    parser.add_argument('--tcdf-significance', type=float, default=.9)
    parser.add_argument('--warmup-epochs', type=int, default=5)
    parser.add_argument('--cdd-weight', type=float, default=.1)
    parser.add_argument('--cluster-distance', type=float, default=.5)
    parser.add_argument('--cluster-min-count', type=int, default=5)
    parser.add_argument('--cluster-max-windows', type=int, default=0,
                        help='0 means all training windows; positive value is an explicit approximation')
    parser.add_argument('--backbone-weights', type=str, default=None,
                        help='Optional local torchvision-compatible ResNet18 state_dict')


class DomainBN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norms = nn.ModuleList([nn.BatchNorm2d(channels), nn.BatchNorm2d(channels)])

    def forward(self, x, domain):
        return self.norms[domain](x)


class ResidualBlock(nn.Module):
    def __init__(self, incoming, outgoing, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(incoming, outgoing, 3, stride, 1, bias=False)
        self.bn1 = DomainBN(outgoing)
        self.conv2 = nn.Conv2d(outgoing, outgoing, 3, 1, 1, bias=False)
        self.bn2 = DomainBN(outgoing)
        self.projection = nn.Conv2d(incoming, outgoing, 1, stride, bias=False) if incoming != outgoing else None
        self.projection_bn = DomainBN(outgoing) if self.projection is not None else None

    def forward(self, x, domain):
        residual = x if self.projection is None else self.projection_bn(self.projection(x), domain)
        h = F.relu(self.bn1(self.conv1(x), domain))
        return F.relu(self.bn2(self.conv2(h), domain) + residual)


class CAN(nn.Module):
    """Standard [2,2,2,2] ResNet18; separate source/target BN statistics."""
    def __init__(self, low, span, order, classes=6, image_size=224):
        super().__init__()
        self.register_buffer('low', torch.as_tensor(low, dtype=torch.float32))
        self.register_buffer('span', torch.as_tensor(span, dtype=torch.float32))
        self.register_buffer('order', torch.as_tensor(order, dtype=torch.long))
        self.image_size = image_size
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = DomainBN(64)
        self.blocks = nn.ModuleList()
        incoming = 64
        for stage, width in enumerate((64, 128, 256, 512)):
            for block in range(2):
                self.blocks.append(ResidualBlock(incoming, width, 2 if stage and block == 0 else 1))
                incoming = width
        self.classifier = nn.Linear(512, classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x, domain=0):
        x = ((x - self.low) / self.span)[:, :, self.order].unsqueeze(1)
        height, width = x.shape[-2:]
        if max(height, width) > self.image_size:
            raise ValueError('Window larger than image canvas')
        top, left = (self.image_size - height) // 2, (self.image_size - width) // 2
        x = F.pad(x, (left, self.image_size - width - left, top, self.image_size - height - top))
        h = F.max_pool2d(F.relu(self.bn1(self.conv1(x.repeat(1, 3, 1, 1)), domain)), 3, 2, 1)
        for block in self.blocks:
            h = block(h, domain)
        feature = F.adaptive_avg_pool2d(h, 1).flatten(1)
        return self.classifier(feature), feature

    def initialize_target_bn(self):
        for module in self.modules():
            if isinstance(module, DomainBN):
                module.norms[1].load_state_dict(module.norms[0].state_dict())

    def load_backbone(self, path):
        original = torch.load(path, map_location='cpu', weights_only=True)
        original = original.get('state_dict', original)
        own = self.state_dict()
        mapping = {'conv1.weight': 'conv1.weight'}
        for key in own:
            if key.startswith('bn1.norms.'):
                mapping[key] = 'bn1.' + key.split('.', 3)[3]
            elif key.startswith('blocks.'):
                pieces = key.split('.')
                block = int(pieces[1])
                stem = f'layer{block // 2 + 1}.{block % 2}.'
                if pieces[2] in ('conv1', 'conv2'):
                    mapping[key] = stem + '.'.join(pieces[2:])
                elif pieces[2] in ('bn1', 'bn2'):
                    mapping[key] = stem + pieces[2] + '.' + '.'.join(pieces[5:])
                elif pieces[2] == 'projection':
                    mapping[key] = stem + 'downsample.0.' + '.'.join(pieces[3:])
                elif pieces[2] == 'projection_bn':
                    mapping[key] = stem + 'downsample.1.' + '.'.join(pieces[5:])
        for key, oldkey in mapping.items():
            if oldkey not in original or original[oldkey].shape != own[key].shape:
                raise ValueError(f'Incompatible backbone weight: {oldkey}')
            own[key] = original[oldkey]
        self.load_state_dict(own)


def contrastive_discrepancy(source, target, ys, yt):
    """CAN CDD = average same-class MMD - average different-class MMD.

    Gaussian kernels at five scales; computation is minibatch-quadratic only.
    Empty classes are omitted rather than treated as zero-distance distributions.
    """
    z = torch.cat((source, target))
    distances = torch.cdist(z, z).square()
    bandwidth = distances.detach().mean().clamp_min(1e-6)
    kernel = sum(torch.exp(-distances / (bandwidth * scale)) for scale in (.25, .5, 1., 2., 4.)) / 5
    n = len(source)
    classes = [int(c) for c in torch.unique(ys) if (yt == c).any()]
    same, different = [], []
    for c in classes:
        si = torch.where(ys == c)[0]
        ss = kernel[si[:, None], si[None, :]].mean()
        for d in classes:
            ti = torch.where(yt == d)[0] + n
            discrepancy = ss + kernel[ti[:, None], ti[None, :]].mean() - 2 * kernel[si[:, None], ti[None, :]].mean()
            (same if c == d else different).append(discrepancy)
    if not same:
        return source.sum() * 0
    return torch.stack(same).mean() - (torch.stack(different).mean() if different else 0.)


def spherical_cluster(source, source_y, target, classes, distance_threshold, minimum):
    def normalize(values):
        return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)
    source, target = normalize(source), normalize(target)
    initial = normalize(np.stack([source[source_y == c].mean(0) for c in classes]))
    centers = initial.copy()
    for _ in range(30):
        labels = np.argmax(target @ centers.T, axis=1)
        updated = np.stack([target[labels == i].sum(0) if np.any(labels == i) else centers[i]
                            for i in range(len(classes))])
        updated = normalize(updated)
        change = np.linalg.norm(updated - centers)
        centers = updated
        if change < 1e-5:
            break
    rows, cols = linear_sum_assignment(1 - centers @ initial.T)
    mapping = np.empty(len(classes), np.int64)
    mapping[rows] = np.asarray(classes)[cols]
    labels = np.argmax(target @ centers.T, axis=1)
    distance = 1 - np.sum(target * centers[labels], axis=1)
    pseudo = mapping[labels]
    keep = distance <= distance_threshold
    for label in classes:
        if np.sum(keep & (pseudo == label)) < minimum:
            keep[pseudo == label] = False
    return pseudo, keep


def _resume_fingerprint(data, cfg, outdir):
    """Bind a checkpoint to its implementation, parameters and input protocol."""
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(json.dumps(vars(cfg), sort_keys=True, default=str).encode('utf-8'))
    protocol = outdir / 'protocol.json'
    if protocol.exists():
        digest.update(protocol.read_bytes())
    else:
        # Direct method calls (including tests) have no common.py protocol file.
        for name in ('x_source', 'y_source', 'x_target', 'x_source_normal', 'x_test'):
            value = np.ascontiguousarray(data[name])
            digest.update(name.encode('utf-8'))
            digest.update(str((value.shape, value.dtype.str)).encode('utf-8'))
            digest.update(memoryview(value).cast('B'))
    return digest.hexdigest()


def _save_training_checkpoint(path, payload):
    """An interrupted write leaves the preceding complete epoch recoverable."""
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def fit_predict(data, cfg, outdir):
    from common import save_json
    started = time.perf_counter()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if cfg.warmup_epochs < 0 or cfg.cdd_weight < 0 or cfg.cluster_min_count < 1 or cfg.cluster_max_windows < 0:
        raise ValueError('Invalid warmup, CDD weight or clustering limits')
    if not 0 <= cfg.cluster_distance <= 2:
        raise ValueError('Cosine-distance threshold must be between 0 and 2')
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    source, target, ys = data['x_source'], data['x_target'], data['y_source']
    classes = np.unique(ys)
    checkpoint_path = outdir / 'training_checkpoint.pt'
    fingerprint = _resume_fingerprint(data, cfg, outdir)
    saved = None
    if checkpoint_path.exists():
        # This is our own local checkpoint; tensors and primitive values only.
        saved = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        if saved.get('version') != 1 or saved.get('fingerprint') != fingerprint:
            raise ValueError('CAN checkpoint does not match the code, configuration or data protocol')
        low = saved['low'].numpy()
        span = saved['span'].numpy()
        order = saved['feature_order'].numpy()
    else:
        graph, strength = discover_graph(data['x_source_normal'], cfg, outdir, 'source')
        order = feature_order(graph, strength)
        # A common affine standardization upstream cancels out in this Min-Max step.
        low = np.minimum(source.min(axis=(0, 1)), target.min(axis=(0, 1)))
        high = np.maximum(source.max(axis=(0, 1)), target.max(axis=(0, 1)))
        span = np.maximum(high - low, 1e-6)
    model = CAN(low, span, order,
                image_size=64 if cfg.smoke else 224).to(cfg.device)
    if saved is None and getattr(cfg, 'backbone_weights', None):
        model.load_backbone(cfg.backbone_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    batch = min(cfg.batch_size, 32)
    warmup = min(1, cfg.warmup_epochs) if cfg.smoke else cfg.warmup_epochs
    history = []
    warmup_history = []
    warmup_completed = main_completed = 0
    target_bn_initialized = False
    si = ti = None
    resumed_training_seconds = 0.
    if saved is not None:
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        warmup_completed = saved['warmup_completed']
        main_completed = saved['main_completed']
        target_bn_initialized = saved['target_bn_initialized']
        history, warmup_history = saved['history'], saved['warmup_history']
        si = saved['source_pool'].numpy() if saved['source_pool'] is not None else None
        ti = saved['target_pool'].numpy() if saved['target_pool'] is not None else None
        resumed_training_seconds = float(saved['accumulated_fit_seconds'])
        # Restore after model construction/loading, which itself consumes RNG.
        rng.bit_generator.state = saved['numpy_generator_state']
        torch.set_rng_state(saved['torch_rng_state'])
        if saved['cuda_rng_states']:
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA checkpoint requires the original CUDA environment')
            torch.cuda.set_rng_state_all(saved['cuda_rng_states'])
        print(f'[TCDF_CAN] resume warmup={warmup_completed}/{warmup}, main={main_completed}/{cfg.epochs}', flush=True)
        del saved

    def checkpoint(stage):
        _save_training_checkpoint(checkpoint_path, {
            'version': 1, 'fingerprint': fingerprint, 'stage': stage,
            'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'warmup_completed': warmup_completed, 'main_completed': main_completed,
            'target_bn_initialized': target_bn_initialized,
            'history': history, 'warmup_history': warmup_history,
            'source_pool': None if si is None else torch.from_numpy(si.copy()),
            'target_pool': None if ti is None else torch.from_numpy(ti.copy()),
            'low': torch.from_numpy(low.copy()), 'span': torch.from_numpy(span.copy()),
            'feature_order': torch.from_numpy(order.copy()),
            'numpy_generator_state': rng.bit_generator.state,
            'torch_rng_state': torch.get_rng_state(),
            'cuda_rng_states': torch.cuda.get_rng_state_all() if str(cfg.device).startswith('cuda') else [],
            'accumulated_fit_seconds': resumed_training_seconds + time.perf_counter() - started})

    def tensor(x):
        return torch.as_tensor(np.ascontiguousarray(x), device=cfg.device)

    def features(x, domain, want_scores=False):
        model.eval()
        result = []
        with torch.no_grad():
            for start in range(0, len(x), batch):
                logits, feat = model(tensor(x[start:start + batch]), domain)
                result.append((logits.softmax(1) if want_scores else feat).cpu().numpy())
        return np.concatenate(result)

    for epoch in range(warmup_completed, warmup):
        model.train()
        order_s = rng.permutation(len(source))
        losses = []
        for step, start in enumerate(range(0, len(source), batch)):
            if cfg.max_steps and step >= cfg.max_steps:
                break
            ix = order_s[start:start + batch]
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(tensor(source[ix]), 0)
            loss = F.cross_entropy(logits, tensor(ys[ix]).long())
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        warmup_completed = epoch + 1
        warmup_history.append({'epoch': warmup_completed, 'loss': float(np.mean(losses))})
        checkpoint('warmup')
        print(f'[TCDF_CAN] warmup {epoch + 1}/{warmup} loss={np.mean(losses):.4f}', flush=True)
    if not target_bn_initialized:
        model.initialize_target_bn()
        target_bn_initialized = True
        cap = min(256, len(target)) if cfg.smoke else cfg.cluster_max_windows
        si = np.arange(len(source))
        ti = np.arange(len(target))
        if cap and len(si) > cap:
            si = np.concatenate([rng.choice(np.flatnonzero(ys == c), min(max(2, cap // len(classes)), np.sum(ys == c)), replace=False) for c in classes])
        if cap and len(ti) > cap:
            ti = rng.choice(len(target), cap, replace=False)
        checkpoint('main')
    epochs = min(cfg.epochs, 2) if cfg.smoke else cfg.epochs
    for epoch in range(main_completed, epochs):
        fs, ft = features(source[si], 0), features(target[ti], 1)
        pseudo, keep = spherical_cluster(fs, ys[si], ft, classes, cfg.cluster_distance,
                                         1 if cfg.smoke else cfg.cluster_min_count)
        eligible = [int(c) for c in classes if np.any(keep & (pseudo == c))]
        source_groups = {int(c): np.flatnonzero(ys == c) for c in classes}
        target_groups = {c: ti[keep & (pseudo == c)] for c in eligible}
        model.train()
        loss_values, cdd_values = [], []
        steps = math.ceil(len(source) / batch)
        if cfg.max_steps:
            steps = min(steps, cfg.max_steps)
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            ix = rng.choice(len(source), min(batch, len(source)), replace=False)
            logits, _ = model(tensor(source[ix]), 0)
            ce = F.cross_entropy(logits, tensor(ys[ix]).long())
            ce.backward()
            cdd = torch.zeros((), device=cfg.device)
            if eligible:
                chosen = rng.choice(eligible, min(4, len(eligible)), replace=False)
                per_class = max(2, batch // len(chosen))
                js = np.concatenate([rng.choice(source_groups[c], per_class) for c in chosen])
                jt = np.concatenate([rng.choice(target_groups[c], per_class) for c in chosen])
                ls, hs = model(tensor(source[js]), 0)
                lt, ht = model(tensor(target[jt]), 1)
                labels = tensor(np.repeat(chosen, per_class)).long()
                # Both penultimate representation and final classifier layer are aligned.
                cdd = contrastive_discrepancy(hs, ht, labels, labels) + contrastive_discrepancy(ls, lt, labels, labels)
                (cfg.cdd_weight * cdd).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            loss_values.append(float(ce.detach()))
            cdd_values.append(float(cdd.detach()))
        row = {'epoch': epoch + 1, 'ce': float(np.mean(loss_values)), 'cdd': float(np.mean(cdd_values)),
               'accepted_target': int(keep.sum()), 'accepted_classes': eligible}
        history.append(row)
        main_completed = epoch + 1
        checkpoint('main')
        save_json(outdir / 'training_history.json', history)
        print(f'[TCDF_CAN] {epoch + 1}/{epochs} CE={row["ce"]:.4f} CDD={row["cdd"]:.4f} target={row["accepted_target"]}', flush=True)
    scores = features(data['x_test'], 1, True)
    torch.save({'state_dict': model.cpu().state_dict(), 'image_size': model.image_size,
                'features': data['features'], 'feature_order': order.tolist(),
                'preprocessor': data.get('preprocessor'), 'classes': classes.tolist()}, outdir / 'model.pt')
    save_json(outdir / 'feature_order.json', {'indices': order.tolist(),
              'names': [data['features'][i] for i in order], 'method': 'deterministic weighted causal-graph traversal'})
    return {'predictions': scores.argmax(1), 'scores': scores,
            'details': {'implementation': 'paper-method adaptation', 'target_fault_labels_used': 0,
                        'cluster_source_windows': len(si), 'cluster_target_windows': len(ti),
                        'image_size': model.image_size, 'training_batch_size': batch,
                        'initial_weights': cfg.backbone_weights or 'random', 'epochs': epochs,
                        'resumed_training_seconds': resumed_training_seconds,
                        'checkpoint': str(checkpoint_path)}}
