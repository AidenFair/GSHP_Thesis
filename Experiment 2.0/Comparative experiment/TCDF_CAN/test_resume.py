"""Exact epoch-resume parity, tested without GPU or long training."""
from argparse import Namespace
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # Select this project's existing dependencies before importing torch.
import numpy as np
import torch
from torch import nn
from TCDF_CAN import method


class TinyCAN(nn.Module):
    """A stochastic backbone makes restoring Torch RNG necessary for equality."""
    def __init__(self, low, span, order, classes=2, image_size=224):
        super().__init__()
        self.image_size = image_size
        self.register_buffer('low', torch.as_tensor(low))
        self.register_buffer('span', torch.as_tensor(span))
        self.register_buffer('order', torch.as_tensor(order))
        self.register_buffer('bn_initializations', torch.tensor(0))
        self.encoder = nn.Linear(6, 8)
        self.bn = nn.ModuleList([nn.BatchNorm1d(8), nn.BatchNorm1d(8)])
        self.dropout = nn.Dropout(.2)
        self.classifier = nn.Linear(8, classes)

    def forward(self, x, domain=0):
        x = ((x - self.low) / self.span)[:, :, self.order].flatten(1)
        feature = self.dropout(torch.relu(self.bn[domain](self.encoder(x))))
        return self.classifier(feature), feature

    def initialize_target_bn(self):
        self.bn[1].load_state_dict(self.bn[0].state_dict())
        self.bn_initializations += 1


def fixture():
    rng = np.random.default_rng(83)
    data = {'x_source': rng.normal(size=(16, 3, 2)).astype(np.float32),
            'y_source': np.tile(np.array([0, 1]), 8),
            'x_target': rng.normal(size=(20, 3, 2)).astype(np.float32),
            'x_source_normal': rng.normal(size=(6, 3, 2)).astype(np.float32),
            'x_test': rng.normal(size=(6, 3, 2)).astype(np.float32),
            'features': ['a', 'b']}
    cfg = Namespace(seed=19, warmup_epochs=2, epochs=2, cdd_weight=.1,
                    cluster_min_count=1, cluster_max_windows=12, cluster_distance=2.,
                    device='cpu', smoke=False, lr=.003, batch_size=4,
                    max_steps=2, backbone_weights=None)
    return data, cfg


def fake_graph(windows, cfg, outdir, name):
    graph = np.eye(windows.shape[-1], dtype=np.float32)
    return graph, graph.copy()


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory(prefix='resume_test_', dir=Path(__file__).resolve().parent)
        self.root = Path(self.temp.name)
        self.model_patch = patch.object(method, 'CAN', TinyCAN)
        self.graph_patch = patch.object(method, 'discover_graph', fake_graph)
        self.model_patch.start(); self.graph_patch.start()

    def tearDown(self):
        self.model_patch.stop(); self.graph_patch.stop()
        self.temp.cleanup()
        torch.set_num_threads(self.threads)

    def compare_resume(self, stage):
        data, cfg = fixture()
        complete = self.root / 'uninterrupted'
        interrupted = self.root / 'interrupted'
        expected = method.fit_predict(data, cfg, complete)
        original_save = method._save_training_checkpoint

        def save_then_interrupt(path, payload):
            original_save(path, payload)
            completed = payload['warmup_completed'] if stage == 'warmup' else payload['main_completed']
            if payload['stage'] == stage and completed == 1:
                raise RuntimeError('simulated process interruption after committed epoch')

        with patch.object(method, '_save_training_checkpoint', save_then_interrupt):
            with self.assertRaisesRegex(RuntimeError, 'simulated process interruption'):
                method.fit_predict(data, cfg, interrupted)
        resumed = method.fit_predict(data, cfg, interrupted)
        np.testing.assert_array_equal(expected['predictions'], resumed['predictions'])
        np.testing.assert_array_equal(expected['scores'], resumed['scores'])
        wanted = torch.load(complete / 'model.pt', weights_only=True)['state_dict']
        actual = torch.load(interrupted / 'model.pt', weights_only=True)['state_dict']
        self.assertEqual(set(wanted), set(actual))
        for key in wanted:
            self.assertTrue(torch.equal(wanted[key], actual[key]), key)
        self.assertEqual(actual['bn_initializations'].item(), 1)
        self.assertGreater(resumed['details']['resumed_training_seconds'], 0)
        ckpt = torch.load(interrupted / 'training_checkpoint.pt', weights_only=True)
        self.assertEqual(ckpt['warmup_completed'], cfg.warmup_epochs)
        self.assertEqual(ckpt['main_completed'], cfg.epochs)
        self.assertEqual(len(ckpt['history']), cfg.epochs)
        self.assertGreaterEqual(ckpt['accumulated_fit_seconds'], resumed['details']['resumed_training_seconds'])

    def test_resume_after_warmup_epoch_is_exact(self):
        self.compare_resume('warmup')

    def test_resume_after_main_epoch_is_exact(self):
        self.compare_resume('main')

    def test_changed_configuration_or_data_is_rejected(self):
        data, cfg = fixture()
        out = self.root / 'fingerprint'
        method.fit_predict(data, cfg, out)
        changed = Namespace(**vars(cfg)); changed.lr *= 2
        with self.assertRaisesRegex(ValueError, 'does not match'):
            method.fit_predict(data, changed, out)
        data['x_source'][0, 0, 0] += 1
        with self.assertRaisesRegex(ValueError, 'does not match'):
            method.fit_predict(data, cfg, out)


if __name__ == '__main__':
    unittest.main()
