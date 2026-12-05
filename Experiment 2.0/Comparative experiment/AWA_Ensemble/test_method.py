"""CPU-only checks for optimization, gradient reversal and frozen-expert fusion."""
import copy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # activates the existing project dependencies
import numpy as np
import torch
from torch.nn import functional as F
from method import AdaptiveFusion, Expert, Reverse, fit_predict, supervised


class MethodTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        torch.set_num_threads(1)

    def test_gradient_reversal_changes_only_backward_sign(self):
        x = torch.tensor([2., -3.], requires_grad=True)
        y = Reverse.apply(x, .4)
        self.assertTrue(torch.equal(x, y))
        (y.square().sum()).backward()
        self.assertTrue(torch.allclose(x.grad, -.4 * 2 * x.detach()))

    def test_source_training_updates_parameters(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(48, 18)).astype(np.float32)
        y = (x[:, 0] > 0).astype(np.int64)
        xv = rng.normal(size=(16, 18)).astype(np.float32)
        yv = (xv[:, 0] > 0).astype(np.int64)
        cfg = SimpleNamespace(device="cpu", lr=.01, epochs=3, batch_size=16, max_steps=2)
        model = Expert(18, 16, 6)
        initial = copy.deepcopy(model.state_dict())
        history = []
        supervised(model, x, y, xv, yv, cfg, "unit_source", history)
        self.assertEqual(len(history), cfg.epochs)
        self.assertTrue(any(not torch.equal(initial[k], v) for k, v in model.state_dict().items()))
        self.assertTrue(np.isfinite([r["train_loss"] for r in history]).all())

    def test_saved_final_checkpoint_reproduces_predictions_and_contains_trained_experts(self):
        rng = np.random.default_rng(3)
        windows = lambda n: rng.normal(size=(n, 30, 18)).astype(np.float32)
        data = dict(x_source=windows(24), y_source=np.tile(np.arange(6), 4),
                    x_source_val=windows(12), y_source_val=np.tile(np.arange(6), 2),
                    x_target_labeled=windows(12), y_target_labeled=np.tile(np.arange(6), 2),
                    x_target_val=windows(6), y_target_val=np.arange(6),
                    x_test=windows(7), classes=np.arange(6), preprocessor={})
        cfg = SimpleNamespace(device="cpu", hidden=16, lr=.01, epochs=1, batch_size=12,
                              max_steps=1, domain_weight=.1, target_weight=1.)
        torch.manual_seed(10)
        initial = Expert(18, 16, 6).encoder[0].weight.detach().clone()
        torch.manual_seed(10)
        with tempfile.TemporaryDirectory(prefix="test_checkpoint_", dir=Path(__file__).resolve().parent) as directory:
            result = fit_predict(data, cfg, Path(directory))
            checkpoint = torch.load(Path(directory) / "model.pt", weights_only=True)
            restored = AdaptiveFusion(Expert(18, 16, 6), Expert(18, 16, 6), 18, 6)
            restored.load_state_dict(checkpoint["state_dict"])
            restored.eval()
            with torch.no_grad():
                probabilities = restored(torch.from_numpy(data["x_test"][:, -1, :])).numpy()
            np.testing.assert_allclose(probabilities, result["scores"], rtol=1e-6, atol=1e-7)
            self.assertFalse(torch.equal(initial, checkpoint["state_dict"]["ft.encoder.0.weight"]))
            self.assertFalse(torch.equal(initial, checkpoint["state_dict"]["dann.encoder.0.weight"]))

    def test_fusion_is_sample_dependent_and_gate_training_preserves_experts(self):
        ft, dann = Expert(18, 16, 6), Expert(18, 16, 6)
        with torch.no_grad():
            ft.classifier.weight.zero_()
            dann.classifier.weight.zero_()
            ft.classifier.bias.copy_(torch.tensor([2., -1., 0., 0., 0., 0.]))
            dann.classifier.bias.copy_(torch.tensor([-1., 2., 0., 0., 0., 0.]))
        fusion = AdaptiveFusion(ft, dann, 18, 6)
        # A controlled non-constant gate verifies sample conditioning directly.
        with torch.no_grad():
            for layer in (fusion.gate[0], fusion.gate[2]):
                layer.weight.zero_()
                layer.bias.zero_()
            fusion.gate[0].weight[0, 0] = 1.
            fusion.gate[2].weight[0, 0] = 1.
        x = torch.zeros(2, 18)
        x[:, 0] = torch.tensor([0., 2.])
        p, weights = fusion(x, return_weights=True)
        self.assertTrue(torch.allclose(p.sum(-1), torch.ones(2)))
        self.assertTrue(torch.allclose(weights.sum(-1), torch.ones(2)))
        self.assertFalse(torch.allclose(weights[0], weights[1]))
        before_ft, before_dann = copy.deepcopy(ft.state_dict()), copy.deepcopy(dann.state_dict())
        before_gate = copy.deepcopy(fusion.gate.state_dict())
        optimizer = torch.optim.Adam(fusion.gate.parameters(), lr=.01)
        optimizer.zero_grad()
        F.nll_loss(fusion(x).log(), torch.tensor([0, 1])).backward()
        optimizer.step()
        for expert, before in ((ft, before_ft), (dann, before_dann)):
            self.assertTrue(all(not parameter.requires_grad and parameter.grad is None for parameter in expert.parameters()))
            self.assertTrue(all(torch.equal(before[k], v) for k, v in expert.state_dict().items()))
        self.assertTrue(any(not torch.equal(before_gate[k], v) for k, v in fusion.gate.state_dict().items()))


if __name__ == "__main__":
    unittest.main()
