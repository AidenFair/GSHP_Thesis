"""CPU-only checks for GRL, source optimization and isolated steady-state windows."""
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
from method import DANN, Reverse, fit_predict, steady_mask


class MethodTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        torch.set_num_threads(1)

    def test_gradient_reversal(self):
        x = torch.tensor([2., -3.], requires_grad=True)
        (Reverse.apply(x, .25).square().sum()).backward()
        self.assertTrue(torch.allclose(x.grad, -.25 * 2 * x.detach()))

    def test_class_and_domain_parameters_receive_training_updates(self):
        model = DANN(18, 16, 6)
        initial_class = model.classifier.weight.detach().clone()
        initial_domain = model.domain[-1].weight.detach().clone()
        optimizer = torch.optim.Adam(model.parameters(), lr=.01)
        source = torch.randn(12, 18)
        target_normal = torch.randn(12, 18) + 1.
        class_loss = F.cross_entropy(model(source), torch.arange(12) % 6)
        features = torch.cat((model.encoder(source), model.encoder(target_normal)))
        domain_loss = F.cross_entropy(model.domain(Reverse.apply(features, .5)),
                                      torch.cat((torch.zeros(12), torch.ones(12))).long())
        optimizer.zero_grad()
        (class_loss + .1 * domain_loss).backward()
        optimizer.step()
        self.assertFalse(torch.equal(initial_class, model.classifier.weight))
        self.assertFalse(torch.equal(initial_domain, model.domain[-1].weight))

    def test_steady_detection_does_not_join_windows(self):
        windows = np.zeros((3, 30, 18), dtype=np.float32)
        windows[1, :, 7] = np.arange(30) * .5
        windows[2, :, 7] = 1000.  # Different day/level, internally constant.
        prep = {"std": [1.] * 18, "mean": [0.] * 18}
        np.testing.assert_array_equal(steady_mask(windows, prep, .1), [True, False, True])
        for i in range(3):
            np.testing.assert_array_equal(steady_mask(windows[i:i + 1], prep, .1),
                                          steady_mask(windows, prep, .1)[i:i + 1])

    def test_saved_checkpoint_matches_final_inference(self):
        rng = np.random.default_rng(4)
        windows = lambda n: rng.normal(size=(n, 30, 18)).astype(np.float32)
        data = dict(x_source=windows(24), y_source=np.tile(np.arange(6), 4),
                    x_source_val=windows(12), y_source_val=np.tile(np.arange(6), 2),
                    x_source_normal=windows(8), x_target_normal=windows(8),
                    x_test=windows(7), classes=np.arange(6), preprocessor={})
        cfg = SimpleNamespace(device="cpu", hidden=16, lr=.01, epochs=1, batch_size=12,
                              max_steps=1, domain_weight=.1, domain_source="normal",
                              steady_threshold=.1, no_steady_filter=True, smoke=True)
        torch.manual_seed(10)
        initial = DANN(18, 16, 6).encoder[0].weight.detach().clone()
        torch.manual_seed(10)
        with tempfile.TemporaryDirectory(prefix="test_checkpoint_", dir=Path(__file__).resolve().parent) as directory:
            result = fit_predict(data, cfg, Path(directory))
            checkpoint = torch.load(Path(directory) / "model.pt", weights_only=True)
            restored = DANN(18, 16, 6)
            restored.load_state_dict(checkpoint["state_dict"])
            restored.eval()
            with torch.no_grad():
                probabilities = restored(torch.from_numpy(data["x_test"][:, -1, :])).softmax(-1).numpy()
            np.testing.assert_allclose(probabilities, result["scores"], rtol=1e-6, atol=1e-7)
            self.assertFalse(torch.equal(initial, checkpoint["state_dict"]["encoder.0.weight"]))


if __name__ == "__main__":
    unittest.main()
