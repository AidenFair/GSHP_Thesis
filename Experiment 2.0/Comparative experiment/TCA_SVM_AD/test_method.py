"""Small mathematical/algorithmic checks, independent of experimental accuracy."""
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # reuse the existing llm/CUDA package paths, no new environment
import numpy as np
from sklearn.metrics.pairwise import rbf_kernel
from method import BinarySVMAD, KernelTCA, fit_predict, predict_saved


class MethodTests(unittest.TestCase):
    def test_tca_constraint_and_inductive_projection(self):
        rng = np.random.default_rng(11)
        xs = rng.normal(size=(30, 5))
        xt = rng.normal(0.5, 1.2, size=(35, 5))
        model = KernelTCA(7).fit(xs, xt)
        kernel = rbf_kernel(model.reference_, gamma=model.gamma_)
        centered = kernel - kernel.mean(axis=1, keepdims=True)
        b = centered @ centered.T
        np.testing.assert_allclose(model.projection_.T @ b @ model.projection_, np.eye(7), atol=1e-7)
        np.testing.assert_allclose(model.transform(model.reference_), kernel @ model.projection_, atol=1e-10)
        self.assertEqual(model.transform(rng.normal(size=(4, 5))).shape, (4, 7))

    def test_svm_ad_retains_source_and_stable_pseudo_labels(self):
        rng = np.random.default_rng(3)
        xs = np.r_[rng.normal(-1, 0.5, (30, 2)), rng.normal(1, 0.5, (30, 2))]
        ys = np.r_[np.full(30, -1), np.full(30, 1)]
        xt = rng.normal(0, 0.7, (100, 2))
        model = BinarySVMAD(c=1, gamma=0.3, rho=2, kappa=3, max_iterations=5).fit(xs, ys, xt)
        self.assertGreater(len(model.history_), 0)
        self.assertGreater(model.source_remaining_.sum(), 0)
        remaining = [60] + [row["source_remaining"] for row in model.history_]
        self.assertTrue(all(a > b for a, b in zip(remaining, remaining[1:])))
        self.assertTrue(np.isfinite(model.decision_function(xt)).all())

    def test_pipeline_has_no_target_labels(self):
        rng = np.random.default_rng(7)
        ys = np.tile(np.arange(6), 12)
        source = rng.normal(0, 0.2, (len(ys), 30, 18)).astype("float32")
        source[:, :, :6] += np.eye(6)[ys, None, :] * 3
        target = source[:60] + 0.1
        data = {"x_source": source, "y_source": ys,
                "x_target": target, "x_test": target[:8]}
        cfg = SimpleNamespace(seed=7, smoke=True, max_steps=2)
        with tempfile.TemporaryDirectory() as directory:
            result = fit_predict(data, cfg, Path(directory))
            self.assertEqual(result["predictions"].shape, (8,))
            self.assertEqual(result["details"]["target_labels_used"], 0)
            self.assertTrue((Path(directory) / "model.joblib").is_file())
            np.testing.assert_array_equal(predict_saved(Path(directory) / "model.joblib", data["x_test"]),
                                          result["predictions"])


if __name__ == "__main__":
    unittest.main()
