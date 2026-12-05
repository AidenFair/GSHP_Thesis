"""Check mathematical mechanisms, not diagnosis accuracy of a short smoke run."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # initializes the existing project-local dependencies
import numpy as np
import torch
from TCDF_CAN.causal import CausalPredictor
from TCDF_CAN.method import contrastive_discrepancy, spherical_cluster
from Graph_UDA.method import collapse_graph, GraphEncoder, NormalReference, signed_scale, signed_scale_fit


class MechanismTests(unittest.TestCase):
    def test_contrastive_alignment_prefers_matching_classes(self):
        source = torch.tensor([[-2., 0.], [-2., .1], [2., 0.], [2., .1]], requires_grad=True)
        labels = torch.tensor([0, 0, 1, 1])
        matched = contrastive_discrepancy(source, source + .01, labels, labels)
        mismatched = contrastive_discrepancy(source, source + .01, labels, 1 - labels)
        self.assertLess(float(matched.detach()), float(mismatched.detach()))
        matched.backward()
        self.assertTrue(torch.isfinite(source.grad).all())

    def test_spherical_clusters_keep_source_class_identity(self):
        source = np.asarray([[1., 0], [.99, .01], [0, 1], [.01, .99]])
        labels = np.array([0, 0, 1, 1])
        target = source[[2, 3, 0, 1]]
        pseudo, keep = spherical_cluster(source, labels, target, [0, 1], .5, 1)
        np.testing.assert_array_equal(pseudo, [1, 1, 0, 0])
        self.assertTrue(keep.all())

    def test_temporal_predictor_cannot_read_future(self):
        torch.manual_seed(0)
        model = CausalPredictor(4).eval()
        a = torch.randn(2, 30, 4)
        b = a.clone()
        b[:, 20:] += 100
        torch.testing.assert_close(model(a)[:, :20], model(b)[:, :20])

    def test_removed_middle_node_keeps_causal_path(self):
        parent = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=np.float32)
        adjacency = collapse_graph(parent, [True, False, True])
        self.assertGreater(adjacency[0, 2], 0)
        self.assertEqual(adjacency[1].sum(), 0)

    def test_removed_graph_nodes_cannot_change_prediction(self):
        model = GraphEncoder(30).eval()
        mask = torch.tensor([[1., 0., 1.]])
        adjacency = torch.tensor(collapse_graph(np.ones((3, 3)), mask[0].bool().numpy()))[None]
        a = torch.randn(1, 30, 3)
        b = a.clone()
        b[:, :, 1] += 1e5
        torch.testing.assert_close(model(a, adjacency, mask)[0], model(b, adjacency, mask)[0])

    def test_strict_majority_abnormal_rule(self):
        normal = np.zeros((1, 30, 2), dtype=np.float32)
        reference = NormalReference(normal, [0], 1, 0)
        value = normal.copy()
        value[:, :15, 1] = 1
        self.assertFalse(reference.residuals_and_mask(value)[1][0, 1])
        value[:, 15, 1] = 1
        self.assertTrue(reference.residuals_and_mask(value)[1][0, 1])

    def test_signed_scaling_preserves_small_negative_fault(self):
        values = np.array([[[-1.], [100.]]], dtype=np.float32)
        scaled = signed_scale(values, *signed_scale_fit(values))
        np.testing.assert_allclose(scaled, [[[-1.], [1.]]])


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
