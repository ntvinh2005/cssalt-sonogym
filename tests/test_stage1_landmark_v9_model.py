import unittest

import numpy as np
import torch

from workflows.multi_anatomy.stage1_landmark_v9_model import (
    PartEmbedding, decode, instance_loss, labeled_groups, supervision,
)


class PartEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.xyz = np.array([[0, 0, 0], [0, 1, 0], [6, 0, 0], [7, 0, 0], [18, 1, 0],
                             [18, 2, 0], [8, 0, 0], [7, 2, 0]], np.float32)
        self.instance = np.array([7, 7, 7, 7, 8, 8, -1, -1])
        self.part = np.array([1, 1, 1, 1, 1, 1, -1, 3])
        self.cfg = {"pull_margin": .23, "push_distance": 1.65, "regularization_weight": .001,
                    "hard_pair_weight": .25, "semantic_min_probability": .6, "minimum_measured_cluster": 2}

    def rows(self, ids):
        return [tuple(v if isinstance(v, int) else torch.from_numpy(v) for v in row)
                for row in supervision(self.xyz, ids, self.part, 12, 61)]

    def test_anonymous_labels_preserve_loss_and_unknown_points_have_zero_gradient(self):
        embedding = torch.tensor(self.xyz / 24, requires_grad=True)
        loss, _ = instance_loss(embedding, self.rows(self.instance), self.cfg)
        shuffled_ids = np.where(self.instance == 7, 108, np.where(self.instance == 8, 90, -1))
        renamed, _ = instance_loss(embedding, self.rows(shuffled_ids), self.cfg)
        torch.testing.assert_close(loss, renamed)
        loss.backward()
        self.assertTrue(torch.all(embedding.grad[6:] == 0))
        self.assertGreater(float(embedding.grad[:6].abs().sum()), 0)

    def test_decoder_links_disconnected_embeddings_separating_semantics_and_abstaining(self):
        embedding = np.array([[0., 0.], [.04, 0.], [.07, 0.], [.11, 0.], [.9, 0.], [.98, 0.],
                              [0., 0.], [.03, 0.]])
        probability = np.eye(4)[[1, 1, 1, 1, 1, 1, 0, 3]]
        modes = decode(embedding, probability, self.cfg, [.2])
        labels = modes[.2]
        self.assertEqual(labels[0], labels[3])
        self.assertNotEqual(labels[0], labels[4])
        np.testing.assert_array_equal(labels[6:], [-1, -1])
        sizes = sorted(len(r["vertices"]) for r in labeled_groups(labels, probability.argmax(1)))
        self.assertEqual(sizes, [2, 4])

    def test_head_outputs_all_measured_rows(self):
        model = PartEmbedding()
        out = model(torch.from_numpy(self.xyz), torch.zeros(8, 56), torch.zeros(8, 4))
        self.assertEqual(tuple(out.shape), (8, 8))
        self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
