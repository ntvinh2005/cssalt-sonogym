import unittest

import numpy as np
import torch

from workflows.multi_anatomy.stage1_landmark_v51_model import semantic_loss
from workflows.multi_anatomy.stage1_landmark_v92_semantic import (
    ExpandedSemantics, abstain, basic_metrics, calibrate, foreground,
)


class SemanticForegroundTests(unittest.TestCase):
    def test_only_supported_target_rows_route_to_decoder_with_original_weight(self):
        revised = np.array([[.01,.90,.02,.02,.05], [.01,.01,.01,.01,.96], [.90,.03,.02,.02,.03],
                            [.2,.31,.15,.15,.19], [.1,.1,.1,.6,.1], [.90,.03,.02,.02,.03]])
        semantic = np.array([1,4,-1,1,3,0])
        original = np.array([[.1,.1,.74,.06], [.2,.3,.4,.1], [.1,.1,.1,.7], [.25,.2,.15,.4],
                             [.8,.1,.05,.05], [.41,.15,.19,.25]])
        routed, eligible = foreground(revised, semantic, original, .60)
        np.testing.assert_array_equal(eligible,[True,False,False,False,False,True])
        np.testing.assert_array_equal(routed.argmax(1),[1,3,3,3,3,0])
        self.assertAlmostEqual(routed[0,1], .74)
        self.assertAlmostEqual(routed[-1,0], .60)

    def test_rejection_uses_unknown_not_other(self):
        p = np.array([[.01,.01,.01,.01,.96], [.46,.41,.08,.02,.03], [.90,.01,.03,.03,.03]])
        np.testing.assert_array_equal(abstain(p,.45,.08),[4,-1,0])
        m=basic_metrics(np.array([4,0,0]), abstain(p,.45,.08))
        self.assertEqual(m["confusion"][0,5], 1)
        self.assertEqual(m["other_as_target"], 0)

    def test_unknown_labels_have_no_supervised_gradient(self):
        q=torch.randn(3,5,requires_grad=True)
        semantic_loss(q,torch.tensor([4,-1,1])).backward()
        self.assertTrue(torch.all(q.grad[1]==0))
        self.assertTrue(torch.any(q.grad[0]!=0))

    def test_semantic_anchor_preserves_target_order_at_initialization(self):
        model=ExpandedSemantics(.07)
        original=torch.tensor([[.61,.25,.10,.04],[.05,.10,.20,.65]])
        logits=model(torch.zeros(2,3),torch.randn(2,56),original)
        torch.testing.assert_close(logits[:,:4].softmax(1),original)
        self.assertEqual(logits.shape,(2,5))

    def test_calibration_prefers_guard_when_stricter_rejection_loses_genuine_targets(self):
        probability=np.array([[.65,.1,.1,.1,.05],[.12,.64,.12,.06,.06],[.06,.06,.51,.25,.12],
                              [.49,.1,.02,.01,.38]])
        cfg={"rejection_grid":[[.5,0],[.7,0]],"rejection_max_target_recall_loss":.03}
        selected,_=calibrate(probability,np.array([0,1,2,4]),cfg)
        self.assertEqual(selected["probability"],.5)
        self.assertTrue(selected["rank"][0])


if __name__ == "__main__":
    unittest.main()
