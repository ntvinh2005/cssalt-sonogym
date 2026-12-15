import unittest

import numpy as np
import torch

from workflows.multi_anatomy.stage1_model_c_v35_evaluate import repair
from workflows.multi_anatomy.stage1_model_c_v35_model import C4
from workflows.multi_anatomy.stage1_model_c_v35_tracks import complete_link, structured, track_statistics


class EventCounting(unittest.TestCase):
    def test_gap_identity_excludes_bone_and_unknown(self):
        event=np.array([1,1,2,-1,1])
        truth=np.array([1,1,2,5,2])
        tracks=[{"frames":[0,2,3]},{"frames":[1]},{"frames":[4]}]
        actual=track_statistics(event,truth,np.ones(5,int),tracks)
        bad=track_statistics(event,truth,np.ones(5,int),tracks,legacy=True)
        self.assertEqual((actual["duplicates"],actual["merged"],actual["false_gap_frames"]),(1,0,1))
        self.assertEqual((bad["duplicates"],bad["merged"]),(2,1))

    def test_weak_bridge_cannot_merge_physical_tracks(self):
        points=np.zeros((3,3))
        p=np.array([[1,.9,.1],[.9,1,.9],[.1,.9,1]])
        size=sorted(map(len,complete_link(points,np.ones(3),p,.5,30)))
        self.assertEqual(size,[1,2])

    def test_absent_anchor_never_produces_absolute_count(self):
        scan={"valid":np.ones(4,bool),"position":np.column_stack((-np.arange(4)*3,np.zeros((4,2))))}
        events=np.array([1,2,2,1])
        cfg={"max_coverage_step_mm":8,"max_track_count":5}
        result,tracks,_,anchor=structured(scan,events,[[0],[3]],cfg)
        self.assertFalse(anchor)
        self.assertTrue(np.all(result==0))
        self.assertGreater(len(tracks[0]["ordinal_hypotheses"]),1)

    def test_chain_shift_is_atomic_under_safeguards(self):
        base={"membership":np.array([0,0,1,1]),"part":np.zeros(4,int)}
        incumbent=np.array([2,2,3,3])
        claims={0:3,1:4}
        partial=[(0,3,0),(0,3,1),(1,4,2)]
        unrestricted,_=repair(base,incumbent,claims,partial,False)
        closed,whole=repair(base,incumbent,claims,partial,True)
        np.testing.assert_array_equal(unrestricted,incumbent+1)
        np.testing.assert_array_equal(closed,incumbent)
        self.assertFalse(whole)
        guarded,whole=repair(base,incumbent,claims,partial+[(1,4,1)],True)
        self.assertTrue(whole)
        np.testing.assert_array_equal(guarded,incumbent+1)
        unsupported,whole=repair(base,incumbent,claims,partial[:2],False)
        self.assertFalse(whole)
        np.testing.assert_array_equal(unsupported,incumbent)

    def test_symmetric_link_and_directional_equivariance(self):
        model=C4("C4-Relative").eval()
        a,b = torch.randn(3,64),torch.randn(3,64)
        pose,reverse=torch.randn(3,12),torch.randn(3,12)
        torch.testing.assert_close(model.link(a,b,pose,reverse),model.link(b,a,reverse,pose))
        torch.testing.assert_close(model.order(a,b,pose,reverse),model.order(b,a,reverse,pose)[:,[0,2,1,3]])


if __name__=="__main__":
    unittest.main()
