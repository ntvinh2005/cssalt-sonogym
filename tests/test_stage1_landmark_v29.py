"""Joint anatomical identity, frame equivariance and partial matching."""

import inspect
import unittest

import numpy as np

from workflows.multi_anatomy import stage1_landmark_v29 as actor
from workflows.multi_anatomy.stage1_landmark_v29_data import PROTOCOL, verify_geometry
from workflows.multi_anatomy.stage1_landmark_v29_geometry import fit_frame, partition, side_labels
from workflows.multi_anatomy.stage1_landmark_v29_metrics import diagnostics, fields, partition_ceiling
from workflows.multi_anatomy.stage1_landmark_v29_template import NULL, Units, choice, partial
from run_stage1_confirmation import read_json


class JointIdentity(unittest.TestCase):
    cfg = read_json(PROTOCOL)

    def test_joint_requires_all_anatomical_fields(self):
        reference = {"part":np.array([0,0,1,2,3]),"owner":np.array([4,4,3,2,0]),
                     "side":np.array([0,1,0,2,-1])}
        predicted = fields(np.array([0,1,1,2,3]),np.array([4,4,3,2,0]),np.array([1,1,0,-1,-1]))
        d,good,_ = diagnostics(np.array([0,1,-1,3,4]),predicted,np.array([0,1,-1,2,-1]),reference)
        self.assertEqual(d["lumbar_den"],4)
        self.assertEqual(d["part"],2)
        self.assertEqual(d["side"],2)
        self.assertEqual(d["level"],3)
        self.assertEqual(d["lumbar"],1)
        self.assertEqual(d["side_errors"]["reversed_with_cluster"],1)
        np.testing.assert_array_equal(good,[False,False,False,True,True])

    def test_joint_oracle_single_identity_per_unit(self):
        truth = np.array([[0,1,0],[0,1,1],[0,2,1],[0,2,1],[1,2,0]])
        self.assertEqual(partition_ceiling(np.array([0,0,0,0,-1]),np.arange(5),truth,np.ones(5,bool)),2)

    def test_vertex_order_is_checked_even_with_equal_geometry(self):
        x = np.zeros((2,3))
        with self.assertRaises(AssertionError):
            verify_geometry({"xyz_mm":x,"vertex_index":[1,0],"raw_to_fused":[0,1]},{"xyz_mm":x},[0,1])

    def test_actor_does_not_open_evaluation_arrays(self):
        self.assertNotIn("v29_evaluate",inspect.getsource(actor))
        self.assertNotIn('v17/"evaluation"',inspect.getsource(actor))

    def test_curve_with_rotated_patient_axes(self):
        s=np.repeat(np.linspace(0,100,6),20)
        x=np.column_stack((s,.0015*(s-40)**2,.06*s))
        rows=[{"part":2,"point_count":20,"confidence":[1]*3,"lanes":[1,2],
               "vertices":np.arange(i,i+20)} for i in range(0,len(x),20)]
        frame=fit_frame(x,rows,[],self.cfg["frame"],basis=np.eye(3))
        p=np.vstack((x[40]+[0,-15,0],x[80]+[0,15,0],x[40]))
        a,u=frame.project(p)
        phi=.46
        rotation=np.array([[np.cos(phi),-np.sin(phi),0],[np.sin(phi),np.cos(phi),0],[0,0,1]])
        shift=np.array([27,19,-8])
        transformed=fit_frame(x@rotation.T+shift,rows,[],self.cfg["frame"],basis=rotation.T,origin=shift)
        b,v=transformed.project(p@rotation.T+shift)
        np.testing.assert_allclose(a,b,atol=1e-8)
        np.testing.assert_allclose(u,v)
        np.testing.assert_array_equal(side_labels(np.array([0,1,2]),a,u),[0,1,2])

    def test_abstain_on_unilateral_scan_and_missing_orientation(self):
        x=np.column_stack((np.arange(30),np.full(30,15),np.zeros(30)))
        for basis in (np.eye(3),np.zeros((3,3))):
            f=fit_frame(x,[],[],self.cfg["frame"],basis=basis)
            a,u=f.project(x)
            self.assertTrue((side_labels(np.zeros(30),a,u)==-1).all())

    def test_bilateral_pair_requires_axial_and_depth_compatibility(self):
        x=np.vstack((np.tile([40,0,0],(20,1)), np.tile([30,-24,0],(20,1)),
                     np.tile([55,24,16],(20,1))))
        rows=[{"part":p,"point_count":20,"confidence":[1]*3,"lanes":[1,2],
               "vertices":np.arange(i,i+20)} for i,p in ((0,2),(20,0),(40,0))]
        f=fit_frame(x,rows,[],self.cfg["frame"],basis=np.eye(3),bilateral=True)
        self.assertEqual(f.source,"constant / SP")

    def test_two_sides_can_split_without_geometric_change(self):
        m=np.array([4]*40+[-1]*4)
        x=np.zeros((44,3))
        x[20:40,1]=12
        side=np.r_[np.zeros(20),np.ones(20),np.full(4,-1)]
        groups,index=partition({"membership":m,"embedding":np.zeros((44,8)),"semantic":np.zeros(44)},
                               x,side,self.cfg["partition"])
        self.assertEqual(len(groups),3)
        self.assertEqual(len(np.unique(index[:40])),2)
        np.testing.assert_array_equal(np.sort(np.concatenate([ix for _,ix in groups])),np.arange(44))

    def test_partial_capacity_rejects_two_distant_fragments(self):
        allow = np.zeros((2,25),bool)
        allow[:,0]=True
        units=Units([np.array([0]),np.array([1])],np.array([0,1]),np.array([[0,0,0],[30,0,0]]),
            np.zeros((2,4)),np.zeros((2,8)),np.zeros((2,3)),np.array([.5,.5]),allow,
            np.full(2,NULL),[])
        cost=np.full((2,26),2.)
        cost[0,0]=0.
        cost[1,0]=.5
        result,_=partial(units,cost,allow,1.,self.cfg)
        np.testing.assert_array_equal(result,[0,NULL])

    def test_competing_absolute_anchors_require_abstention(self):
        u=type("Support",(),{"weight":np.array([.5,.5])})()
        a={"start":{"anchor":0},"labels":np.array([0,5]),"objective":{"total":1.}}
        b={"start":{"anchor":1},"labels":np.array([5,10]),"objective":{"total":1.05}}
        n={"start":{"anchor":None},"labels":np.array([5,10]),"objective":{"total":1.}}
        self.assertFalse(choice([a,b,n],u,self.cfg)[1])
        self.assertFalse(choice([n],u,self.cfg)[1])


if __name__ == "__main__":
    unittest.main()
