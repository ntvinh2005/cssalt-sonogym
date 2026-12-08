import unittest

from run_stage1_confirmation import read_json
from workflows.multi_anatomy.stage1_landmark_v132_data import PROTOCOL as V132
from workflows.multi_anatomy.stage1_landmark_v132_rules import tracks
from workflows.multi_anatomy.stage1_landmark_v133_data import PROTOCOL
from workflows.multi_anatomy.stage1_landmark_v133_rules import group_nodes, anchored_ranks


def observation(key,part,track,longitudinal):
    return {"id":key,"part":part,"track":track,"s_common":longitudinal,
            "weight":.90,"reliability":.90,"point_count":40,"lanes":[1,2],"vertices":[key]}


def edge(value, delta=(0,0,0)):
    return {"score":value,"displacement_mm":delta,"expected_mm":(0,0,0),"expected_scale_mm":(5,5,5)}


class AssociationRules(unittest.TestCase):
    def setUp(self):
        self.cfg=read_json(PROTOCOL)
        self.old=read_json(V132)
        self.prior={"spacing":29.,"gap":38.,"gap_sd":6.,"offset":[0,0,0]}

    def groups(self,rows,evidence,mode="3d"):
        own=tracks(rows,self.prior,self.old)
        return {tuple(n["members"]) for n in group_nodes(rows,own,self.prior,self.cfg,evidence,mode)}

    def test_complete_pair_compatibility_prevents_transitive_group(self):
        rows=[observation(0,0,"TP-A",38.),observation(1,1,"SAP-A",39.),observation(2,2,"SP",40.)]
        def evidence(a,b):
            return edge(-1. if {a,b}=={0,2} else 1.)
        got=self.groups(rows,evidence)
        self.assertIn((0,1),got)
        self.assertIn((1,2),got)
        self.assertTrue(all(not {0,2}<=set(g) for g in got))

    def test_3d_rejects_close_but_implausibly_deep_pair(self):
        rows=[observation(0,0,"TP-A",38.),observation(1,1,"SAP-A",40.)]
        def evidence(a,b):
            return edge(1.,(2,0,30))
        self.assertIn((0,1),self.groups(rows,evidence,"longitudinal"))
        self.assertNotIn((0,1),self.groups(rows,evidence))

    def test_compatible_offsets_beyond_legacy_radius_can_group(self):
        rows=[observation(0,0,"TP-A",38.),observation(1,1,"SAP-A",50.)]
        def evidence(a,b):
            return edge(1.,(12,0,0))
        self.assertIn((0,1),self.groups(rows,evidence))

    def test_anchor_not_recentered_by_group(self):
        anchor={"s":0.,"valid":True,"uncertainty_mm":6.}
        nodes=[{"center":s,"members":[i],"quality":.9,"families":[0,1]}
               for i,s in enumerate((39.,69.,97.))]
        seq=[(5.,(0,1,2),(0,1,2))]
        results=anchored_ranks(seq,seq,nodes,anchor,self.prior,self.old,True,None,True,
                               priors={"start":{}},cfg=self.cfg)
        self.assertEqual(anchor["s"],0.)
        self.assertEqual(results[0]["first_level"],5)


if __name__=="__main__":
    unittest.main()
