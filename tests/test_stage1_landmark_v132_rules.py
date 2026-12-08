import unittest

import numpy as np
from run_stage1_confirmation import read_json
from workflows.multi_anatomy.stage1_landmark_v132_data import PROTOCOL
from workflows.multi_anatomy.stage1_landmark_v132_rules import correction, descriptors, solve
from workflows.multi_anatomy.stage1_landmark_v132_run import perfect_levels


class MultiTrackNumbering(unittest.TestCase):
    def setUp(self):
        self.cfg = read_json(PROTOCOL)
        self.prior={"spacing":29.,"gap":38.,"gap_sd":5.5,"offset":[0.,0.,0.]}
        self.anchor={"valid":True,"s":0.,"uncertainty_mm":6.,"interval":[-6.,6.],"vertices":[]}

    @staticmethod
    def row(index,part,along,side,points=70):
        return {"id":index,"vertices":[index],"median":[along,side,0.],
                "quantiles":[[along+d,side,0.] for d in (-2.,-1.,0.,1.,2.)],
                "part":part,"point_count":points,"weight":.95,"side_offset_mm":side,
                "side":"L" if side<0 else "R" if side>0 else None,"lanes":[1,2,3]}

    def rows(self, positions, coverage=None):
        records=[]
        for slot,s in enumerate(positions):
            for j,(part,side) in enumerate(((0,-20),(0,20),(1,-12),(1,12),(2,0))):
                if coverage and j not in coverage[slot]:
                    continue
                records.append(self.row(5*slot+j,part,s,side))
        return records

    def infer(self, rows, anchor=None, method="B4", **kw):
        return solve(descriptors(rows,self.prior,self.cfg),anchor or self.anchor,self.prior,self.cfg,method,**kw)

    def test_local_spacing_and_missing_tracks(self):
        rows=self.rows([38.,59.,94.,126.,150.],[(0,1,2,3,4),(2,3),(0,1,4),(0,1,2,3),(0,1,2,3,4)])
        r=self.infer(rows)
        self.assertEqual([p["level"] for p in r["positions"]], [5,4,3,2,1])
        self.assertEqual({c["level"] for c in r["clusters"] if c["id"]//5==1},{4})
        distances=np.diff([p["center"] for p in r["positions"]])
        self.assertGreater(np.ptp(distances),10)

    def test_no_observation_at_internal_level_is_latent(self):
        r=self.infer(self.rows([38.,69.,128.,154.]))
        self.assertEqual([p["level"] for p in r["positions"]],[5,4,2,1])
        self.assertEqual([(p["level"],p["members"]) for p in r["latent_positions"]],[(3,[])])

    def test_extra_cranial_position_does_not_create_sixth_identity(self):
        r=self.infer(self.rows([38.,67.,96.,125.,154.,183.]))
        self.assertEqual([p["level"] for p in r["positions"]], [5,4,3,2,1])
        self.assertTrue(all(c["level"] is None for c in r["clusters"] if c["id"]>=25))

    def test_duplicate_preserves_original_id_and_propagates(self):
        rows=self.rows([38.,67.,96.,125.,154.])
        rows.append({**self.row(27,0,96.4,-20),"weight":.5})
        b3,b4=[self.infer(rows,method=m) for m in ("B3","B4")]
        self.assertIsNone(b3["clusters"][-1]["level"])
        self.assertEqual(b4["clusters"][-1]["level"],3)
        self.assertTrue(b4["clusters"][-1]["propagated"])
        self.assertTrue(b4["clusters"][-1]["duplicate"])
        self.assertEqual([r["id"] for r in rows],[r["id"] for r in b4["clusters"]])

    def test_relative_sequence_survives_invalid_anchor(self):
        r=self.infer(self.rows([38.,67.,96.]),{**self.anchor,"valid":False})
        self.assertEqual(len(r["positions"]),3)
        self.assertTrue(all(c["level"] is None for c in r["clusters"]))

    def test_translation_does_not_encode_home_or_global_coordinates(self):
        rows=self.rows([38.,67.,96.,125.,154.])
        moved=[{**r,"median":(np.array(r["median"])+[120,70,22]).tolist(),
                "quantiles":(np.array(r["quantiles"])+[120,70,22]).tolist()} for r in rows]
        a=self.infer(rows)
        b=self.infer(moved,{**self.anchor,"s":120.,"interval":[114.,126.]})
        self.assertEqual([c["level"] for c in a["clusters"]],[c["level"] for c in b["clusters"]])

    def test_fitting_bias_and_uncertainty_are_distinct(self):
        prior={"bias_mm":20.,"leave_one_anatomy_out":[{"corrected_error_mm":v} for v in (-5,6,7,8)]}
        measured={**self.anchor,"s":20.,"interval":[19,21]}
        a=correction(measured,prior,self.cfg)
        self.assertAlmostEqual(a["s"],0.)
        self.assertGreater(a["interval"][1],7)
        self.assertEqual(measured["interval"],[19,21])


    def test_offline_perfect_reason_tracks_qualified_membership(self):
        actor={"membership":np.array([1,2,2])}
        ref={"lumbar":np.array([True,True,False]),"part":np.array([0,-1,1]),
             "owner":np.array([4,3,0])}
        before={"clusters":[{"id":1,"level":3,"reason_code":"propagated"},
                            {"id":2,"level":5,"reason_code":"propagated"}]}
        after=perfect_levels(before,actor,ref)
        self.assertEqual([(r["level"],r["reason_code"]) for r in after["clusters"]],
                         [(4,"assigned"),(None,"insufficient_evidence")])
        self.assertEqual(before["clusters"][1]["level"],5)


if __name__=="__main__":
    unittest.main()
