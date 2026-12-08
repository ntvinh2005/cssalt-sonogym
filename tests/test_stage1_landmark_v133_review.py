"""Verify measured coordinates, association overlays, and evaluator-only comparisons."""

from pathlib import Path
import json
import re
import tempfile
import unittest

import numpy as np

from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy.stage1_landmark_v132_review import (
    FLAG_BEST_ESTIMATE_MAP, FLAG_UNCERTAIN_ASSIGNMENT, numerical_layers,
)
from workflows.multi_anatomy.stage1_landmark_v133_review import (
    anchors_for_review, association_metadata, case_comparison, evaluator_index, template,
)
from workflows.multi_anatomy.stage1_multilane_review import encode


class AssociationReviewTest(unittest.TestCase):
    def test_inspectable_edges_point_to_original_measured_clusters(self):
        anchor = {"s":25.,"valid":True,"vertices":[],"source":"Original"}
        corrected = {**anchor,"s":27.,"source":"S1"}
        result = {
            "anchor": corrected, "anchor_candidates": [corrected, anchor],
            "chains": {part: {"positions": []} for part in ("TP", "SAP", "SP")},
            "positions": [], "first_level": 5, "primary": 0, "reason": "supported",
            "clusters": [
                {"id": 7, "part": 0, "level": 5, "relative": 1, "side": "L", "duplicate":False, "outlier":False,
                 "uncertain":True},
                {"id": 11, "part": 1, "level": None, "relative": None, "side": None, "duplicate":False,
                 "outlier":False},
            ],
            "edges": [{"ids":[7,11],"delta_mm":[2,4,1],"accepted":True},
                      {"ids":[11,1001],"delta_mm":[3,5,2],"accepted":False}],
            "group_hypotheses": [{"members":[7,11],"tracks":["TP-A","SAP-A"],"support":.8}],
        }
        pred = {"membership": np.array([7,11,-1])}
        labels = numerical_layers(pred,result,"C4/best")
        self.assertEqual(labels[3].tolist(),[FLAG_BEST_ESTIMATE_MAP|FLAG_UNCERTAIN_ASSIGNMENT,0,0])
        self.assertEqual(anchors_for_review({"C4":result}),(anchor,corrected))
        payload = association_metadata(pred,result,anchor,corrected,np.zeros(3),{7:[2,1,7],11:[4,5,8]},labels)
        self.assertEqual(payload["association"]["edge_count"],2)
        self.assertEqual(payload["association"]["edges"],[
            {**result["edges"][0],"vertices":[[2,1,7],[4,5,8]]},
        ])
        self.assertEqual(payload["association"]["groups"][0]["members"],[7,11])

    def test_comparison_embeds_exact_geometry_and_links_only_from_evaluator(self):
        count = 3
        xyz = encode(np.array([[1.0241,2,3],[4.,5.,6.],[7.,8.,9.]],np.float32),"<f4")
        ids = encode(np.array([15,12,0],np.int32),"<i4")
        sample = encode(np.array([1,2,0]),"u1")
        original = encode(np.array([4,7,0]),"<u2")
        shared = {"layers":{"A_fused":{"xyz":xyz,"origin":[4,5,6],"count":count}},"vertexIndex":ids}
        base = {"arrays":{"original":original},"labeling":{"bins":{"absolute":sample}},
                "offline":{"oracle_levels":{"V132_Start":sample,"V132_Relative":sample}}}
        matrix = {"levels":[1,2,3,4,5],"columns":[1,2,3,4,5,"UNKNOWN"],
                  "counts":[[1,0,0,0,0,0]]*5,"row_percentages":[[100.,0.,0.,0.,0.,0.]]*5}
        diagnosis = {"mechanism":"Use <measured> observations.",
                     "confusion":{"target_points":matrix,"matched_instances":matrix}}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out/"review/evaluator/s0344").mkdir(parents=True)
            row = {"role":"retrospective","vertices":count,**case_comparison(
                out,"s0344",diagnosis,shared,{"R2/B0":base,"R2/C4":base},{"owner":sample})}
            path = out/"review"/row["comparison_path"]
            html = path.read_text()
            self.assertEqual(file_sha256(path),row["comparison_sha256"])
            self.assertIn("Use &lt;measured&gt; observations.",html)
            self.assertEqual(html.count("<table>"),2)
            raw = re.search(r'<script id="comparison-data" type="application/json">(.*?)</script>',html,re.S)[1]
            v = json.loads(raw)
            self.assertEqual((v["xyz"],v["vertexIndex"],v["count"]),(xyz,ids,count))
            self.assertEqual(len(v["panels"]),6)
            self.assertIn("V13.3 C4",v["panels"][2]["title"])
            evaluator_index(out/"review/evaluator",{"s0344":row})
            index_html = (out/"review/evaluator/index.html").read_text()
            self.assertIn('href="s0344/association_comparison.html"',index_html)

    def test_template_installs_association_ui_before_webgl_draw(self):
        html = template()
        self.assertIn("V13.3 measured vertebral labels",html)
        self.assertIn("decode(l.xyz,Float32Array)",html)
        self.assertLess(html.index("'v133Edge'"),html.index("window.addEventListener('resize',draw);rebuild();"))


if __name__=="__main__":
    unittest.main()
