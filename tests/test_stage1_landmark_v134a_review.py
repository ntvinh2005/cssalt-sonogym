"""Check ordinal overlays and measured-index Oracle review isolation."""

from base64 import b64decode
import json
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v134a_review import (
    actor_comparison, evaluator_comparison, oracle_mask, ordinal_metadata, review_index, template,
)
from workflows.multi_anatomy.stage1_multilane_review import encode


class OrdinalReviewTest(unittest.TestCase):
    def test_mask_uses_original_index_values_and_order(self):
        indices = np.array([91, 72, 11, 83])
        mask = np.array([True, False, True, False])
        qualified = np.array([True, False, True, True])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"mask.npz"
            np.savez(path, vertex_index=indices, target_qualified=qualified,
                     oracle_correct_mask=mask, oracle_correct_vertex_index=np.array([91, 11]))
            payload = oracle_mask(path, indices)
            self.assertEqual((payload["correct"], payload["qualified"]), (2, 3))
            self.assertEqual(b64decode(payload["correct_mask"]), bytes([1, 0, 1, 0]))
            with self.assertRaises(AssertionError):
                oracle_mask(path, indices[::-1])
            np.savez(path, vertex_index=indices, target_qualified=qualified,
                     oracle_correct_mask=mask, oracle_correct_vertex_index=np.array([0, 2]))
            with self.assertRaises(AssertionError):
                oracle_mask(path, indices)

    def test_independent_ordinals_do_not_expand_into_fabricated_vertices(self):
        anchor = {"vertices": [], "valid": True, "s": 1.}
        positions = [{"slot": 0, "members": [5]}, {"slot": 2, "members": [9]}]
        hypothesis = {"positions": positions, "score": .6, "missing_slots": [1], "transitions": [{"steps": 2}]}
        result = {"anchor": anchor, "positions": positions, "first_level": None, "primary": None,
                  "reason": "ambiguous start", "clusters": [],
                  "chains": {p: {"positions": []} for p in ("TP", "SAP", "SP")},
                  "tracks": {"TP-A": {"hypotheses": [hypothesis], "reverse_hypotheses": [hypothesis]}},
                  "latent_positions": [{"slot": 1, "latent": True}]}
        labels = [np.zeros(2, dtype=np.uint8)]*4
        locations = {5: [1, 2, 3], 9: [1, 2, 4]}
        review = ordinal_metadata({"membership": np.array([5, 9])}, result, anchor, anchor,
                                  np.zeros(3), locations, labels)
        track = review["ordinal"]["TP-A"]
        self.assertEqual([p["slot"] for p in track["forward"][0]["positions"]], [0, 2])
        self.assertEqual(track["backward"][0]["missing_slots"], [1])
        self.assertNotIn("vertices", review["consensus"]["latent"][0])
        self.assertIn("v134aOracleMask", template())

    def test_actor_and_evaluator_have_separate_comparison_indexes(self):
        xyz = encode(np.array([[0., 1., 2.], [4., 5., 6.]], np.float32), "<f4")
        indices = encode(np.array([18, 20], np.int32), "<i4")
        labels = encode(np.array([1, 5]), "u1")
        shared = {"layers": {"A_fused": {"xyz": xyz, "origin": [2, 3, 4], "count": 2}},
                  "vertexIndex": indices}
        entry = {"arrays": {"original": encode(np.array([3, 4]), "<u2")},
                 "labeling": {"bins": {"absolute": labels}},
                 "offline": {"oracle_levels": {"Pool": labels, "Perfect": labels}}}
        views = {f"R2/{rule}": entry for rule in ("B0", "B5", "B5/best")}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            sid = "s1395"
            for role in ("actor", "evaluator"):
                (out/"review"/role/sid).mkdir(parents=True)
            row = {"role": "retrospective", "vertices": 2,
                   **actor_comparison(out, sid, "R2", "B5", shared, views),
                   **evaluator_comparison(out, sid, "R2", "B5", {}, shared, views, {"owner": labels})}
            for role, key, count, page in (
                ("actor", "actor_comparison_path", 4, "index_actor.html"),
                ("evaluator", "comparison_path", 6, "index.html"),
            ):
                folder = out/"review"/role
                review_index(folder, {sid: row}, role == "evaluator")
                index = (folder/page).read_text()
                self.assertIn(f'href="{sid}/association_comparison.html"', index)
                html = (out/"review"/row[key]).read_text()
                data = json.loads(re.search(r'<script id="comparison-data" type="application/json">(.*?)</script>',
                                            html, re.S)[1])
                self.assertEqual((data["xyz"], data["vertexIndex"], len(data["panels"])), (xyz, indices, count))
                if role == "actor":
                    self.assertFalse(any("Oracle" in p["title"] for p in data["panels"]))


if __name__ == "__main__":
    unittest.main()
