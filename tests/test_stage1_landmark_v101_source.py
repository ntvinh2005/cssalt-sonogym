from pathlib import Path
import json
import unittest

import nibabel as nib
import numpy as np

from workflows.multi_anatomy.stage1_landmark_v101_source import ct_fingerprint, partition


class SourcePartitionTests(unittest.TestCase):
    def test_role_and_nested_fit_balance(self):
        cfg = json.loads(Path("experiments/multi_anatomy/stage1_model_b_v10_1/protocol.json").read_text())
        cases = [{"case_id": f"s{i+100:04}", "posterior_skin_depth_proxy_mm": 10.+i} for i in range(48)]
        split = partition(cases, cfg)
        self.assertEqual(split, partition(list(reversed(cases)), cfg))
        ids = split["fitting"] + split["calibration"] + split["held"]
        self.assertEqual(len(set(ids)), 24)
        self.assertEqual(split["D8"], split["D12"][:8])
        self.assertEqual(split["D12"], split["D16"][:12])
        for i in range(4):
            self.assertTrue(100+12*i <= int(split["fitting"][i][1:]) < 112+12*i)

    def test_ct_fingerprint_is_unchanged_by_an_affine_translation(self):
        values = np.arange(50*42*35, dtype=np.int16).reshape(50,42,35)
        original = nib.Nifti1Image(values, np.eye(4))
        shift = np.eye(4)
        shift[:3, 3] = [10., 15., 20.]
        shifted = nib.Nifti1Image(values, shift)
        self.assertEqual(ct_fingerprint(original, (22.,18.,14.)), ct_fingerprint(shifted, (22.,18.,14.)))
        self.assertNotEqual(ct_fingerprint(original, (22.,18.,14.)), ct_fingerprint(original, (24.,18.,14.)))
