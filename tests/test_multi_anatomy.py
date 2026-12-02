import importlib.util
from pathlib import Path
import tempfile
import unittest

import nibabel as nib
import numpy as np

from workflows.multi_anatomy.catalog import age_years, canonical_grid, freeze, mask_fingerprint
from workflows.multi_anatomy.convert import contact_arrays, grid_spec, mesh, mesh_report, resample
from workflows.multi_anatomy.source import file_hash


class PatientGeometryTests(unittest.TestCase):
    def test_canonical_resampling_and_left_right_physical_coordinates(self):
        affine = np.diag([-2., 1.5, 1.5, 1.])
        affine[:3,3] = [35.,-10.,52.]
        data = np.zeros((13,12,12),dtype=np.uint8)
        data[6,4,4]=28
        original = nib.Nifti1Image(data,affine)
        canonical = canonical_grid(original)
        spec = grid_spec(canonical)
        result = resample(canonical,spec,0,0,np.uint8)
        self.assertEqual(set(np.unique(result)),{0,28})
        physical = nib.affines.apply_affine(affine,np.array([6,4,4]))
        match = np.argwhere(result==28)[0]
        np.testing.assert_allclose(nib.affines.apply_affine(spec[1],match),physical,atol=.75)
        source = np.array([3.4,5.6,9.2])
        p = nib.affines.apply_affine(np.linalg.solve(spec[1],affine),source)
        np.testing.assert_allclose(nib.affines.apply_affine(spec[1],p),nib.affines.apply_affine(affine,source),atol=1e-10)

    def test_surface_contact_and_native_fingerprint(self):
        body = np.zeros((23,29,31),dtype=bool)
        body[4:18,7:20,6:22] = True
        height, normals = contact_arrays(body)
        self.assertEqual(height[6,8],7)
        self.assertEqual(height[0,0],-1)
        np.testing.assert_allclose(normals[6,8],[0.,1.,0.])
        errs = []
        report = mesh_report(mesh(body),body,errs)
        self.assertFalse(errs)
        self.assertEqual(report["open_edges"],0)
        self.assertEqual(report["max_occupancy_isovalue_error"],0.)
        fp = mask_fingerprint(body,[1.5]*3)
        self.assertEqual(fp,mask_fingerprint(np.roll(body,2,axis=2),[1.5]*3))
        self.assertNotEqual(fp,mask_fingerprint(body,[1.6]*3))

    def test_age_unknown_and_split_lock(self):
        self.assertEqual(age_years({"age":"50.00"}),50)
        self.assertIsNone(age_years({"age":""}))
        self.assertIsNone(age_years({"age":"unknown"}))
        cases = [{"case_id":f"s{i:04d}","eligible_lumbar":True,"ct_sha256":str(i),
                  "l5_fingerprint":str(100+i),"record":"10047263","posterior_skin_depth_proxy_mm":i}
                 for i in range(12)]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            split=freeze(cases,path)
            self.assertEqual([len(split[k]) for k in ("development","validation","reserved_test")],[8,2,2])
            self.assertTrue(set(split["pilot_development"])<=set(split["development"]))
            self.assertFalse(set(split["development"]) & set(split["reserved_test"]))
            self.assertEqual(file_hash(path/"split.json"),(path/"split.sha256").read_text().split()[0])
            cases[0]["ct_sha256"]="changed"
            with self.assertRaises(ValueError):
                freeze(cases,path)

    def test_original_loader_path_and_missing_manifest_fails(self):
        module=Path(__file__).resolve().parents[1]/"source/spinal_surgery/spinal_surgery/assets/guidance_patient.py"
        spec=importlib.util.spec_from_file_location("guidance_patient",module)
        loader=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loader)
        files=loader.patient_files("/assets/HumanModels",{"id_list":["s0010"],"target_anatomy":"vertebrae_L4"})[0]
        self.assertEqual(files[1],"/assets/HumanModels/selected_dataset/s0010/ct.nii.gz")
        self.assertEqual(files[5],"/assets/HumanModels/selected_dataset_stl/s0010/standard_right_traj_L4.stl")
        with self.assertRaises(ValueError):
            loader.patient_files("/assets/HumanModels",{"id_list":["s0500"],"target_anatomy":"vertebrae_L4",
                                 "asset_packages":{"s0500":"relative/unsealed"}})


if __name__ == "__main__":
    unittest.main()
