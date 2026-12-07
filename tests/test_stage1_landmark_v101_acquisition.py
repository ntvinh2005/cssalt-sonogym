from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from run_stage1_confirmation import write_json, write_seal
from workflows.multi_anatomy.stage1_landmark_v101_acquisition import authorize, prepare


class AcquisitionPartitionsTest(unittest.TestCase):

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / "partitions.json"
        self.payload = {
            "fitting": ["s0100", "s0101"], "calibration": ["s0200"], "held": ["s0300"],
            "D8": ["s0001"], "historical": ["s0002"], "reserved_metadata_only": ["s0003"],
        }
        self.write_partition()

    def write_partition(self):
        write_json(self.path, self.payload)
        write_seal(self.path)

    def test_cohort_order_and_roles(self):
        ordered = ["s0100", "s0101", "s0200", "s0300"]
        self.assertEqual(authorize(self.path, "s0100"), ("new_training", ordered))
        self.assertEqual(authorize(self.path, "s0200"), ("prospective_calibration", ordered))
        self.assertEqual(authorize(self.path, "s0300"), ("independent_evaluation", ordered))

    def test_reserved_refusal_precedes_any_preparation(self):
        output = self.root / "s0003"
        with self.assertRaisesRegex(ValueError, "outside the frozen"):
            prepare(output, self.root / "source/s0003", self.path, "s0003")
        self.assertFalse(output.exists())

    def test_refuses_overlap_even_for_other_case(self):
        self.payload["held"].append("s0100")
        self.write_partition()
        with self.assertRaisesRegex(ValueError, "overlap"):
            authorize(self.path, "s0200")

    def test_modified_manifest_rejected(self):
        self.path.write_text(self.path.read_text() + "\n")
        with self.assertRaisesRegex(RuntimeError, "seal mismatch"):
            authorize(self.path, "s0100")


if __name__ == "__main__":
    unittest.main()
