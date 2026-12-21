"""Regressions for previously incorrect V4 exposure and tissue-label accounting."""
import unittest

import numpy as np

from contracts import full_label_exposures, legacy_tissue_lookup, tissue_lookup


class AuditContracts(unittest.TestCase):
    def test_exposures_account_for_every_sampled_epoch(self):
        first = {"positive": 5, "none": 5, "ignore": 0}
        final = {"positive": 2, "none": 1, "ignore": 7}
        realized = {"epochs": {str(epoch): {"labels_by_anatomy": {"a": counts}} for epoch, counts in enumerate((first, final), 1)}}
        self.assertEqual(full_label_exposures(realized), {"positive": 7, "none": 6, "ignore": 7})

    def test_source_label_conversion_is_simultaneous(self):
        mapping = {1: 12, 2: 6, 6: 12, 12: 2}
        source = np.array([1, 2, 6, 12, 0], np.uint8)
        np.testing.assert_array_equal(tissue_lookup(mapping)[source], [12, 6, 12, 2, 0])
        np.testing.assert_array_equal(legacy_tissue_lookup(mapping)[source], [2, 2, 2, 2, 0])
        np.testing.assert_array_equal(source, [1, 2, 6, 12, 0])


if __name__ == "__main__":
    unittest.main()
