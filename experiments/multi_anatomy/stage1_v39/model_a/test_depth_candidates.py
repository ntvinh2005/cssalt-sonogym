"""Validate physical local maxima rather than treating one broad hill as many modes."""
import unittest

import numpy as np

from depth_candidates import true_peaks


class PhysicalPeakContract(unittest.TestCase):
    def test_plateau_has_one_mode_and_separate_echo_remains_available(self):
        # Tie across many centers in the first broad echo. The second smaller
        # echo is far enough away that a valid physical suppression can keep it.
        p = np.full((1, 201, 1), .001, np.float16)
        p[0, 20:36, 0] = .020
        p[0, 54:59, 0] = .009
        valid = np.zeros((200, 1), bool)
        valid[10:90, 0] = True
        peaks = true_peaks(p, valid, .5)[0, :, 0]
        self.assertEqual(peaks[0], 22)
        self.assertEqual(peaks[1], 56)
        self.assertEqual(int(np.count_nonzero((peaks >= 20) & (peaks < 36))), 1)
        self.assertTrue(np.all(np.diff(np.sort(peaks[peaks >= 0]))*.5 > 2))

    def test_pad_never_creates_a_candidate(self):
        p = np.zeros((1, 201, 1), np.float16)
        p[0, 1, 0] = .9
        valid = np.zeros((200, 1), bool)
        peaks = true_peaks(p, valid, .5)
        np.testing.assert_array_equal(peaks, -np.ones_like(peaks))


if __name__ == "__main__":
    unittest.main()
