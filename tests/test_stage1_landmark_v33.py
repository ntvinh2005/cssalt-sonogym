"""Check the V33 split and guarded rotation invariants."""

import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v33_nested import split_routes
from workflows.multi_anatomy.stage1_landmark_v33_capture import direct_targets, motion_targets
from workflows.multi_anatomy.stage1_multilane_motion import staged_rotation, transit


class V33Tests(unittest.TestCase):
    def test_nested_upstream_excludes_each_evaluated_anatomy(self):
        fit = list(range(17))
        validation = list(range(17, 21))
        held = list(range(21, 28))
        split = {"fit": fit, "inner": validation, "held": held, "outer_fit": fit+validation}
        routes = split_routes(split, 3, 330033)
        assert sorted(i for r in routes if r != "outer" for i in routes[r]["targets"]) == fit
        for r, route in routes.items():
            assert not set(route["fit"]) & set(route["targets"]+validation+held)
            if r != "outer":
                assert sorted(route["fit"]+route["targets"]) == fit
        assert routes["outer"]["targets"] == validation+held


    def test_guarded_rotation_holds_position_and_respects_bounded_yaw_without_wrap(self):
        position = [115., 130.]
        a, b = np.deg2rad([90., 180.])
        forward = staged_rotation(position, a, b, 12)
        backward = staged_rotation(position, b, a, 12)
        for points, start, stop in ((forward, a, b), (backward, b, a)):
            p = np.stack(points)
            np.testing.assert_array_equal(p[:, :2], np.tile(position, (len(points), 1)))
            assert np.abs(np.diff(np.r_[start, p[:, 2]])).max() <= np.deg2rad(12)
            assert p[-1, 2] == stop
        moved = transit([115, 130, a], [115, 139, a])
        assert all(x[2] == a for x in moved)


    def test_paired_direct_and_isolated_motion_not_selected_by_reference(self):
        original = [dict(id=i, target=[110, 120+i, np.pi/2], view=str(i//16)) for i in range(48)]
        new = [{**x, "target": x["target"][:2]+[np.pi if 16 <= x["id"] < 32 else x["target"][2]]}
               for x in original]
        matched = direct_targets(original, new)
        assert len(matched) == 24
        for a, b in zip(matched[::2], matched[1::2], strict=True):
            assert a["arm"] == "same-plane" and b["arm"] == "complementary"
            assert a["pair"] == b["pair"] and a["target"][:2] == b["target"][:2]
        rotation = motion_targets(original, new)
        assert len(rotation) == 14 and sum(r["rotation_sample"] for r in rotation) == 2
        for points in (rotation[:7], rotation[7:]):
            assert len({tuple(x["target"][:2]) for x in points}) == 1
            assert [x["relative_yaw_deg"] for x in points] == [0, 30, 60, 90, 60, 30, 0]
