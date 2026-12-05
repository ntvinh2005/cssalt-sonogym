"""Reproduce V7.1 and isolate the legacy anchor, region eligibility and side evidence."""

import argparse
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, read_samples, sealed
from .stage1_landmark_v6_train import freeze
from .stage1_landmark_v7 import count, geometric_side, identity, midline
from .stage1_landmark_v7_study import measured_frame, outputs, json_value, PROTOCOL as V7
from .stage1_landmark_v71 import numberings, sequences
from .stage1_landmark_v71_study import (
    PROTOCOL as V71, decode as v71_decode, inputs, observed, quality, relative_arrays,
    verify as verify_v71,
)

ARMS = ("A0", "A1", "A2", "A3")


def sides_v7(regions, historic, cfg):
    line = midline(regions, historic, cfg)
    return line, [geometric_side(q, line, cfg) for q in regions]


def legacy(x, regions, anchors, fit, cfg, v71, arm):
    name = "historic" if arm == "A0" else "E1"
    anchor = anchors[name]
    line, sides = sides_v7(regions, anchors["historic"], cfg)
    prior = dict(fit["historical"])
    if arm != "A0":
        prior["step_mm"] = fit["template"][name]
    width = dict(A0="historical", A1="historical", A2="soft", A3="whole")[arm]
    d = count(x, [q.copy() for q in regions], anchor, prior, cfg, "C3",
              side_override=sides, width_mode=width)
    levels = d["supported_levels"]
    pos = [d["prior_positions_mm"][5-k] + anchor.get("s", 0.) for k in levels]
    d.update(midline=line, relative_positions_mm=pos, alignment_alternatives=[],
             numbering_hypotheses=[], transition_reason="historical V7 transition rule")
    for i, q in enumerate(d["regions"]):
        q.update(source_region=i, relative=1+levels.index(q["level"]) if q["level"] else 0)
    if arm == "A0":
        return d
    seq = sequences(x, regions, sides, fit, v71, cfg, "hard" if arm == "A1" else width)
    h, valid, reason = numberings(np.array(pos), seq, anchor, fit["start"][name], fit["spacing"], v71)
    d.update(numbering_hypotheses=h, transition_reason=reason,
             transition_supported=bool(valid and d["transition_supported"] and 5 in levels))
    if not d["transition_supported"]:
        d["supported_levels"] = []
        for q in d["regions"]:
            if q["part"] != 3:
                q.update(level=0, level_confidence=0., status=reason,
                         identity=identity(q["part"], 0, q["side"]))
        for info in d["sequences"].values():
            info["missing_at_supported_levels"] = []
            for ob in info["observations"]:
                ob["accepted_level"] = 0
    return d


def run(source, v6, old, parent, out):
    cfg, v71 = read_json(V7), read_json(V71)
    cal, seal = verify_v71(old, parent), sealed(parent/"predictions.json")
    check(parent/"calibration.json", seal["calibration_sha256"])
    check(parent/"predictions.json", sealed(parent/"evaluation.json")["predictions_sha256"])
    old_seal = sealed(old/"predictions.json")
    _, records = read_samples(source, v6, {"training", "calibration", "evaluation"}, False)
    _, labelled = read_samples(source, v6, {"training", "calibration"}, True)
    metrics, reproduced = {}, {}
    for sid, r in records.items():
        x, _ = measured_frame(r, cfg)
        soft = inputs(old, old_seal, sid, r)
        rr, aa = observed(x, soft, v71, cfg)
        f = parent/"actor"/f"{sid}.npz"
        check(f, seal["sessions"][sid]["npz"])
        check(f.with_suffix(".json"), seal["sessions"][sid]["json"])
        reproduction = tuple(read_json(V71)["arms"])
        with np.load(f, allow_pickle=False) as ref:
            for arm in reproduction:
                q = v71_decode(x, soft["R2-61"], rr, aa, cal["fit"], v71, cfg, arm)
                arrays = outputs(len(x), q)
                arrays["relative"] = relative_arrays(arrays, q)
                for key, arr in arrays.items():
                    np.testing.assert_array_equal(arr, ref[arm+"__"+key])
        reproduced[sid] = list(reproduction)
        if sid in labelled:
            row = {}
            for arm in ARMS:
                d = legacy(x, rr, aa, cal["fit"], cfg, v71, arm)
                m = outputs(len(x), d)
                if arm == "A0":
                    original = m["side"].copy()
                np.testing.assert_array_equal(m["side"], original)
                row[arm] = quality(labelled[sid], d, m, cfg)
            metrics[sid] = row
        print(sid, "reproduced", len(reproduction), "legacy calibration/fitting" if sid in labelled else "", flush=True)
    freeze(out/"controls.json", json_value({"evaluations":metrics,"reproduced":reproduced,
           "parent_calibration_sha256":file_sha256(parent/"calibration.json"),
           "code_sha256":file_sha256(Path(__file__))}))
    for arm,m in metrics["s1365"].items():
        print(arm, m["lumbar_joint"], m["level"]["correct"], m["laterality"]["assigned"], m["starting_validated"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "v6", "old", "parent", "out"):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    run(a.source, a.v6, a.old, a.parent, a.out)
