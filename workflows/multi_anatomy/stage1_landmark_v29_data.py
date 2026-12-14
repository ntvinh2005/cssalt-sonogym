"""Load immutable V29 actor inputs without opening evaluator reference arrays."""

from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v18 import actor_source
from .stage1_landmark_v27 import load_scene
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v29/protocol.json")
BASELINES = ("E0", "R2", "V25.1", "V27", "E4", "JLong", "JLong-V28")


def legacy(root, out, v17, plan, fold, sid, name):
    if name in ("E0", "R2"):
        folder, card, reference_arm = actor_source(root, v17, plan, sid, {"E0":"R0", "R2":"R2"}[name])
        return (npz(folder/"prediction.npz"), card, card["inventory"], reference_arm,
                {"source":str(folder), "actor_hash":file_sha256(folder/"actor.json")})
    model = {"V25.1":"Selected", "V27":"Selected", "JLong-V28":"JLong"}.get(name, name)
    folder, card, pred = load_scene(out, plan, "held", model, fold, sid)
    reference_arm = sealed(v17/"fitting"/f"{fold}.json")["selected"]
    source = {"source":str(folder), "actor_hash":file_sha256(folder/"actor.json")}
    if name in ("V25.1", "E4", "JLong"):
        return pred, card, card["inventory"], reference_arm, source
    trace_path = out.parent/"sonogym-v28"/"traces"/"held"/model/fold/f"{sid}.json"
    trace = sealed(trace_path)
    check(folder/"actor.json", trace["graph_sha256"])
    check(Path(trace["source"]), trace["source_sha256"])
    numbering = trace["D0_numbering"]
    levels, _, side, _ = maps(pred, numbering)
    return ({**pred, "level":levels, "side":side}, {**card, "numbering":numbering},
            trace["inventory"], reference_arm, {**source, "trace":str(trace_path),
            "trace_hash":file_sha256(trace_path), "landmark":trace["landmark"]})


def verify_geometry(pred, fused, mapping):
    np.testing.assert_array_equal(pred["xyz_mm"], fused["xyz_mm"])
    np.testing.assert_array_equal(pred["vertex_index"], np.arange(len(fused["xyz_mm"])))
    np.testing.assert_array_equal(pred["raw_to_fused"], mapping)


def lock(out):
    paths = [PROTOCOL, *sorted(Path(__file__).parent.glob("stage1_landmark_v29*.py"))]
    paths = [p for p in paths if p.stem.split("_v29")[-1] not in ("_review", "_summary", "_report", "_evaluate")]
    stamp = out/"method_lock.json"
    if not stamp.with_suffix(".sha256").exists():
        receipt(stamp, {"protocol":read_json(PROTOCOL),
                        "files":{str(p):file_sha256(p) for p in paths}})
    for p, h in sealed(stamp)["files"].items():
        check(Path(p), h)
    return sealed(stamp)["protocol"]
