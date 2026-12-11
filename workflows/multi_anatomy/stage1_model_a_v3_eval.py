"""Evaluate V3 routes using the same fixed qualification as V2."""

from .stage1_landmark_v6_data import check, sealed
from .stage1_model_a_v2_evaluate import evaluate_case
from .stage1_model_a_v3 import ARMS, SPEC, configuration


def run(root,out,shard,workers):
    manifest=sealed(out/"plan.json")
    check(SPEC,manifest["protocol"])
    dataset=sealed(out/"dataset.json")
    check(out/"dataset.json",manifest["dataset"])
    final=sealed(out/"final_plan.json")
    route=sealed(out/"detector_lock.json")["routes"]
    recon=sealed(out/"reconstruction_lock.json")["actors"]
    for part in range(workers):
        sealed(out/"pipeline"/f"shard-{part}.json")
    for sid in sorted(dataset["cases"])[shard::workers]:
        active=("MA0",*(arm for arm in ARMS if sid in recon[arm]),
                *(("A4",) if final["additive"] else ()))
        evaluate_case(root,out,configuration(),dataset["cases"][sid],sid,detectors=active,
                      pipelines=tuple(route[sid]),lumbar_geometry=True)
