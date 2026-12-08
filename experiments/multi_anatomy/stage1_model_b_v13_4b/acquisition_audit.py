"""Verify the capture and Model A receipts of the twelve added anatomies."""

import argparse
from pathlib import Path

from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt


def audit(root,out):
    inventory=sealed(out/"inventory.json")
    inputs={r["anatomy"]:r for r in inventory["actors"]}
    data=root/"stage1-model-b-v10-1-20261207"/"cases"
    cases={}
    for sid in inventory["groups"]["D12-Graph"]:
        folder=data/sid
        origin=sealed(folder/"actor_release.json")
        model=sealed(folder/"reconstruction.json")
        raster=sealed(folder/"raster.json")
        captured=sealed(folder/"capture.json")
        check(folder/"capture.json",model["capture_sha256"])
        session=captured["sessions"]["raster"]
        n=inputs[sid]["vertex_count"]
        if (captured["anatomy"]!=sid or origin["anatomy"]!=sid or model["anatomy"]!=sid
                or origin["measured_vertices"]!=n or model["measured_vertices"]!=n
                or not model["original_indices_verified"] or not model["raw_to_fused_verified"]
                or origin["cloud_sha256"]!=inputs[sid]["model_a_cloud_sha256"]
                or origin["Model_A"]["checkpoint_sha256"]!=model["frozen_model_a_checkpoint_sha256"]
                or session["valid_raster_samples"]!=model["valid_raster_frames"]
                or origin["native_to_actor_transform_input"] or model["native_to_actor_transform_input"]):
            raise ValueError(f"Incompatible capture-to-cloud lineage on {sid}")
        cases[sid]={"source_sha256":{k:file_sha256(folder/f"{k}.json") for k in
                                   ("raster","actor_release","capture","reconstruction")},
                    "native_transform_actor_input":False,
                    "acquisition":{k:session[k] for k in ("protocol_id","protocol_sha256",
                        "planned_raster_samples","valid_raster_samples","session_id")},
                    "settings":{k:raster[k] for k in ("nominal_angle_rad","lane_spacing_mm",
                        "sampling_step_mm","lateral_extent_mm","longitudinal_extent_mm","voxel_mm")},
                    "model_a_sha256":origin["Model_A"]["checkpoint_sha256"],"vertices":n}
    if len({r["acquisition"]["session_id"] for r in cases.values()})!=len(cases):
        raise ValueError("Duplicate acquisition session")
    if len({r["model_a_sha256"] for r in cases.values()})!=1 or len({
            tuple(r["settings"].items()) for r in cases.values()})!=1:
        raise ValueError("Mixed Model A checkpoint or raster sampling settings")
    receipt(out/"acquisition_audit.json",{"cases":cases,"inventory_sha256":file_sha256(out/"inventory.json")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    audit(a.root,a.out)
