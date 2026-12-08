"""Read frozen predictions and regenerate the missing J-Hard fitting output."""

import argparse
from pathlib import Path

import numpy as np
import torch

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v12_train import load_joint, prediction
from .stage1_landmark_v13_data import scenes as original_scenes, source, verify_lineage

PROTOCOL=Path("experiments/multi_anatomy/stage1_model_b_v13_1/protocol.json")


def previous(root):
    return root/"stage1-model-b-v13-20261207"


def build(root,out):
    torch.set_num_threads(2)
    verify_lineage(root,out)
    v13=previous(root)
    selection=sealed(v13/"selection.json")
    lock=sealed(v13/"actor_freeze.json")
    check(v13/"selection.json",lock["selection_sha256"])
    check(v13/"calibration.json",selection["calibration_sha256"])
    check(v13/"fitting_statistics.json",selection["fitting_sha256"])
    check(v13/"source_manifest.json",selection["source_sha256"])
    for name in ("retrospective","v12_reconciled","v12_part_totals","fitting_statistics"):
        sealed(v13/f"{name}.json")
    _,_,arch=source(root)
    cp=arch/"joint/JH/checkpoints/J1/checkpoint.pt"
    check(cp,sealed(arch/"selection.json")["checkpoints"]["JH"])
    model=load_joint(cp,torch.device("cpu"))
    dst=out/"fitting_actor"
    hashes={}
    for sid,_,scene,_,args in original_scenes(root,"fitting"):
        actor=prediction(scene,args[3],model,torch.device("cpu"))
        np.testing.assert_array_equal(actor["xyz_mm"],scene["xyz"])
        np.testing.assert_array_equal(actor["vertex_index"],scene["vertex_index"])
        hashes[sid]=emit(dst/f"{sid}.npz",**{k:actor[k] for k in ("xyz_mm","vertex_index","semantic",
                           "probability","membership","decoder_eligible")})
        print("Frozen fitting JH",sid,len(scene["xyz"]),flush=True)
    receipt(out/"fitting_actor.json",{"checkpoint":str(cp),"checkpoint_sha256":file_sha256(cp),
        "predictions":hashes,"R2_fitting":"Shared J0 anchor statistics. Archived fitting R2 unavailable and graph refinement frozen.",
        "V13_sha256":{n:file_sha256(v13/f"{n}.json") for n in
            ("selection","actor_freeze","retrospective","v12_reconciled","v12_part_totals","fitting_statistics")}})


def scenes(root,out,role):
    for sid,row,scene,actors,args in original_scenes(root,role):
        if role=="fitting":
            manifest=sealed(out/"fitting_actor.json")
            p=out/"fitting_actor"/f"{sid}.npz"
            check(p,manifest["predictions"][sid])
            actors["JH"]=npz(p)
            for k in ("xyz_mm","vertex_index"):
                np.testing.assert_array_equal(actors["JH"][k],scene["xyz" if k=="xyz_mm" else k])
        yield sid,row,scene,actors,args


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    build(a.root,a.out)
