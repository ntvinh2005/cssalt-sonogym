"""Repeat the reference subdivision diagnostic without changing lateral evidence."""

from unittest.mock import patch

import numpy as np

from . import stage1_landmark_v72 as decoder
from .stage1_landmark_v7_study import outputs
from .stage1_landmark_v72_controls import sides_v7
from .stage1_landmark_v72_study import metrics
from .stage1_landmark_v73_investigation import split_by_reference


def check_subdivision(record,x,p,raw,anchors,fit,cfg,v71,v7,baseline):
    line,sides=sides_v7(raw,anchors["historic"],v7)
    side_by_parent={q["parent"]:side for q,side in zip(raw,sides)}
    frozen_side=outputs(len(x),baseline)["side"]
    out={}
    for name,k in (("all_parts",None),("SAP",1)):
        revised=split_by_reference(record,x,p,raw,part=k)
        with (patch.object(decoder,"sides_v7",lambda rr,*_: (line,[side_by_parent[r["parent"]] for r in rr])),
              patch.object(decoder,"geometric_side",lambda r,*_: side_by_parent[r["parent"]])):
            d=decoder.decode(x,p,revised,anchors,fit,cfg,v71,v7,"P3")
        arr=outputs(len(x),d)
        original_count=len(arr["side"])
        prototype_differences=int(np.sum(arr["side"]!=frozen_side))
        arr["side"]=frozen_side.copy()
        assert sum(len(q["vertices"]) for q in revised)==sum(len(q["vertices"]) for q in raw)
        m=metrics(record,d,arr,v7,detail=False)
        out[name]={key:m[key] for key in ("lumbar_joint","level","part_joint","owner_slots","relative","starting_validated",
                                         "correct_joint_levels")}
        out[name].update(raw_regions=len(raw),revised_regions=len(revised),vertices=original_count,
                         side_changes_removed_in_scoring=prototype_differences)
    return out
