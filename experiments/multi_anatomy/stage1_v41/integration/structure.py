"""Conditioned structural integration on identical measured V34 vertices."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.multi_anatomy.stage1_v39.structure.archives import arrays, digest, index_for, score, verified_arrays
from experiments.multi_anatomy.stage1_v40.sacrum_transition.evaluate import summarize
from experiments.multi_anatomy.stage1_v40.sacrum_transition.train import canonical_folds, csv_out, json_out
from experiments.multi_anatomy.stage1_v41.local_correction.fitting import Predictor, choose, make_actions

B5 = "B5.4_consistency_joint"


def compose(args):
    cache = args.v40/"global_vertebra/cache"
    folds = canonical_folds(cache/"folds.json")
    local = args.artifacts/"local_correction"
    local_seal = json.loads((local/"actor.json").read_text())
    destination = args.artifacts/"integration"/"structure"
    destination.mkdir(parents=True,exist_ok=True)
    receipts = {}
    for fold in folds:
        output = local/"joint_anchor"/str(fold["name"])
        fit = json.loads((output/"fit.json").read_text())
        path = output/"fit.pt"
        if fit["split"] != fold or digest(path) != fit["checkpoint_sha256"]:
            raise ValueError("Structural model checkpoint or split changed")
        state = torch.load(path,weights_only=True,map_location="cpu")
        model=Predictor(len(state["center"]),"joint_anchor").eval()
        model.load_state_dict(state["state"])
        for case in fold["test"]:
            actor_path = cache/"actor"/f"{case}.npz"
            points = arrays(actor_path)
            verified = local_seal[case]
            local_path = Path(verified["path"])
            if digest(actor_path) != verified["actor_sha256"] or digest(local_path) != verified["prediction_sha256"]:
                raise ValueError("Local output alignment or provenance changed")
            local_predictions = arrays(local_path)
            b5_path = args.artifacts/"transverse_landmarks/scored/maps"/f"{case}.npz"
            b5 = arrays(b5_path)
            b5_levels = b5[B5+"_absolute"]
            b5_groups = b5[B5+"_anonymous"]
            incumbent, side = points["levels"], points["side"]
            risk_levels, risk_side = local_predictions["local_image_level"],local_predictions["local_image_side"]
            if incumbent.shape != b5_levels.shape or b5_groups.shape != incumbent.shape:
                raise ValueError("Global grouping is not on the measured vertex IDs")
            hypotheses=make_actions({**points,"levels":b5_levels},side)
            learned,_,selected,_,anchor=choose({**points,"levels":b5_levels},hypotheses,
                                               (model,state["center"],state["scale"]),"joint_anchor")
            # Require an identifiable measured group and an exact agreement on the edited level.
            local_edit=(risk_levels != incumbent) | (risk_side != side)
            support=(b5_groups>=0) & (b5_levels>0) & (b5_levels == risk_levels)
            agree=support & local_edit
            local_gated=np.where(agree,risk_levels,incumbent)
            side_gated=np.where(agree,risk_side,side)
            safe_global=np.where(learned>0,learned,incumbent)
            predicted = {"E0":incumbent,"E10_B5":b5_levels,"E11_B5_joint":learned,
                         "E11_B5_joint_fallback":safe_global,"E12_local_global_agreement":local_gated}
            saved = destination/f"{case}.npz"
            np.savez_compressed(saved,**predicted,side_E12=side_gated,side=side)
            receipts[case]=dict(actor_sha256=digest(actor_path),b5_sha256=digest(b5_path),
                                output_sha256=digest(saved),selected_group=selected,proposed_anchor=anchor,
                                edited_vertices=int(agree.sum()),fit_sha256=fit["checkpoint_sha256"])
    json_out(destination/"actor.json",receipts)


def evaluate(args):
    root=args.artifacts/"integration/structure"
    cache=args.v40/"global_vertebra/cache/actor"
    receipts=json.loads((root/"actor.json").read_text())
    results=[]
    for case,receipt in sorted(receipts.items()):
        predpath=root/f"{case}.npz"
        actorpath=cache/f"{case}.npz"
        if digest(predpath)!=receipt["output_sha256"] or digest(actorpath)!=receipt["actor_sha256"]:
            raise ValueError("Integration paths changed after pre-reference seal")
        actor=arrays(actorpath)
        hypotheses=arrays(predpath)
        refs,_=verified_arrays(args.reference/f"{case}.npz","reference_sha256")
        idx=index_for(actor["xyz"],refs)
        np.testing.assert_array_equal(idx,refs["E0_fixed_index"])
        old,lum=score(actor,hypotheses["E0"],idx,refs)[2],refs["part"]<3
        native=(refs["E0_reference_part"]<3) & np.isin(refs["E0_reference_level"],(1,2,3,4,5))
        for method,level in hypotheses.items():
            if not method.startswith("E"):
                continue
            side=hypotheses["side_E12" if method.startswith("E12") else "side"]
            support,_,good=score(actor,level,idx,refs,side)
            results.append(dict(anatomy=case,mode=method,joint=int((good&lum).sum()),den=int(lum.sum()),
                full=int(good.sum()),full_den=len(lum),gained=int((good&~old&lum).sum()),damaged=int((~good&old&lum).sum()),
                matched=int((support&lum).sum()),abstention_bins=int((support&lum&(level[idx.clip(min=0)]<=0)).sum()),
                native_level_correct=int((native&(level==refs["E0_reference_level"])).sum()),native_level_den=int(native.sum()),
                anchor_target_qualified=False,anchor_error_mm=None,adjacent_target_qualified=False,adjacent_error_mm=None,
                transition_target_qualified=False,transition_error_mm=None))
    csv_out(root/"per_anatomy.csv",results)
    json_out(root/"summary.json",summarize(results,"E0","mode"))
    print({k:v["joint"] for k,v in summarize(results,"E0","mode").items()},flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("compose","score"))
    for key in ("artifacts","v40","reference"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    (compose if args.phase=="compose" else evaluate)(args)


if __name__=="__main__":
    main()
