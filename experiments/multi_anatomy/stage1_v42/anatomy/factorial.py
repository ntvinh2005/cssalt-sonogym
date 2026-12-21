"""Score the frozen 2×2 on common fixed bins, with observation lineage per cell."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.multi_anatomy.stage1_v39.structure.archives import arrays,digest,index_for,verified_arrays
from experiments.multi_anatomy.stage1_v40.sacrum_transition.train import csv_out,json_out
from .train import Bank,score_actor


def cells_for(args,fold,case,ref):
    rows, masks, poses = {}, {}, {}
    locked_policy=digest(args.scratch_maps/f"fold-{fold['fold']}"/"lock.json")
    for detector,predroot in (("scratch",args.scratch_maps),("dual",args.dual_maps)):
        root=args.lineage/detector
        source=root/f"fold-{fold['fold']}"/"outer"
        bank=Bank(source,fold,fold["fit"],"outer",fold["validation"]+fold["test"],True,root)
        observed=bank.record(case)
        measured_dir=root/"measured"/case
        measured=json.loads((measured_dir/"actor.json").read_text())
        if (measured["case"]!=case or measured["detector"]!=detector or
            measured["observations_sha256"]!=bank.actor[case]["measured_sha256"] or
            measured["observations_sha256"]!=digest(measured_dir/"observations.npz")):
            raise ValueError("Actor and measured cloud ledger are incompatible")
        if measured["threshold"]!=.45 or measured["fusion_mm"]!=1.5:
            raise ValueError("Fixed admission or fusion changed across cells")
        source=measured["frame_input_sha256"]
        if set(source)!={"images.npy","rays.npz"}:
            raise ValueError("Image or raw tracked-pose identity is missing")
        poses[detector]=(source,int(measured["frames"]))
        predpath=predroot/f"fold-{fold['fold']}"/f"{case}.npz"
        card=json.loads(predpath.with_suffix(".json").read_text())
        if detector=="dual" and card.get("policy_source_sha256")!=locked_policy:
            raise ValueError("Dual measurements used a different structural policy")
        if observed.sha!=card["actor_sha256"] or digest(predpath)!=card["candidate_hash"] or card["case"]!=case:
            raise ValueError("Factorial comparison does not share sealed detector-specific observations")
        predictions=arrays(predpath)
        np.testing.assert_array_equal(predictions["base"],observed.actor["incumbent_levels"])
        correspondence=index_for(observed.actor["xyz"],ref)
        for arm in ("base","risk"):
            cell=f"{detector}_{arm}"
            seen,_,mask=score_actor(observed.actor,predictions[arm],correspondence,ref)
            rows[cell]=(seen,mask,predictions[arm],correspondence)
            masks[cell]=mask
    if poses["scratch"]!=poses["dual"]:
        raise ValueError("Factorial detector cells do not share acquired images and tracked poses")
    return rows,masks


def score(args):
    protocol=json.loads(args.protocol.read_text())
    if digest(args.folds)!=protocol["manifests"]["anatomy_outer_v40"]:
        raise ValueError("The prospective factorial folds changed")
    folds=json.loads(args.folds.read_text())
    unit_rows=[]
    for fold in folds:
        for case in sorted(fold["test"]):
            ref,_=verified_arrays(args.reference/f"{case}.npz","reference_sha256")
            rows,masks=cells_for(args,fold,case,ref)
            lumbar=ref["part"]<3
            baseline=masks["scratch_base"]
            for cell,(seen,mask,level,correspondence) in rows.items():
                support=seen&lumbar
                unnumbered=int((level[correspondence[support]]<=0).sum())
                unit_rows.append(dict(case=case,fold=fold["fold"],cell=cell,
                    fixed_lumbar=int(lumbar.sum()),joint=int((mask&lumbar).sum()),full=len(mask),full_joint=int(mask.sum()),
                    matched=int(support.sum()),unnumbered=unnumbered,missing=int((lumbar&~seen).sum()),
                    gained=int((mask&~baseline&lumbar).sum()),damaged=int((~mask&baseline&lumbar).sum()),
                    retained=int((mask&baseline&lumbar).sum()),prior=int((baseline&lumbar).sum())))
    arms={}
    for method in {r["cell"] for r in unit_rows}:
        items=[r for r in unit_rows if r["cell"]==method]
        assert len(items)==44
        keys=("joint","fixed_lumbar","full_joint","full","gained","damaged","retained","prior","matched","unnumbered","missing")
        total={k:sum(r[k] for r in items) for k in keys}
        assert total["joint"]-total["prior"]==total["gained"]-total["damaged"]
        assert total["fixed_lumbar"]==28138 and total["full"]==82788
        d=np.array([(r["joint"]-r["prior"])/r["fixed_lumbar"] for r in items])
        boot=np.random.default_rng(420841).integers(0,len(items),size=(10000,len(items)))
        lo,hi=np.quantile(d[boot].mean(axis=1),[.025,.975])
        arms[method]=dict(**total,macro_delta=float(d.mean()),ci=[float(lo),float(hi)])
    interaction=arms["dual_risk"]["joint"]-arms["dual_base"]["joint"]-arms["scratch_risk"]["joint"]+arms["scratch_base"]["joint"]
    by_case={}
    for r in unit_rows:
        by_case.setdefault(r["case"],{})[r["cell"]]=r["joint"]/r["fixed_lumbar"]
    did=np.array([r["dual_risk"]-r["dual_base"]-r["scratch_risk"]+r["scratch_base"]
                  for r in by_case.values()])
    bootstrap=np.random.default_rng(420841).integers(0,len(did),size=(10000,len(did)))
    limits=np.quantile(did[bootstrap].mean(axis=1),(.025,.975))
    loo=(did.sum()-did)/(len(did)-1)
    args.output.mkdir(parents=True,exist_ok=True)
    csv_out(args.output/"factorial_private.csv",unit_rows)
    json_out(args.output/"factorial.json",dict(denominator_frozen=True,population=44,cells=arms,
              pooled_joint_interaction_bins=interaction,observer_changed_in_detector_contrast=True,
              exact_source_image_pose_hash_parity=True,transferred_clean_policy_hash_verified=True,
              per_anatomy_difference_in_differences=float(did.mean()),paired_ci=limits.tolist(),
              leave_one_out=[float(loo.min()),float(loo.max())],bootstrap_draws=10000))
    print({key:v["joint"] for key,v in arms.items()},flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for opt in ("protocol","folds","lineage","scratch_maps","dual_maps","reference","output"):
        p.add_argument("--"+opt.replace("_","-"),dest=opt,type=Path,required=True)
    score(p.parse_args())


if __name__=="__main__":
    main()
