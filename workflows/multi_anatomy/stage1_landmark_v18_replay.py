"""CPU-only interventions on the exact two frozen V17 geometries."""

import argparse
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v164_actor import P2
from .stage1_landmark_v17_actor import context,fold_for
from .stage1_landmark_v17_data import measured
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v18 import PROTOCOL,actor_source,inputs
from .stage1_landmark_v18_evaluate import fixed_correct
from .stage1_model_a_v2_actor import numbering


def compare(root,out,sid,protocol,v17,manifest):
    stage=fold_for(manifest,sid)
    archives={}
    for rep in ("R2","R3"):
        folder,card,arm=actor_source(root,v17,manifest,sid,rep)
        pred=npz(folder/"prediction.npz")
        archives[rep]=(card,pred,arm)
    f,pred,arm=archives["R2"]
    a,adapted,_=archives["R3"]
    for k in ("vertex_index","xyz_mm","membership","probability","semantic","embedding","raw_to_fused"):
        np.testing.assert_array_equal(pred[k],adapted[k])
    assert f["model_b"]==a["model_b"] and f["reconstruction_dir"]==a["reconstruction_dir"]
    ref_file=v17/"evaluation"/f"{sid}.json"
    check(ref_file.with_suffix(".npz"),sealed(ref_file)["reference_sha256"])
    reference=npz(ref_file.with_suffix(".npz"))
    index=reference[f"{arm}_fixed_index"]
    target=reference[f"{arm}_reference_level"]
    qualified=(target>0)&np.isin(reference[f"{arm}_reference_part"],(0,1,2))
    frozen,relation,*static=context(root,stage)
    setup_file=v17/"adaptation"/"E5"/f"{stage}.json"
    check(setup_file,a["adaptation"])
    change=sealed(setup_file)
    changed=change["setup"]
    learned=change["relation"]
    intervention={
        "frozen":(frozen,relation),
        "bias-only":({**frozen,"prior":{**frozen["prior"],"bias":changed["prior"]["bias"]}},relation),
        "relations-only":(frozen,learned),
        "S2-only":({**frozen,"head":changed["head"]},relation),
        "margin-scale-only":({**frozen,"margin_unit":changed["margin_unit"]},relation),
        "adapted":(changed,learned),
        "restore-S2-on-adapted":({**changed,"head":frozen["head"]},learned),
    }
    raw,fused,mapping=measured(Path(f["reconstruction_dir"]))
    results={}
    for name,(setup,fit) in intervention.items():
        target_file=out/"replay"/sid/f"{name}.json"
        if target_file.with_suffix(".sha256").exists():
            results[name]=sealed(target_file)
            continue
        graph,pick=numbering(pred,raw,mapping,setup,fit,*static,record_rejections=True,rank_examples=True)
        record=pick["arms"][P2]
        level=maps(pred,record["numbering"])[0]
        for base,repid in (("frozen","R2"),("adapted","R3")):
            if name==base:
                np.testing.assert_array_equal(level,archives[repid][1]["level"],err_msg=f"{sid} {base} replay endpoint")
        good=fixed_correct(pred,reference,index,level)
        candidates=pick["candidates"]
        score=next(c.get("score") for c in candidates if c["identity"]==record["id"])
        # Archived vector and features from an actual ranked hypothesis, never reconstructed by the evaluator.
        ranking=[{"id":r["identity"],"raw_index":r["id"],"score":r["score"],"feature_vector":r["features"],
                  "origin":r["family"]} for r in pick["rank_examples"]]
        results[name]={"native":int(((level==target)&qualified).sum()),"native_domain":int(qualified.sum()),
                       "fixed_lumbar":int((good&(reference["part"]<3)).sum()),
                       "selected":record["id"],"score":score,"reason":record["why"],
                       "anchor_s":record["numbering"]["anchor"].get("s"),
                       "candidate_sha256":[r["point_sha256"] for r in candidates],
                       "ranking":ranking,"margin_unit":setup["margin_unit"],
                       "bias_changed":setup["prior"]["bias"]!=frozen["prior"]["bias"],
                       "candidate_count":len(candidates),"protocol_sha256":file_sha256(PROTOCOL)}
        receipt(target_file,results[name])
        print(sid,name,results[name]["native"],results[name]["fixed_lumbar"],flush=True)
    receipt(out/"replay"/f"{sid}.json",{"case":sid,"checkpoint":f["model_b"],
            "reconstruction":f["reconstruction_dir"],"source_adaptation":a["adaptation"],
            "interventions":results})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("anatomy")
    args=cli.parse_args()
    p,v17,m=inputs(args.root,PROTOCOL)
    if args.anatomy not in p["replay_cases"]:
        cli.error("Only predeclared regression cases may be replayed")
    compare(args.root,args.out,args.anatomy,p,v17,m)
