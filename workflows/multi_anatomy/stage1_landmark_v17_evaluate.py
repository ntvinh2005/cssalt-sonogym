"""Score sealed V17 actors on the native and matched V3 reference domains."""

from fcntl import LOCK_EX,flock
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist

from run_stage1_confirmation import file_sha256,read_json
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v81_data import emit,receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v9_evaluate import score_prediction
from .stage1_landmark_v9_model import supervision
from .stage1_landmark_v11_data import V9
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v131_evaluate import reference_domains
from .stage1_landmark_v134b_priors import qualified_owners
from .stage1_landmark_v17 import TEST_DOMAIN
from .stage1_landmark_v17_actor import fold_for
from .stage1_landmark_v17_data import FOLDS,V3,measured
from .stage1_model_a_v2_evaluate import Geometry,native_score

PARTS=("TP","SAP","SP","Sacrum")


def shared(before,after,matched,previously,lumbar):
    base=before&matched&previously
    changed=base&~after
    gained=after&~before&matched&previously
    return {"shared":int((matched&previously).sum()),"preserved":int((base&after).sum()),
            "damaged":int(changed.sum()),"gained":int(gained.sum()),
            "lumbar_preserved":int((lumbar&base&after).sum()),
            "lumbar_damaged":int((lumbar&changed).sum()),"lumbar_gained":int((lumbar&gained).sum())}


def appearance(pred,ref):
    membership=pred["membership"]
    xyz=pred["xyz_mm"]
    instance=score_prediction(membership,pred["semantic"],ref["truth"],ref["references"])
    matches=[]
    for row,original in zip(instance["references"],ref["references"],strict=True):
        i=row["matched_cluster"]
        if i is None:
            continue
        matched=xyz[membership==instance["clusters"][i]["instance_id"]]
        target=xyz[original["vertices"]]
        bounds=lambda p:np.percentile(p,90,axis=0)-np.percentile(p,10,axis=0)
        matches.append({"part":row["part"],"identity":row["identity"],"purity":instance["clusters"][i]["purity"],
                        "coverage":len(np.intersect1d(original["vertices"],np.flatnonzero(
                            membership==instance["clusters"][i]["instance_id"])))/len(target),
                        "center_error_mm":float(np.linalg.norm(np.median(matched,axis=0)-np.median(target,axis=0))),
                        "extent_error_mm":np.abs(bounds(matched)-bounds(target))})
    e=pred["embedding"]
    sep={n:[] for n in ("intra","inter","hard_positive","hard_negative")}
    for at,group,n,pos,neg in supervision(xyz,ref["truth"],ref["part"],read_json(V9)["hard_negative_distance_mm"],61):
        centers=np.stack([e[at[group==i]].mean(0) for i in range(n)])
        sep["intra"].extend(np.linalg.norm(e[at]-centers[group],axis=1))
        sep["inter"].extend(pdist(centers))
        for name,pairs in (("hard_positive",pos),("hard_negative",neg)):
            sep[name].extend(np.linalg.norm(e[pairs[:,0]]-e[pairs[:,1]],axis=1))
    known=ref["part"]>=0
    confusion=np.zeros((4,5),dtype=int)
    np.add.at(confusion,(ref["part"][known],pred["semantic"][known]),1)
    return {"parts":instance["groups"],"strict_matches":matches,"confusion":confusion,
            "embedding_separation":{k:{"n":len(v),"mean":float(np.mean(v)) if v else None,
                                        "median":float(np.median(v)) if v else None} for k,v in sep.items()}}


def graph_diagnostics(card,pred,ref):
    owners=qualified_owners(pred,card["nodes"],ref)
    known=reference_domains(ref)["target_semantic"]
    labels=ref["owner"]
    member=pred["membership"]
    counts={int(i):np.bincount(labels[known&(member==i)],minlength=6) for i in np.unique(member[member>=0])}
    scored=[]
    for (i,j),p in zip(card["edges"],card["probabilities"]["learned"],strict=True):
        if i in owners and j in owners:
            scored.append((i,j,owners[j]-owners[i],int(np.argmax(p))-4,float(p[owners[j]-owners[i]+4])))
    view={}
    for arm,result in card["graph_arms"].items():
        if not result["relative"]:
            continue
        partition=result["relative"][0]
        component={i:(c,r) for c,rows in enumerate(partition) for i,r in rows}
        available=[(component[j][1]-component[i][1],target) for i,j,target,_,_ in scored
                   if i in component and j in component and component[i][0]==component[j][0]]
        ideal=sum(max(sum(int(counts[i][r+shift]) for i,r in group) for shift in
                      range(1,6-max(r for _,r in group))) for group in partition)
        raw_level=maps(pred,result["numbering"])[0]
        trans=result["absolute_candidates"][0]
        view[arm]={"qualified_edge_coverage":len(available),"correct_offsets":sum(a==b for a,b in available),
                   "ideal_translation_correct":ideal,"measured_translation_correct":int((known&(raw_level==labels)).sum()),
                   "components":len(partition),"assigned_nodes":len(component),
                   "legal_translations":sum(len(q["translations"]) for q in trans),
                   "admissible_translations":sum(bool(t["passed"]) for q in trans for t in q["translations"]),
                   "solver":card["solvers"][arm]}
    ranked=[]
    for candidate in card["inventory"]:
        value=sum(int(counts[i][l]) for i,l in ((int(i),l) for i,l in candidate["completed"].items()))
        ranked.append({"id":candidate["identity"],"rank":candidate.get("rank"),"score":candidate.get("score"),
                       "correct":value,"changed_measured":candidate["changed"],
                       "sources":sorted({p["family"] for p in candidate["provenance"]}),
                       "decision":card["p2"].get(str(candidate["identity"]))})
    return {"edges":len(card["edges"]),"qualified":len(scored),"correct":sum(t==p for _,_,t,p,_ in scored),
            "edge_receipts":scored,"selected_candidate":card["selected_id"],"candidates":ranked,"groups":view}


def evaluate(root,out,sid,case):
    baseline=root/V3
    archived=sealed(baseline/"evaluation"/f"{sid}.json")
    geom=Geometry(root,sid,case,npz(baseline/"supervision"/sid/"rays.npz"))
    lumbar=geom.fixed["part"]<3
    references,fixed,results,layers={},{},{},{}
    arms=("E0","E1",*TEST_DOMAIN,"E5")+(("E5-control",) if case["cohort"]!="D28" else ())
    for arm in arms:
        folder=(baseline if arm in ("E0","E1") else out)/"pipeline"/arm/sid
        card=sealed(folder/"actor.json")
        check(folder/"prediction.npz",card["sha256"])
        pred=npz(folder/"prediction.npz")
        cloud=Path(card["reconstruction_dir"])
        if cloud not in references:
            raw,fused,mapping=measured(cloud)
            ref,info=geom.native(raw,fused,pred)
            references[cloud]=(ref,fused["xyz_mm"],mapping,info)
        ref,xyz,mapping,info=references[cloud]
        np.testing.assert_array_equal(pred["xyz_mm"],xyz)
        np.testing.assert_array_equal(pred["raw_to_fused"],mapping)
        np.testing.assert_array_equal(pred["vertex_index"],np.arange(len(xyz)))
        native=native_score(pred,card["numbering"],ref,card["inventory"])
        merged,part_level,correct,index=geom.fixed_result(pred)
        fixed[arm]=(correct,merged)
        stats={"support":len(merged),"lumbar_support":int(lumbar.sum()),"reconstructed":int(merged.sum()),
               "part_level":int(part_level.sum()),"full_identity":int(correct.sum()),
               "lumbar_reconstructed":int((lumbar&merged).sum()),
               "lumbar_correct":int((lumbar&correct).sum())}
        if arm in ("E0","E1"):
            for k in ("support","full_identity","lumbar_correct"):
                if stats[k]!=archived["e2e"][arm]["fixed"][k]:
                    raise ValueError(f"Baseline fixed domain mismatch for {sid} {arm} {k}")
            for k in ("correct","qualified"):
                if native["numbering"][k]!=archived["e2e"][arm]["native"]["numbering"][k]:
                    raise ValueError(f"Baseline native domain mismatch for {sid} {arm} {k}")
        comps={a:shared(fixed[a][0],correct,merged,fixed[a][1],lumbar) for a in ("E0","E1") if a in fixed}
        results[arm]={"fixed":stats,"shared":comps,"native":native,"representation":appearance(pred,ref),
                      "graph":graph_diagnostics(card,pred,ref),"transfer":info,
                      "cloud_sha256":file_sha256(cloud/"actor.json"),"model_b":card["model_b"],
                      "actor_sha256":file_sha256(folder/"actor.json")}
        layers.update({f"{arm}_reference_part":ref["part"],f"{arm}_reference_level":ref["owner"],
                       f"{arm}_reference_side":ref["side"],f"{arm}_fixed_correct":correct,
                       f"{arm}_fixed_index":index,f"{arm}_vertex_index":pred["vertex_index"]})
    dest=out/"evaluation"/f"{sid}.json"
    official=archived["e2e"]["E1"].get("official_native")
    receipt(dest,{"cohort":case["cohort"],"arms":results,"official_v3_native":official,
                  "reference_sha256":emit(dest.with_suffix(".npz"),**geom.fixed,**layers)})
    print("Verified V17",sid,{key:r["fixed"]["lumbar_correct"] for key,r in results.items()},flush=True)


def run(root,out,shard="0",workers="1"):
    plan=sealed(out/"plan.json")
    if shard=="d28-ready":
        ids=[sid for f in FOLDS if (out/"adaptation"/"E5"/f"{f}-actors.sha256").exists()
             for sid in plan["splits"][f]["held"]]
    elif shard in plan["splits"]:
        ids=plan["splits"][shard]["held"]
    else:
        ids=sorted(plan["cases"])[int(shard)::int(workers)]
    locks=out/".locks"
    locks.mkdir(exist_ok=True)
    for sid in ids:
        case=plan["cases"][sid]
        for arm in ("E5",)+(("E5-control",) if case["cohort"]!="D28" else ()):
            stage=fold_for(plan,sid)
            sealed(out/"adaptation"/arm/f"{stage}-actors.json")
        with (locks/f"evaluate-{sid}.lock").open("a") as lock:
            flock(lock,LOCK_EX)
            existing=out/"evaluation"/f"{sid}.json"
            if existing.with_suffix(".sha256").exists():
                result=sealed(existing)
                check(existing.with_suffix(".npz"),result["reference_sha256"])
                for arm,row in result["arms"].items():
                    archive=root/V3 if arm in ("E0","E1") else out
                    check(archive/"pipeline"/arm/sid/"actor.json",row["actor_sha256"])
                continue
            evaluate(root,out,sid,case)


if __name__=="__main__":
    import sys
    root,out,*args=sys.argv[1:]
    run(Path(root),Path(out),*args)
