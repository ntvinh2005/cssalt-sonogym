"""Compare counting on shared detections, then seal and score actual map decisions."""

import argparse
import json
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v34_counting import GAP,sequential,spatial
from .stage1_landmark_v34_integrate import c1_detect,owners
from .stage1_landmark_v34_observations import PIXEL_MM
from .stage1_landmark_v81_data import emit,receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_multilane_clouds import cortical_peaks
from .stage1_model_c_v35_capture import PROTOCOL
from .stage1_model_c_v35_evaluate import load_benchmark,repair,scored,window_claims
from .stage1_model_c_v35_tracks import complete_link,count_statistics,structured
from .stage1_model_c_v35_train import ARMS,training_pairs

FIXED = ("V34-spatial","3D-distance")


def association_scores(event,ordinal,group,xyz,cfg):
    actual=np.full(len(event),-1)
    for k,t in enumerate(group):
        actual[t["frames"]]=k
    ids=np.flatnonzero((event==GAP)&(ordinal>0))
    a,b=np.triu_indices(len(ids),1)
    a,b=ids[a],ids[b]
    keep=np.linalg.norm(xyz[a]-xyz[b],axis=1)<=cfg["candidate_radius_mm"]
    a,b=a[keep],b[keep]
    correct=ordinal[a]==ordinal[b]
    accepted=(actual[a]>=0)&(actual[a]==actual[b])
    hard=np.linalg.norm(xyz[a]-xyz[b],axis=1)>8
    adjacent=np.abs(ordinal[a]-ordinal[b])==1
    return dict(assoc_tp=int((correct&accepted).sum()),assoc_fp=int((~correct&accepted).sum()),
                assoc_fn=int((correct&~accepted).sum()),assoc_tn=int((~correct&~accepted).sum()),
                hard_same=int((correct&hard).sum()),hard_recovered=int((correct&hard&accepted).sum()),
                adjacent_pairs=int(adjacent.sum()),adjacent_correct=int((adjacent&~accepted).sum()))


def relation_scores(event,ordinal,xyz,probability,cfg):
    bins=training_pairs(event,ordinal,xyz,cfg["candidate_radius_mm"])
    cm=np.zeros((4,4),dtype=int)
    evaluated=0
    for (k,_hard,_physical_pair),v in bins.items():
        if k<0:
            continue
        a,b,target=v.T
        p=probability[a,b]
        qualified=p.sum(axis=1)>0
        guess=p.argmax(axis=1)
        np.add.at(cm,(target[qualified],guess[qualified]),1)
        evaluated+=int(qualified.sum())
    return dict(relation_correct=int(np.trace(cm)),relation_pairs=evaluated,relation_confusion=cm.tolist())


def decode(arm,scan,events,extra,cfg):
    if arm=="C3-SLIDE":
        return sequential(events),[],[],False
    if arm=="V34-spatial":
        values,tracks=spatial(events,-scan["position"][:,0],merge_mm=8,maximum_gap_mm=7.5,valid=scan["valid"])
        return values,tracks,[],bool(np.any(values>0))
    if arm=="3D-distance":
        dist=np.linalg.norm(scan["position"][:,None]-scan["position"][None],axis=-1)
        probs=np.exp(-dist/12)
        groups=complete_link(scan["position"],events,probs,.45,cfg["max_track_extent_mm"])
        return structured(scan,events,groups,cfg)
    groups=complete_link(scan["position"],events,extra["association"],cfg["association_probability"],cfg["max_track_extent_mm"])
    rel=extra["relation"] if arm in ("C4-Relative","Geometry") else None
    return structured(scan,events,groups,cfg,rel)


def acoustic_echoes(scan):
    """Actor-visible B-mode returns, computed without native interface labels."""
    rules=json.loads(Path("experiments/unity_two_stage_transfer/mbb_direct_sonographic_v2.json").read_text())
    world,frames=[],[]
    for i,image in enumerate(scan["ultrasound"]):
        depth,score,good=cortical_peaks(image,rules)
        present=good.any(axis=0)
        columns=np.flatnonzero(present)
        if not len(columns):
            continue
        j=good[:,columns].argmax(axis=0)
        rows=depth[j]
        basis=scan["rotation"][i]
        origin=scan["position"][i]
        world.append(origin+(columns-image.shape[1]//2)[:,None]*PIXEL_MM*basis[:,0]+rows[:,None]*PIXEL_MM*basis[:,2])
        frames.extend([int(scan["frame"][i])]*len(columns))
    return dict(xyz=np.concatenate(world) if world else np.empty((0,3)),frame=np.asarray(frames,dtype=int))


def model_counts(pred, threshold):
    p=pred["probability"]
    e=np.where(p.max(1)>=threshold,p.argmax(1),-1)
    return p,e


def perturbations(arm,scan,events,extra,truth,cfg,eligible):
    rows=[]
    n=len(events)
    idx=np.arange(n)
    front=idx[scan["lane"]==0]
    if len(front) < 4:
        return rows
    center=len(front)//2
    windows={"forward":front,"reverse":front[::-1],
             "missing_middle":np.r_[front[:center-4],front[center+4:]],
             "low_density":front[::2],"with_repeat":idx}
    for name,ix in windows.items():
        restricted={k:scan[k][ix] for k in ("position","valid","lane","frame")}
        e=events[ix]
        values,tracks,_,_=decode(arm,restricted,e,{k:extra[k][np.ix_(ix,ix)] for k in ("association","relation")},cfg)
        # Perturbation eligibility depends on coverage after the intentional mask.
        got=truth["event"][ix]
        levels=truth["ordinal"][ix]
        full=len(set(levels[got==GAP].tolist()))==5 and bool(np.any(got==0))
        rows.append(dict(perturbation=name,original_complete=eligible,**count_statistics(got,levels,e,values,full,tracks)))
    return rows


def run(root,old,dataset,model_dir,out,cfg):
    data=sealed(dataset/"dataset.json")
    gate=sealed(model_dir/"training_gate.json")
    if gate["decision"]!="train_compact":
        receipt(out/"decision.json",dict(status="training_unavailable",source=file_sha256(model_dir/"training_gate.json")))
        return
    rows=[]
    perturbed=[]
    class_rows=[]
    c1_rows=[]
    actual=[]
    sealed_actors={}
    for slot in data["records"]:
        case,arm,role = (slot[i] for i in ("case","arm","role"))
        if role not in ("validation","held"):
            continue
        if not slot.get("valid",0):
            for name in (*FIXED,*ARMS,"C4-Relative-shuffled"):
                rows.append(dict(case=case,domain=arm,role=role,method=name,support="own_predictions",
                                 attempted=1,eligible_complete=False,exact=False,partial_exact=False,status=slot["status"]))
            continue
        source=dataset/case/arm
        inputs=sealed(source/"observations.json")
        check(source/"observations.npz",inputs["arrays"])
        scan=npz(source/"observations.npz")
        predictions={}
        for name in ARMS:
            modes=("native","shuffled") if name=="C4-Relative" else ("native",)
            for mode in modes:
                p=model_dir/name/"predictions"/case/arm/f"{mode}.npz"
                proof=sealed(p.with_suffix(".json"))
                check(p,proof["arrays"])
                if proof["scan"]!=inputs["arrays"]:
                    raise ValueError("Actor prediction scan mismatch")
                predictions[name if mode=="native" else name+"-shuffled"]=npz(p)
        actor=predictions["C4-Relative"]
        probability,detected=model_counts(actor,cfg["class_probability"])
        absolute,tracks,relationships,anchor=decode("C4-Relative",scan,detected,actor,cfg)
        base,repaired,_=load_benchmark(old,case)
        echoes=acoustic_echoes(scan)
        supports=owners(base,scan,echoes,dict(echo_match_mm=2.,min_returns=5,group_share=.65))
        claims,links=window_claims(detected,scan,tracks,supports)
        original=repaired["levels"][0]
        research,whole=repair(base,original,claims,links,False)
        guarded,_=repair(base,original,claims,links,True)
        dest=out/"actor"/case/arm/"map.npz"
        sha=emit(dest,unrestricted=research,safeguarded=guarded,baseline=original,ordinal=absolute,events=detected,
                 vertex=base["vertex"],xyz_mm=base["xyz_mm"],part=base["part"],side=base["side"],
                 membership=base["membership"])
        receipt(dest.with_suffix(".json"),dict(arrays=sha,tracks=tracks,relationships=relationships,anchor=anchor,
                evidence=links,whole_chain=whole,claim=claims,scan=inputs["arrays"],public_echo_frames=len(supports)))
        sealed_actors[f"{case}/{arm}"]=file_sha256(dest.with_suffix(".json"))

        # This is the first access to the reference artifacts in scoring.
        truth_card=sealed(source/"supervision.json")
        check(source/"supervision.npz",truth_card["arrays"])
        truth=npz(source/"supervision.npz")
        events,ordinal=truth["event"],truth["ordinal"]
        eligible=bool(truth_card["summary"]["complete"])
        c1=c1_detect(root,case,scan,out/"c1"/case/f"{arm}.npz")
        if c1 is not None:
            good=(events==GAP)&(ordinal==1)
            c1_rows.append(dict(case=case,role=role,domain=arm,qualified=int(good.sum()),
                                true_positive=int((c1&good).sum()),false_positive=int((c1&(events>=0)&~good).sum())))
        for name,data_pred in predictions.items():
            prob,own=model_counts(data_pred,cfg["class_probability"])
            verdict=prob.argmax(1)
            cm=np.zeros((3,3),dtype=int)
            eligible_event=events>=0
            np.add.at(cm,(events[eligible_event],verdict[eligible_event]),1)
            class_rows.append(dict(case=case,domain=arm,role=role,method=name,
                                   confusion=cm.tolist(),qualified=int(cm.sum()),correct=int(np.trace(cm)),
                                   abstained=int((own<0).sum())))
            family=name.removesuffix("-shuffled")
            decoder=family if family in ("C3-SLIDE","Geometry","C4-Image","C4-Association","C4-Relative") else "3D-distance"
            plans=[("own_predictions",own)]
            if family in ("Geometry","C4-Image","C4-Association","C4-Relative"):
                plans += [("shared_predictions",detected),("qualified_events",events)]
            for support,e in plans:
                pred,groups,adj, anchored=decode(decoder,scan,e,data_pred,cfg)
                z=count_statistics(events,ordinal,e,pred,eligible,groups)
                rows.append(dict(case=case,domain=arm,role=role,method=name,support=support,
                                 attempted=1,status="measured",anchor=anchored,**z,
                                 **association_scores(events,ordinal,groups,scan["position"],cfg),
                                 **relation_scores(events,ordinal,scan["position"],data_pred["relation"],cfg)))
            if name in ("C3-SLIDE","C4-Relative"):
                for row in perturbations(decoder,scan,own,data_pred,truth,cfg,eligible):
                    perturbed.append(dict(case=case,role=role,domain=arm,method=name,**row))
        for name in FIXED:
            for support,e in (("own_predictions",detected),("shared_predictions",detected),("qualified_events",events)):
                pred,groups,_, anchored=decode(name,scan,e,actor,cfg)
                rows.append(dict(case=case,domain=arm,role=role,method=name,support=support,
                                 attempted=1,status="measured",anchor=anchored,
                                 **count_statistics(events,ordinal,e,pred,eligible,groups),
                                 **association_scores(events,ordinal,groups,scan["position"],cfg)))
        for name,levels in (("E0+S1",base["levels"][0]),("V34",original),("unrestricted",research),("safeguarded",guarded)):
            z=scored(root,case,base,original,levels)
            z.update(new_catastrophe=bool(z["lumbar"]<.25*z["denominator"] and
                     (z["lumbar"]-z["lumbar_gained"]+z["lumbar_damaged"])>=.25*z["denominator"]))
            actual.append(dict(case=case,domain=arm,role=role,method=name,**z))
        print("scored",case,arm,"linked",len(claims),flush=True)
    out.mkdir(parents=True,exist_ok=True)
    for name,table in (("counting",rows),("classification",class_rows),("robustness",perturbed),
                        ("map_accuracy",actual),("C1",c1_rows)):
        write_csv(out/f"{name}.csv",table)
    receipt(out/"actor_seal.json",sealed_actors)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","old","dataset","model_dir","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    import torch
    torch.set_num_threads(1)
    run(a.root,a.old,a.dataset,a.model_dir,a.out,json.loads(PROTOCOL.read_text()))


if __name__=="__main__":
    main()
