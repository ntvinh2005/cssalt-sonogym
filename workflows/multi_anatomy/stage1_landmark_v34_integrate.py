"""Test learned C3 gap constraints on complete baseline-anchored measured maps."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v29_evaluate import reference
from .stage1_landmark_v29_metrics import compare_fixed, fields, preservation
from .stage1_landmark_v31_evaluate import fixed_index
from .stage1_landmark_v34_counting import BONE, GAP, SACRUM, spatial
from .stage1_landmark_v34_repair import read_map
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_transition_v152_model import Transition, grid


def c1_route(root, case):
    original = root/"stage1-model-b-v15-2-20261209"
    replicas = root/"stage1-model-b-v22/detector_replicas"
    for route in (original,*sorted(replicas.iterdir())):
        split=sealed(route/"split.json")
        if case in split["held"] and case not in split["train"]+split["calibration"]:
            return route,split
    return None,None


def c1_detect(root, case, scan, dest):
    route,split=c1_route(root,case)
    if route is None:
        return None
    policy=sealed(route/"policy.json")["arms"]["C1"]
    checkpoint=route/"models/C1/checkpoint.pt"
    check(checkpoint,policy["checkpoint_sha256"])
    model=Transition(1).eval()
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
    pixels=scan["ultrasound"]
    if pixels.max()<=1.001:
        pixels=pixels*255
    scores,uv,concentration=[],[],[]
    xy=grid(torch.device("cpu"))
    with torch.inference_mode():
        for image in np.array_split(pixels,max(1,int(np.ceil(len(pixels)/16)))):
            present,heat=model(torch.as_tensor(image[:,None]))
            heat=heat.flatten(2).softmax(dim=-1)
            peak=xy[heat.argmax(-1)]
            mass=(heat*(torch.linalg.vector_norm((xy-peak[:,:,None])*.5,dim=-1)<=4)).sum(-1)
            scores.append(present.sigmoid().numpy())
            uv.append(peak.numpy())
            concentration.append(mass.numpy())
    score=np.concatenate(scores)
    uv=np.concatenate(uv)
    concentration=np.concatenate(concentration)
    length=np.linalg.norm(np.diff(uv,axis=1)[:,0]*.5,axis=1)
    accepts=(score>=policy["threshold"]) & (concentration.min(1)>=.1) & (3<=length) & (length<=22)
    stamp=emit(dest,score=score,uv=uv,mass=concentration,accepted=accepts)
    receipt(dest.with_suffix(".json"),dict(arrays=stamp,checkpoint=file_sha256(checkpoint),
                              lineage={"train":split["train"],"calibration":split["calibration"]},
                              threshold=policy["threshold"],role="held C1 on novel robot frames",
                              scope="L5–S1 landmark detection with heatmap quality safeguards"))
    return accepts


def owners(base, scan, public, cfg):
    """Associate measured returns to unambiguous existing anatomical groups."""
    near, ptr = cKDTree(base["xyz_mm"]).query(public["xyz"],k=2)
    member = base["membership"]
    i,j = ptr.T
    assignment = member[i].astype(int)
    assignment[base["part"][i]==3] = -2
    alternative = np.where(base["part"][j]==3,-2,member[j])
    valid = (near[:,0]<=cfg["echo_match_mm"]) & ((assignment==alternative) | (near[:,1]-near[:,0]>.25))
    result = {}
    for frame in scan["frame"]:
        k = valid & (public["frame"]==frame) & (assignment!=-1)
        group = Counter(assignment[k])
        if not group:
            continue
        leading,count = group.most_common(1)[0]
        if count>=cfg["min_returns"] and count>=cfg["group_share"]*sum(group.values()):
            result[int(frame)] = int(leading)
    return result


def association(scan, events, tracks, matched, cfg):
    x = -scan["position"][:,0]
    claim = {}
    contradictory = set()
    evidence = []
    for track in tracks:
        count = track["absolute_ordinal"]
        if not count:
            continue
        requirements = {}
        witnesses = []
        for f in track["frames"]:
            same_pass = scan["lane"]==scan["lane"][f]
            close = abs(x-x[f])<=cfg["neighbor_mm"]
            # A detected and registered BONE/SACRUM observation must be bound
            # to a coherent set of measured points. A gap does not label a slab.
            before = np.flatnonzero(same_pass & close & (x<x[f]) & (events==(SACRUM if count==1 else BONE)))
            after = np.flatnonzero(same_pass & close & (x>x[f]) & (events==BONE))
            get = lambda a: [matched[int(scan["frame"][k])] for k in a if int(scan["frame"][k]) in matched]
            a,b = set(get(before)),set(get(after))
            if len(a)!=1 or len(b)!=1 or a==b:
                continue
            left, right = next(iter(a)),next(iter(b))
            if right<0 or (count==1 and left!=-2) or (count>1 and left<0):
                continue
            witnesses.append((left,right,int(f)))
        unique = {(a,b) for a,b,_ in witnesses}
        if len(witnesses)<cfg["min_gap_observations"] or len(unique)!=1:
            continue
        lower,upper = next(iter(unique))
        requirements[upper]=6-count
        if count>1:
            requirements[lower]=7-count
        for g,level in requirements.items():
            if g in claim and claim[g]!=level:
                contradictory.add(g)
            claim[g]=level
        evidence.append(dict(track=track["relative_track"],absolute_ordinal=count,clusters=requirements,
                             observations=[f for _,_,f in witnesses]))
    return ({} if contradictory else claim),evidence,sorted(contradictory)


def decide(base, repaired, claim):
    cluster_map = {}
    for group in claim:
        vertex = np.flatnonzero(base["membership"]==group)
        if not len(vertex):
            raise ValueError("Gap evidence referenced unmeasured support")
        cluster_map[group] = vertex
    original=base["levels"][0]
    if not claim:
        return original, None
    eligible=[]
    for i,level in enumerate(repaired["levels"]):
        if any(np.any(level[indices]!=claim[g]) for g,indices in cluster_map.items()):
            continue
        changed = level!=original
        # A replacement may use only directly verified coherent instance
        # changes. No unrelated region changes are imported with the donor.
        if not changed.any() or not np.all(np.isin(base["membership"][changed],list(claim))):
            continue
        eligible.append((int(changed.sum()),i))
    if not eligible:
        return original,None
    _,i=min(eligible)
    return repaired["levels"][i],i


def run(root, v32, campaign, cfg, count_cfg, event_threshold):
    output=campaign/"integration"
    output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    acquired=campaign/"observations"
    baseline=sealed(campaign/"repair/actor_seal.json")
    available=campaign/"c3/training_decision.json"
    if not available.is_file():
        raise ValueError("C3 campaign has no sealed training decision")
    training=sealed(available)
    actor_seal={}
    c1_files={}
    for case in count_cfg["inner"]:
        bank=acquired/case/"robot"
        if not bank.exists():
            continue
        scan,ref_card=npz(bank/"observations.npz"),sealed(bank/"receipt.json")
        check(bank/"observations.npz",ref_card["observations"])
        a=c1_detect(root,case,scan,output/f"{case}-C1.npz")
        if a is not None:
            c1_files[case]=a
        repaired,rr=read_map(Path(baseline["maps"][case]).with_suffix(".npz"))
        path,=(v32/"inventory").glob(f"*/{case}/E0-S1.npz")
        base,card=read_map(path)
        pred=campaign/"c3/C3-Spatial/predictions"/case/"native.npz"
        claim={}; traces=[]; conflicts=[]; tracks=[]; image_events=None; ordinal=None
        if training.get("route")=="robot" and pred.exists():
            decision=sealed(pred.with_suffix(".json"))
            check(pred,decision["probabilities"])
            if decision["observation"]!=ref_card["observations"]:
                raise ValueError("Prediction does not match actual registered robot scan")
            probability=npz(pred)["probability"]
            image_events=np.where(probability.max(1)>=event_threshold,probability.argmax(1),-1)
            ordinal,tracks=spatial(image_events,-scan["position"][:,0],valid=scan["valid"],
                         merge_mm=count_cfg["merge_mm"],maximum_gap_mm=count_cfg["max_sweep_discontinuity_mm"])
            echo=acquired/case/"sweep_public_echoes.npz"
            check(echo,sealed(echo.with_suffix(".json"))["arrays"])
            claim,traces,conflicts=association(scan,image_events,tracks,owners(base,scan,npz(echo),cfg),cfg)
        level,candidate=decide(base,repaired,claim)
        dest=output/f"{case}-actor.npz"
        sha=emit(dest,level=level,xyz=base["xyz_mm"],part=base["part"],side=base["side"],membership=base["membership"])
        receipt(dest.with_suffix(".json"),dict(arrays=sha,source=card["sha256"],
                repair_inventory=rr["sha256"],selected=candidate,required_levels=claim,evidence=traces,
                contradictory_groups=conflicts,actor_tracks=tracks,actor_count=ordinal,
                actor_events=image_events,scope="robot inner-validation pilot; no anatomy-specific rules"))
        actor_seal[case]=file_sha256(dest.with_suffix(".json"))
    receipt(output/"actor_seal.json",actor_seal)
    rows=[]
    for case in sorted(actor_seal):
        bank=acquired/case/"robot"
        check(bank/"supervision.npz",sealed(bank/"receipt.json")["supervision"])
        label=npz(bank/"supervision.npz")
        truth,_=reference(root/"stage1-model-b-v17-20261211",case)
        path,=(v32/"inventory").glob(f"*/{case}/E0-S1.npz")
        base,_=read_map(path)
        new=npz(output/f"{case}-actor.npz")
        trace=sealed(output/f"{case}-actor.json")
        idx=fixed_index(base["xyz_mm"],truth)
        luminos=truth["part"]<3
        seen,_,_,_,_,old=compare_fixed(idx,fields(base["part"],base["levels"][0],base["side"]),truth)
        seen,_,_,_,_,current=compare_fixed(idx,fields(new["part"],new["level"],new["side"]),truth)
        shared=preservation(current,old,seen,luminos)
        good_gap = (label["event"]==GAP)&(label["ordinal"]==1)
        sampled = (label["event"]>=0)
        c1 = c1_files.get(case)
        c3 = np.asarray(trace["actor_count"]) if trace["actor_count"] is not None else None
        if c3 is not None:
            c3=(c3==1)&(np.asarray(trace["actor_events"])==GAP)
        rows.append(dict(case=case, den=int(luminos.sum()),baseline=int((old&luminos).sum()),
                         actor=int((current&luminos).sum()), gained=shared["lumbar"]["gained"],
                         damaged=shared["lumbar"]["damaged"],linked_groups=len(trace["required_levels"]),
                         chosen=trace["selected"], qualified_L5S1_frames=int(good_gap.sum()),
                         C1_true_positive=None if c1 is None else int((c1&good_gap).sum()),
                         C1_false_positive=None if c1 is None else int((c1&sampled&~good_gap).sum()),
                         C3_true_positive=None if c3 is None else int((c3&good_gap).sum()),
                         C3_false_positive=None if c3 is None else int((c3&sampled&~good_gap).sum())))
    write_csv(output/"pilot_joint.csv",rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("root","v32","campaign","protocol"):
        parser.add_argument(key,type=Path)
    p=parser.parse_args()
    cfg=json.loads(p.protocol.read_text())
    run(p.root,p.v32,p.campaign,cfg["integration"],cfg["pilot"],cfg["c3"]["event_confidence"])


if __name__=="__main__":
    main()
