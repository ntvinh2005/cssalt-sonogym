"""Seal V22 graph reasoning and score every archived candidate before evaluation."""

import argparse
from collections import Counter
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v17_data import V3
from .stage1_landmark_v18 import PROTOCOL as V18, inputs, parameter_source
from .stage1_landmark_v21 import PROTOCOL as V21, card_edges, detector_observation, scene, spatial_modes
from .stage1_landmark_v21_factors import shifted, structured, supported_paths
from .stage1_landmark_v22_detector import PROTOCOL
from .stage1_landmark_v22_graph import conditional, contrasts, propagate, strength
from .stage1_landmark_v81_data import receipt
from .stage1_transition_v152_data import SPEC
from .stage1_transition_v152_evaluate import AXIS, held_prediction
from .stage1_transition_v152_model import aggregate_landmark, projected


ARMS = ("P0","P1","P2","P3","P4","P5","P6")
LOCK_FILES = (PROTOCOL, Path("workflows/multi_anatomy/stage1_landmark_v22.py"),
              Path("workflows/multi_anatomy/stage1_landmark_v22_graph.py"))


def lock(out):
    path=out/"reasoning_lock.json"
    if path.exists():
        verify_lock(out)
        return
    receipt(path,{"files":{str(p):file_sha256(p) for p in LOCK_FILES},"job":os.getenv("SLURM_JOB_ID"),
                  "policy":"P5 marginal contrast with P6 fixed guard. Gate uses additional 21 and preservation."})


def verify_lock(out):
    for p,h in sealed(out/"reasoning_lock.json")["files"].items():
        check(Path(p),h)


def expanded_observation(root,out,sid,stage,fit,case,cfg):
    folder=out/"detector_replicas"/stage
    split=sealed(folder/"split.json")
    if sid not in split["held"] or sid in set(split["train"]+split["calibration"]):
        raise ValueError("Model C replica is not held on this case")
    frozen=sealed(folder/"inference_freeze.json")
    check(folder/"policy.json",frozen["policy_sha256"])
    threshold=sealed(folder/"policy.json")["arms"]["C1"]["threshold"]
    pub=folder/"public"/f"{sid}.npz"
    check(pub,sealed(pub.with_suffix(".json"))["sha256"])
    with np.load(pub,allow_pickle=False) as f:
        public={k:f[k] for k in ("frame","lane","origin","basis")}
    rays=root/V3/"supervision"/sid/"rays.npz"
    check(rays,case["files"]["rays.npz"])
    with np.load(rays,allow_pickle=False) as f:
        ix=np.searchsorted(f["frame"],public["frame"])
        for k in ("frame","lane"):
            np.testing.assert_array_equal(f[k][ix],public[k])
        for k in ("origin","basis"):
            np.testing.assert_allclose(f[k][ix],public[k],atol=1e-6,rtol=0)
    pred=held_prediction(folder,frozen,"C1",sid)
    np.testing.assert_array_equal(pred["frame"],public["frame"])
    spec=read_json(SPEC)
    landmark=aggregate_landmark(public,pred,threshold,spec)
    ids=np.asarray(landmark["accepted"],dtype=int)
    pairs=projected({k:v[ids] for k,v in public.items()},pred["uv"][ids])*AXIS if len(ids) else np.empty((0,2,3))
    modes=spatial_modes(pairs,public["lane"][ids],spec) if len(ids) else []
    observations=[]
    if "center_mm" in landmark:
        used=np.isin(ids,landmark["cluster_frames"])
        observations.append(structured(pairs[used],fit["fitting_extent"],fit["fit_endpoint_offset"],
                         lanes=public["lane"][ids][used],minimum_lanes=2,center=landmark["center_mm"]*AXIS))
    elif landmark["reason"]=="competing separated modes":
        for m in modes:
            at=m["indexes"]
            observations.append(structured(pairs[at],fit["fitting_extent"],fit["fit_endpoint_offset"],
                                lanes=public["lane"][ids][at],minimum_lanes=2))
    return observations,{"scope":"held","availability":landmark["reason"],"threshold":threshold,
              "prediction_sha256":frozen["cases"]["C1"][sid],"dispersion":landmark.get("dispersion_mm"),
              "frame_count":len(public["frame"]),"modes":modes,"center":landmark.get("center_mm"),
              "accepted":[{"frame":public["frame"][i],"lane":public["lane"][i],"world":q,
                          "uv":pred["uv"][i],"score":pred["score"][i],"peak":pred["concentration"][i]}
                         for i,q in zip(ids,pairs,strict=True)]}


def legacy_observation(root,sid,stage,fit,case,v21,card,pool,previous):
    obs,d=detector_observation(root,v21,sid,stage,fit,case)
    if d["availability"]!=previous["detector"]["availability"]:
        raise ValueError("Original C1 mode did not reproduce")
    if obs is not None:
        np.testing.assert_allclose(obs["center"],previous["structured"]["center"],atol=1e-8)
    # Reproduce the original hard path on each actual V21 trial, including removals.
    base=previous["choices"]["O0"]
    edges=card_edges(card)
    for k,row in previous["landmark_scores"]["local"].items():
        witness=supported_paths(pool[base],pool[int(k)],edges,row["supported_l5"],.65)
        if {str(i):p for i,p in witness.items()}!=row["paths"]:
            raise ValueError("V21 original 0.65 path did not reproduce")
    if obs is not None:
        return [obs],d
    if d["availability"]=="competing separated modes":
        rows=d["accepted"]
        modes=[]
        for m in d["modes"]:
            used=[rows[i] for i in m["indexes"]]
            modes.append(structured([r["world"] for r in used],fit["fitting_extent"],fit["fit_endpoint_offset"],
                                    lanes=np.asarray([r["lane"] for r in used]),minimum_lanes=2))
        return modes,d
    return [],d


def score_candidates(pool,base,nodes,state,arm):
    effect,info=contrasts(state,arm)
    key={i:k for k,i in enumerate(state["nodes"])}
    measure={i:n["point_count"] for i,n in nodes.items()}
    before=pool[base]
    total=sum(measure.values())
    score={}
    for k,z in pool.items():
        union=z.keys()|before.keys()
        common=z.keys()&before.keys()
        changed={i for i in union if z.get(i)!=before.get(i)}
        benefit=lambda mapping,i: effect[key[i],mapping[i]-1] if i in mapping else 0.
        margin={i:float(benefit(z,i)-benefit(before,i)) for i in sorted(changed)}
        changed_mass=sum(measure[i] for i in changed)
        def mean(ids,mass):
            return sum(margin[i]*measure[i] for i in ids)/max(1,mass)
        category={"added":sorted(z.keys()-before.keys()),"removed":sorted(before.keys()-z.keys()),
                  "reassigned":sorted(changed&common)}
        score[k]={"score":mean(changed,total),"changed_mean":mean(changed,changed_mass),"changed":margin,
                  "common_fraction":sum(measure[i] for i in common)/max(1,sum(measure[i] for i in union)),
                  "changed_mass":changed_mass,"support":category,
                  "by_support":{g:{"measured_mass":sum(measure[i] for i in members),
                                    "delta_full_scene":mean(members,total)} for g,members in category.items()},
                  "information":{i:float(info[key[i]]) for i in changed}}
    return score


def pick(scores,base):
    return max(scores,key=lambda i:(scores[i]["score"],i==base,-i))


def fault_edges(edges,nodes,mode):
    if not edges:
        return list(edges)
    if mode=="strongest_edge":
        removed={max(range(len(edges)),key=lambda k:strength(edges[k]))}
    else:
        if mode=="dominant_track":
            tracks=Counter()
            for e in edges:
                for i in e["nodes"]:
                    if (t:=nodes[i]["track"]):
                        tracks[t]+=strength(e)
            chosen=tracks.most_common(1)[0][0] if tracks else None
            removed={k for k,e in enumerate(edges) if chosen and any(nodes[i]["track"]==chosen for i in e["nodes"])}
        elif mode=="fragment_edges":
            removed={k for k,e in enumerate(edges) if
                     nodes[e["nodes"][0]]["track"] and nodes[e["nodes"][0]]["track"]==nodes[e["nodes"][1]]["track"]
                     and abs(nodes[e["nodes"][0]]["s_common"]-nodes[e["nodes"][1]]["s_common"])<5}
        else:
            hub=Counter(i for e in edges for i in e["nodes"]).most_common(1)[0][0]
            removed={k for k,e in enumerate(edges) if hub in e["nodes"]}
    return [e for k,e in enumerate(edges) if k not in removed]


def infer_case(pool,base,nodes,edges,card,prior,obs,fit,cfg,stress=True):
    def solve(views,links):
        return propagate(nodes,links,card["anchors"],prior,views,fit["offsets"],cfg)
    state=solve(obs,edges)
    scores={a:score_candidates(pool,base,nodes,state,a) for a in ("P3","P4","P5")}
    picks={a:pick(r,base) for a,r in scores.items()}
    reference=scores["P5"]
    # Alternate modes remain visible in the diagnostic mixture. Emission requires a single consensus.
    qualified=[i for i,s in reference.items() if i!=base and s["score"]>0 and
               s["changed_mean"]>=cfg["accepted_pair_margin"] and
               s["common_fraction"]>=cfg["min_common_measured_fraction"] and not s["support"]["removed"] and
               all(s["information"][j]>=cfg["margin_null_kl_min_nats"] and
                   delta>=-cfg["node_regret_limit"] for j,delta in s["changed"].items())]
    faults={}
    if state["hypotheses"] and stress:
        d=cfg["absolute_uncertainty_mm"]
        variations={f"axial/{d:+}":[shifted(x,[d,0,0]) for x in obs],
                    f"axial/{-d:+}":[shifted(x,[-d,0,0]) for x in obs]}
        scenarios={k:solve(o,edges) for k,o in variations.items()}
        for key in ("strongest_edge","dominant_track","fragment_edges","missing_intermediate"):
            scenarios[key]=solve(obs,fault_edges(edges,nodes,key))
        if len(obs)>1:
            scenarios.update({f"association_mode/{m}":solve([o],edges) for m,o in enumerate(obs)})
        else:
            # A strong association must survive its best candidate-independent competitor.
            ordered=sorted(state["hypotheses"],key=lambda x:(x["cost"],x["node"]))
            if len(ordered)>1:
                # Remove the strongest C link only. Its measurement remains in the graph.
                perturbed={**cfg,"excluded_association_node":ordered[0]["node"]}
                scenarios["alternate_association"]=propagate(nodes,edges,card["anchors"],prior,obs,fit["offsets"],perturbed)
        faults={k:score_candidates(pool,base,nodes,s,"P5") for k,s in scenarios.items()}
    chosen=base
    reason=("no compatible landmark association" if not state["hypotheses"] else
            "competing observations" if len(obs)>1 else "insufficient independent change evidence")
    ordered=sorted(qualified,key=lambda i:(-reference[i]["score"],i))
    if len(obs)==1:
        for k in ordered:
            if all(v[k]["changed_mean"]>=cfg["accepted_pair_margin"] and
                   min(v[k]["changed"].values(),default=0)>=-cfg["node_regret_limit"] for v in faults.values()):
                chosen=k
                reason="robust marginal advantage"
                break
        if ordered and chosen==base:
            reason="uncertainty or graph stress veto"
    picks["P6"]=chosen
    return {"state":state,"scores":scores,"choices":picks,"reason":reason,"nominal_admissible":ordered,
            "stress":{k:{"choice":pick(v,base),"selected_margin":v[chosen]["changed_mean"],
                         "proposed_margin":v[picks["P5"]]["changed_mean"]} for k,v in faults.items()}}


def measured_edges(root,sid,actor,card,v21):
    source=root/v21["v19"]/"actor"/f"{sid}.json"
    check(source,actor["input"]["v19_actor"])
    edges=sealed(source)["edges"]
    if [(r["nodes"],r["probabilities"]) for r in edges]!=[(r["nodes"],r["probabilities"]) for r in card_edges(card)]:
        raise ValueError("Frozen signed graph differs from its V19 evidence weights")
    return edges


def run(root,out,sid,v17,manifest,cfg):
    started=perf_counter()
    v21=read_json(V21)
    old_root=root/cfg["v21"]
    path=old_root/"actor"/f"{sid}.json"
    previous=sealed(path)
    actor,pred,card,stage,pool,nodes,_,_,digest=scene(root,v21,sid)
    if previous["v20_actor"]!=digest:
        raise ValueError("V21 and V20 candidate inventories disagree")
    fit=sealed(old_root/"bridge"/f"{stage}.json")
    if stage==cfg["original_fold"]:
        obs,detection=legacy_observation(root,sid,stage,fit,manifest["cases"][sid],v21,card,pool,previous)
    elif stage in cfg["replicated_folds"]:
        obs,detection=expanded_observation(root,out,sid,stage,fit,manifest["cases"][sid],cfg)
    else:
        obs,detection=[],{"scope":"unavailable","availability":"outside the held D28 C1 routes"}
    for observation in obs:
        lane_pair=np.asarray(observation["local"])
        spread=np.median(abs(lane_pair-np.median(lane_pair,axis=0)),axis=(0,1))
        observation["local_uncertainty_mm"]=spread
        observation["extent"]=np.hypot(observation["extent"],spread)
        observation["confidence"]=float(np.median([q["score"] for q in detection["accepted"]]))
    prior=parameter_source(root,v17,stage,"R2")[0]["prior"]
    base=previous["choices"]["O0"]
    result=infer_case(pool,base,nodes,measured_edges(root,sid,actor,card,v21),card,prior,obs,fit,cfg)
    picks={"P0":base,"P1":previous["choices"]["joint"],"P2":previous["choices"]["E5"],**result["choices"]}
    source=previous["landmark_scores"]["local"][str(picks["P1"])]
    unsupported={int(i) for i,p in source["paths"].items() if p is None}
    result["choices"]=picks
    receipt(out/"actor"/f"{sid}.json",{"sid":sid,"stage":stage,"cohort":actor["cohort"],**result,
            "detector":detection,"observations":obs,"v21_actor":file_sha256(path),"v20_actor":digest,
            "vertex_count":len(pred["vertex_index"]),"counts":{"maps":len(pool),"nodes":len(nodes),"edges":len(card["edges"])},
            "hard_path":{"witnesses":source["paths"],"unreachable":sorted(unsupported),
                         "unsupported_measured_mass":sum(nodes[i]["point_count"] for i in unsupported)},
            "lock":file_sha256(out/"reasoning_lock.json"),"job":os.getenv("SLURM_JOB_ID"),"seconds":perf_counter()-started})
    print(sid,detection["availability"],len(result["state"]["hypotheses"]),picks,result["reason"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("action",choices=("lock","actor"))
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    if a.action=="lock":
        lock(a.out)
    else:
        verify_lock(a.out)
        cfg=read_json(PROTOCOL)
        _,v17,manifest=inputs(a.root,V18)
        for sid in sorted(manifest["cases"])[a.shard::a.workers]:
            run(a.root,a.out,sid,v17,manifest,cfg)
