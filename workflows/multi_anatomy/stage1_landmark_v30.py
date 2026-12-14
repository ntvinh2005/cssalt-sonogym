"""Replay frozen measurements and seal actor-only side and track comparisons."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v17_actor import context
from .stage1_landmark_v17_data import FOLDS, measured
from .stage1_landmark_v26 import phase_cases, upstream
from .stage1_landmark_v29 import frames, labels, source
from .stage1_landmark_v29_data import PROTOCOL as V29, legacy, verify_geometry
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v30/protocol.json")
ARMS = ("original", "S0", "S1", "S2")


def configuration(out, *, create=False):
    lock = out/"method_lock.json"
    if create and not lock.exists():
        previous = out.parent/"sonogym-v29"
        files = [PROTOCOL, V29, *Path(__file__).parent.glob("stage1_landmark_v30*.py")]
        files = [p for p in files if not p.stem.endswith(("_review","_summary"))]
        receipt(lock, {"sources":{str(p):file_sha256(p) for p in files},
                       "v29_lock":file_sha256(previous/"method_lock.json"),
                       "v29_selection":file_sha256(previous/"frame_selection.json"),
                       "protocol":read_json(PROTOCOL)})
    frozen = sealed(lock)
    for p,h in frozen["sources"].items():
        check(Path(p),h)
    return frozen["protocol"]


def fill_only(part, geo, old):
    """Fill only unresolved lateral parts, preserving every resolved geometry label."""
    eligible = np.isin(part,(0,1)) & (geo<0) & np.isin(old,(0,1))
    return np.where(eligible,old,geo)


def supported_fallback(part, geo, old, local, distance, member, cfg):
    result = geo.copy()
    lateral = local[:,1]
    opposite = (lateral>0).astype(int)
    eligible = np.isin(part,(0,1))&(geo<0)&(member>=0)&(np.abs(lateral)>=cfg["minimum_signed_mm"])&(
        distance<=cfg["nearest_support_limit_mm"])
    for cid in np.unique(member[eligible]):
        known = np.flatnonzero((member==cid)&np.isin(geo,(0,1)))
        uncertain = np.flatnonzero(eligible&(member==cid))
        if len(known)<cfg["minimum_neighbors"]:
            continue
        neighbors = cKDTree(local[known]).query_ball_point(local[uncertain],cfg["neighbor_mm"])
        for i,near in zip(uncertain,neighbors,strict=True):
            signs = geo[known[near]]
            direction = opposite[i]
            if len(near)>=cfg["minimum_neighbors"] and np.all(signs==direction) and (
                    old[i] not in (0,1) or old[i]==direction):
                result[i] = direction
    return result


def original(root,out,v17,plan,model,fold,sid,phase):
    if model=="E0":
        pred,card,pool,ref,info = legacy(root,out,v17,plan,fold,sid,"E0")
        return pred,card,pool,ref,info
    pred,card,info = source(root,out.parent/"sonogym-v29",v17,plan,phase,model,fold,sid)
    pool = card["inventory"]
    ref = sealed(v17/"fitting"/f"{fold}.json")["selected"]
    if phase=="held":
        trace = sealed(Path(info["trace"]))
        pool = trace["inventory"]
    return pred,card,pool,ref,info


def case(root,out,v17,plan,model,fold,sid,phase,cfg):
    from .stage1_landmark_v30_graph import build
    start = perf_counter()
    previous = out.parent/"sonogym-v29"
    pred,card,_,_,info = original(root,out,v17,plan,model,fold,sid,phase)
    raw,fused,mapping = measured(Path(card["reconstruction_dir"]))
    verify_geometry(pred,fused,mapping)
    choices = sealed(previous/"frame_selection.json")
    prior_path = previous/"priors"/f"{fold}.json"
    prior = sealed(prior_path)
    if model=="E0":
        prior_path = out/"e0_offsets"/f"{fold}.json"
        prior = sealed(prior_path)
    # V29 selected B2 in all five routes. E0 transfers the same recipe with D0 offsets.
    selection = "B2" if model=="E0" else choices["frames"][fold]
    f,local,unc,new = frames(pred,card,prior,read_json(V29))[selection]
    old = labels(pred)
    if model!="E0":
        parent = previous/("actor" if phase=="held" else "fitting_actor")/model/fold/f"{sid}.npz"
        card29 = sealed(parent.with_suffix(".json"))
        check(parent,card29["arrays_sha256"])
        old29 = npz(parent)
        np.testing.assert_array_equal(old29["vertex_index"],pred["vertex_index"])
        np.testing.assert_array_equal(old29["member_A0"],pred["membership"])
        np.testing.assert_array_equal(old29["A0"],old)
        np.testing.assert_array_equal(old29[selection][:,2],new)
        if phase=="held":
            np.testing.assert_array_equal(old29["A1"][:,2],new)
        if phase=="held" or selection=="B2":
            np.testing.assert_array_equal(old29["local"],local)
    distance = np.min(abs(local[:,0,None]-f.support[None,:]),axis=1) if len(f.support) else np.full(len(old),np.inf)
    s1 = fill_only(old[:,0],new,old[:,2])
    s2 = supported_fallback(old[:,0],new,old[:,2],local,distance,pred["membership"],cfg["fallback"])
    assert np.array_equal(s1[new>=0],new[new>=0])
    assert np.array_equal(s2[new>=0],new[new>=0])
    graph = {}
    if model=="Selected":
        route = fold if fold!="final" else card["cohort"]
        setup,_,graph_plan,solver,_,_ = context(root,route)
        graph = build(card,local,new,setup["prior"]["prior"],graph_plan,solver,cfg)
    shape = f.describe([float(local[:,0].min()),float(local[:,0].max())])
    location = out/"actor"/phase/model/fold/f"{sid}.npz"
    receipt_data = {"vertex_index":pred["vertex_index"],"member":pred["membership"],"original":old,
                    "local":local,"uncertainty":unc,"nearest_frame_support":distance,
                    "S0":new,"S1":s1,"S2":s2}
    digest = emit(location,**receipt_data)
    receipt(location.with_suffix(".json"),{"sid":sid,"model":model,"fold":fold,"cohort":card["cohort"],
          "arrays":digest,"upstream":info,"absolute_anchor":card["numbering"]["anchor"],
          "method_lock":file_sha256(out/"method_lock.json"),"prior":file_sha256(prior_path),
          "frame":shape,"graph":graph,"seconds":perf_counter()-start})
    print(phase,model,sid,"restored",int((s1!=new).sum()),int((s2!=new).sum()),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("action",choices=("lock","fit-e0","fit-actor","held-actor","graph-actor"))
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--shard",type=int,default=0)
    args=parser.parse_args()
    root,out=args.root,args.out
    cfg=configuration(out,create=args.action=="lock")
    if args.action=="lock":
        return
    v17,plan=upstream(root)
    if args.action=="fit-e0":
        from .stage1_landmark_v30_fit import fit_legacy_offsets
        for fold in (*FOLDS,"final")[args.shard::args.workers]:
            fit_legacy_offsets(root,out,v17,plan,fold)
        return
    if args.action=="graph-actor":
        from .stage1_landmark_v30_generate import run
        run(root,out,v17,plan,cfg,args.shard,args.workers)
        return
    phase = "fitting" if args.action=="fit-actor" else "held"
    models = ("Selected",) if phase=="fitting" else cfg["models"]
    if phase=="held":
        check(out/"method_lock.json",sealed(out/"fitting_gate.json")["method_lock"])
    for model,(fold,sid) in [(m,f) for m in models for f in phase_cases(plan,phase)][args.shard::args.workers]:
        case(root,out,v17,plan,model,fold,sid,phase,cfg)


if __name__=="__main__":
    main()
