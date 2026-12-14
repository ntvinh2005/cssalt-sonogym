"""Evaluate sealed V30 measurements with reference data in a separate process."""

import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v17_actor import context
from .stage1_landmark_v138_run import config
from .stage1_landmark_v17_data import measured
from .stage1_landmark_v19_evaluate import boot
from .stage1_landmark_v26 import phase_cases, same_a2, targets, upstream
from .stage1_landmark_v27 import PROTOCOL as V27
from .stage1_landmark_v29_evaluate import reference
from .stage1_landmark_v29_metrics import compare_fixed, diagnostics, fields, preservation
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v164_actor import point_labels, point_signature
from .stage1_landmark_v30 import ARMS, configuration, original
from .stage1_landmark_v30_graph import TRACK, perfect_side, qualified_nodes, score as score_graph
from .stage1_landmark_v30_oracles import diagnose


def verified(out,phase,model,fold,sid):
    p=out/"actor"/phase/model/fold/f"{sid}.npz"
    r=sealed(p.with_suffix(".json"))
    check(p,r["arrays"])
    check(out/"method_lock.json",r["method_lock"])
    return npz(p),r


def compare_graph(root,fold,card,graph,p,l,s,cfg):
    stage=fold if fold!="final" else card["cohort"]
    setup,_,gp,solver,_,_=context(root,stage)
    prior=setup["prior"]["prior"]
    owners,tracks=qualified_nodes(card,p,l,s,cfg["graph"])
    g1=perfect_side(card,tracks,prior,gp,solver)
    expected={i:TRACK[card_row["part"],tracks[i]] for card_row in card["nodes"]
              if (i:=card_row["id"]) in tracks}
    rows={k:score_graph(v,owners,card["edges"],expected) for k,v in {**graph,"G1":g1}.items()}
    return rows,owners,g1


def semantic(pred,truth, selected=None, temperature=1.):
    p = pred["probability"]
    selected=np.ones(len(p),bool) if selected is None else selected
    mask=np.isin(truth,(0,1,2,3)) & selected
    y=truth[mask].astype(int)
    p=p[mask]
    t=softmax(np.log(np.maximum(p,1e-8))/temperature,axis=1)
    top=np.argsort(-t,axis=1,kind="stable")[:,:2]
    conf=np.zeros((4,4),int)
    np.add.at(conf,(y,top[:,0]),1)
    correct_class=t[np.arange(len(y)),y]
    confidence=t.max(axis=1)
    right=top[:,0]==y
    row=[]
    for part in range(4):
        m=y==part
        miss=m & ~right
        row.append({"part":part,"count":int(m.sum()),"top1":int((m&right).sum()),
                    "top2":int((m&(top==y[:,None]).any(1)).sum()),"correct_probability_sum":float(correct_class[m].sum()),
                    "near_zero_true_probability":int((m&(correct_class<.05)).sum()),
                    "wrong":int(miss.sum()),"wrong_confidence_sum":float(confidence[miss].sum()),
                    "confident_wrong":int((miss&(confidence>=.90)).sum()),
                    "confident_lumbar_to_sacrum":int((miss&(top[:,0]==3)&(y!=3)&(confidence>=.90)).sum()),
                    "top_two_tp_sap_ambiguous":int((m&(y<2)&(top<2).all(1)&(
                        abs(t[:,0]-t[:,1])<=.15)).sum())})
    bins=[]
    for k in range(10):
        at=np.minimum(9,(confidence*10).astype(int))==k
        bins.append({"bin":k,"count":int(at.sum()),"correct":int((at&right).sum()),"confidence_sum":float(confidence[at].sum())})
    return {"confusion":conf,"parts":row,"reliability":bins,
            "nll_sum":float(-np.log(np.maximum(correct_class,1e-8)).sum()),"count":len(y)}


def fitting_gate(root,out,v17,plan,cfg):
    by_anatomy=defaultdict(list)
    rows=[]
    for f,sid in phase_cases(plan,"fitting"):
        a,r=verified(out,"fitting","Selected",f,sid)
        pred,card,_,_,_=original(root,out,v17,plan,"Selected",f,sid,"fitting")
        cloud,_,fused,_=same_a2(root,v17,plan,f,sid,"fitting")
        target,_=targets(v17,f,sid,"D1",cloud)
        np.testing.assert_array_equal(target["vertex_index"],a["vertex_index"])
        graph,_,_=compare_graph(root,f,card,r["graph"],target["part"],target["owner"],target["side"],cfg)
        by_anatomy[sid].append(graph)
        rows.append({"fold":f,"sid":sid,"actor":r["arrays"],"graph":graph,
                     "semantic":semantic(pred,target["part"])})
    gates={}
    for arm in ("G2","G3"):
        changes=defaultdict(list)
        for d in by_anatomy.values():
            relevant=[r for r in d if r["G0"]["original_pair_count"]>0]
            if not relevant:
                continue
            for label,den,n in (("matched_signed","original_pair_count","original_pair_signed_correct"),
                                ("opportunity_signed","all_qualified_pairs","signed_correct")):
                changes[label].append(np.mean([(r[arm][n]-r["G0"][n])/max(1,r["G0"][den]) for r in relevant]))
        coverage=sum(r["graph"][arm]["qualified_edges"] for r in rows)/max(
            1,sum(r["graph"]["G0"]["qualified_edges"] for r in rows))
        paired={k:boot([(v,1) for v in x],cfg) for k,x in changes.items()}
        success=(len(changes["matched_signed"])>=cfg["graph"]["minimum_fitting_anatomies"] and
                 coverage>=cfg["graph"]["minimum_coverage_ratio"] and
                 all(paired[k][0]>cfg["graph"]["minimum_paired_lower"] for k in
                     ("matched_signed","opportunity_signed")))
        gates[arm]={"anatomies":len(changes["matched_signed"]),"coverage_ratio":coverage,
                    "paired_intervals":paired,"mean_delta":{k:float(np.mean(x)) for k,x in changes.items()},
                    "passes":success}
    chosen=next((a for a in ("G3","G2") if gates[a]["passes"]),None)
    # Raw signed geometry has no calibration. A learned estimator on changed coordinates
    # is ineligible. If geometry passes, the sole transfer uses its signed spacing evidence.
    receipt(out/"fitting_gate.json",{"method_lock":file_sha256(out/"method_lock.json"),"routes":rows,
           "selected_graph":chosen,"gate":gates,"frozen_learned_eligible_for_G2_G3":False,
           "semantic_fitting_reliability":"original probabilities; no new calibration used by any actor",
           "fitting_unique_anatomies":len(by_anatomy)})
    print("Locked generation gate",chosen,gates,flush=True)


@lru_cache(maxsize=3)
def official_routes(root,cohort):
    from .stage1_landmark_v134b_data import historical
    store=root/"stage1-model-b-v13-4b-20261208"
    released=root/"stage1-model-b-v13-6b-20261208"
    if cohort=="D28":
        data={}
        for fold in range(4):
            d=released/f"fold-{fold}"
            for path in (d/"actor").glob("s*.json"):
                data[path.stem]=(path,None)
        return data
    return {item[0]:(released/"locked"/cohort/"actor"/f"{item[0]}.json",item[3]["R2"])
            for item in historical(root,store,cohort)}


def official_on_fixed(root,cohort,sid,archive):
    from .stage1_landmark_v138_run import archived_actor
    path,p=official_routes(root,cohort)[sid]
    prior=archived_actor(path.parent.parent,sid)
    if p is None:
        base=root/"stage1-model-b-v13-4b-20261208"/"input"/sid
        check(base/"R2.npz",sealed(base/"source.json")["actors"]["R2"])
        p=npz(base/"R2.npz")
    level,_,side,_=maps(p,prior["R2"]["rules"]["E0"])
    d,i=cKDTree(p["xyz_mm"]).query(archive["xyz"])
    idx=np.where(d<=2.,i,-1)
    z=fields(p["semantic"],level,side)
    return compare_fixed(idx,z,archive)[-1],idx>=0,file_sha256(path)


def candidate_rows(pred,card,pool,r,side,index,archive,owner,qualified):
    uid={}
    mode=r["model"]
    if mode=="E0":
        eligible={int(k) for k,v in card["p2"].items()
                  if v["reason"] in ("exact A1","fill-only support","absolute anchor and cross-source support")}
        top=next(c["identity"] for c in pool if c.get("rank")==1)
        emitted=card["selected_id"]
    else:
        trace=sealed(Path(r["upstream"]["trace"]))
        eligible=set(trace["original_P2_eligible"])
        top,emitted=trace["S2"],trace["D0"]
    for c in pool:
        i=c["identity"]
        l=point_labels(pred["membership"],{int(j):v for j,v in c["completed"].items()})
        if c.get("point_sha256") and c["point_sha256"]!=point_signature(pred["vertex_index"],l):
            raise ValueError("Sealed candidate membership or numbering differs")
        jt=compare_fixed(index,fields(pred["semantic"],l,side),archive)[-1]
        uid[i]={"id":i,"joint":int((jt&(archive["part"]<3)).sum()),
                "native":int((qualified&(l==owner)).sum()),"P2_eligible":i in eligible,"is_S2":i==top,"emitted":i==emitted}
    best=lambda choices:max((uid[i] for i in choices),key=lambda x:(x["joint"],-x["id"]))
    return {"emitted":uid[emitted],"S2":uid[top],"P2_eligible":best(eligible),
            "unrestricted":best(uid),"candidate_count":len(uid),"maps":list(uid.values())}


def fixed_cluster_level(pred,side,archive,index):
    _,_,_,q,lumbar,_=compare_fixed(index,fields(pred["semantic"],pred["level"],side),archive)
    at=lumbar&q[:,0]&q[:,2]
    member=pred["membership"][np.maximum(index,0)]
    return sum(int(np.bincount(archive["owner"][at & (member==i)],minlength=6).max())
               for i in np.unique(member[at&(member>=0)]))


@lru_cache(maxsize=1)
def v24_config():
    from .stage1_landmark_v24 import PROTOCOL as V24
    from .stage1_landmark_v8_audit import PROTOCOL as V8
    return read_json(V24),read_json(V8)


def embed_diagnostic(pred,raw,ref):
    from .stage1_landmark_v24_metrics import embedding_quality,instance_reference,pairs_for
    v24,v8=v24_config()
    native={**ref,"qualified":(ref["owner"]>0)&(ref["part"]<3)}
    truth,refs=instance_reference(pred,native,raw,v8)
    pairs=pairs_for(pred["xyz_mm"],native,refs,v24)
    result=embedding_quality(pred,refs,truth,pairs,v24)
    return result


def scene_score(root,out,v17,plan,model,fold,sid,cfg):
    x,r=verified(out,"held",model,fold,sid)
    pred,card,pool,arm,line=original(root,out,v17,plan,model,fold,sid,"held")
    archive,pin=reference(v17,sid)
    raw,fused,_=measured(Path(card["reconstruction_dir"]))
    measured_xyz=fused["xyz_mm"]
    near,ix=cKDTree(measured_xyz).query(archive["xyz"])
    idx=np.where(near<=cfg["fixed_tolerance_mm"],ix,-1)
    np.testing.assert_array_equal(idx,archive[f"{arm}_fixed_index"])
    np.testing.assert_array_equal(archive[f"{arm}_vertex_index"],x["vertex_index"])
    np.testing.assert_array_equal(x["original"][:,0],pred["semantic"])
    np.testing.assert_array_equal(x["original"][:,1],pred["level"])
    np.testing.assert_array_equal(x["member"],pred["membership"])
    native={k:archive[f"{arm}_reference_{n}"] for k,n in (("part","part"),("side","side"),("owner","level"))}
    nq=(native["owner"]>0)&np.isin(native["part"],(0,1,2))
    q=archive["part"]<3
    basepath=out.parent/"sonogym-v29"/"baseline"/f"{sid}.npz"
    old=sealed(basepath.with_suffix(".json"))
    check(basepath,old["arrays_sha256"])
    baseline=npz(basepath)
    official,official_seen,of_hash=official_on_fixed(root,card["cohort"],sid,archive)
    views, masks = {}, {}
    native_count=int((nq&(pred["level"]==native["owner"])).sum())
    for name in ARMS:
        side=x["original"][:,2] if name=="original" else x[name]
        z=fields(pred["semantic"],pred["level"],side)
        diag,correct,seen=diagnostics(idx,z,x["member"],archive)
        masks[name]=correct
        if name=="S0" and model!="E0":
            v29_path=out.parent/"sonogym-v29"/"evaluator"/model/fold/f"{sid}.npz"
            stamp=sealed(v29_path.with_suffix(".json"))
            check(v29_path,stamp["arrays_sha256"])
            np.testing.assert_array_equal(correct,npz(v29_path)["A1_correct"])
            for k in ("matched","part","level","side","lumbar","full","perfect_part","perfect_side","perfect_level"):
                assert diag[k]==stamp["scores"]["A1"][k],(model,sid,k)
        comparisons={"arm_local":(masks["original"],seen),"E0":(baseline["E0_correct"],baseline["E0_seen"]),
                     "official":(official,official_seen),"S0":(masks.get("S0",correct),seen)}
        for key,(mask,support) in comparisons.items():
            diag[f"vs_{key}"]=preservation(correct,mask,support&seen,q)
        at=np.maximum(idx,0)
        after=side[at]
        routed=(after!=x["S0"][at]) & seen & q
        wrong=(after!=archive["side"])&routed
        reverse=wrong&np.isin(after,(0,1))&np.isin(archive["side"],(0,1))
        diag.update(native=native_count,native_den=int(nq.sum()),restored=int(routed.sum()),
                    restored_wrong=int(wrong.sum()),restored_reversed=int(reverse.sum()),
                    unchanged_level=True,unchanged_part=True,unchanged_anchor=True,
                    E0_all_lumbar=int((q&baseline["E0_correct"]).sum()),official_all_lumbar=int((q&official).sum()),
                    E0_all_full=int(baseline["E0_correct"].sum()),official_all_full=int(official.sum()))
        views[name]=diag
    if model=="E0":
        np.testing.assert_array_equal(masks["original"],baseline["E0_correct"])
    replay="E0" if model=="E0" else "V27" if model=="Selected" else "JLong-V28"
    np.testing.assert_array_equal(masks["original"],baseline[f"{replay}_correct"])
    damaged=q&masks["original"]&~masks["S0"]
    damage=[]
    for i in np.flatnonzero(damaged):
        k=idx[i]
        prior_side=x["original"][k,2]
        output=x["S0"][k]
        member=x["member"][k]
        peers=np.flatnonzero((x["member"]==member)&(member>=0)&(x["S0"]>=0))
        nn=peers[np.linalg.norm(x["local"][peers]-x["local"][k],axis=1)<=cfg["fallback"]["neighbor_mm"]]
        d={"bin":int(i),"vertex":int(k),"legacy":int(prior_side),"geometric":int(output),
           "reason":"abstention" if output<0 else "opposite side" if output in (0,1) and prior_side in (0,1) else "midline",
           "cluster":int(member),"signed_distance_mm":float(x["local"][k,1]),
           "uncertainty_mm":float(x["uncertainty"][k]),"nearest_centerline_observation_mm":float(x["nearest_frame_support"][k]),
           "resolved_neighbors_left":int((x["S0"][nn]==0).sum()),"resolved_neighbors_right":int((x["S0"][nn]==1).sum()),
           "lanes":np.unique(raw["lane"][pred["raw_to_fused"]==k]),"S1_recovered":bool(masks["S1"][i]),
           "S2_recovered":bool(masks["S2"][i])}
        damage.append(d)
    side=x[cfg["primary_recovery"]]
    candidate=candidate_rows(pred,card,pool,r,side,idx,archive,native["owner"],nq)
    assert candidate["emitted"]["joint"]==views[cfg["primary_recovery"]]["lumbar"]
    candidate.update(fixed_cluster_id=fixed_cluster_level(pred,side,archive,idx),
                     perfect_level=views[cfg["primary_recovery"]]["perfect_level"])
    assert candidate["unrestricted"]["joint"]<=candidate["fixed_cluster_id"]<=candidate["perfect_level"]
    g1={}
    oracle={}
    if model=="Selected":
        setup,*_=context(root,fold if fold!="final" else card["cohort"])
        stage_graph,owners,g1=compare_graph(root,fold,card,r["graph"],native["part"],native["owner"],native["side"],cfg)
        def compare(l):
            levels=point_labels(x["member"],l)
            z=fields(pred["semantic"],levels,side)
            _,_,_,_,q,joint=compare_fixed(idx,z,archive)
            return {"native":int((nq&(levels==native["owner"])).sum()),"joint":int((q&joint).sum()),
                    "assigned":int((nq&(levels>0)).sum()),"nodes":len(l)}
        result=diagnose(pred,card,native,owners,setup["prior"],cfg["anchor"],read_json(V27),
                        lambda y:compare(y)["joint"],config()[2]["absolute_anchor_limit"])
        for name in ("observed","relative_only","anchor_only","both"):
            data=result.pop(name)
            oracle[name]=compare(data) if data is not None else None
        oracle.update({**result,"qualified_nodes":len(owners),"qualified_native":int((np.isin(x["member"],list(owners))&nq).sum())})
    else:
        stage_graph={}
    shape=embed_diagnostic(pred,raw,native) if model!="E0" else {}
    stats=semantic(pred,native["part"])
    fixed_truth=np.full(len(q),-1,int)
    fixed_truth[idx>=0]=archive["part"][idx>=0]
    fixed_prob=np.zeros((len(q),4))
    fixed_prob[idx>=0]=pred["probability"][idx[idx>=0]]
    fixed_semantics=semantic({"probability":fixed_prob},fixed_truth,temperature=1)
    dest=out/"evaluator"/model/fold/f"{sid}.npz"
    sha=emit(dest,vertex_index=x["vertex_index"],fixed_index=idx,fixed_part=archive["part"],fixed_side=archive["side"],
             fixed_level=archive["owner"],native_owner=native["owner"],native_part=native["part"],
             official=official,**masks)
    receipt(dest.with_suffix(".json"),{"sid":sid,"fold":fold,"model":model,"cohort":card["cohort"],"arrays":sha,
         "actor":r["arrays"],"reference":pin,"official_R2_G0":of_hash,"views":views,"damage":damage,"candidate":candidate,
         "graph":stage_graph,"oracle_G1":g1,"oracle":oracle,"semantic":stats,"fixed_semantic":fixed_semantics,
         "embedding":shape,"seconds":r["seconds"]})
    print(model,sid,[views[k]["lumbar"] for k in ARMS],flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("action",choices=("fit-gate","score","summary","graph-score"))
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    cfg=configuration(a.out)
    v17,plan=upstream(a.root)
    if a.action=="fit-gate":
        fitting_gate(a.root,a.out,v17,plan,cfg)
    elif a.action=="score":
        for model,(fold,sid) in [(m,f) for m in cfg["models"] for f in phase_cases(plan,"held")][a.shard::a.workers]:
            scene_score(a.root,a.out,v17,plan,model,fold,sid,cfg)
    elif a.action=="graph-score":
        from .stage1_landmark_v30_generate import evaluate
        evaluate(a.root,a.out,v17,plan,cfg,a.shard,a.workers)
    else:
        from .stage1_landmark_v30_summary import summarize
        summarize(a.out,plan,cfg)


if __name__=="__main__":
    main()
