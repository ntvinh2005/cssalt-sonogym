"""Assemble and rank fixed measured candidates without evaluator inputs."""

from hashlib import sha256

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v134a_rules import anchor_error, key_of, label_groups, level_centers
from .stage1_landmark_v134b_rules import pool_features
from .stage1_landmark_v135a_rank import raw_order
from .stage1_landmark_v142 import labels_of, replace_map
from .stage1_landmark_v151 import load_stage
from .stage1_landmark_v153 import inputs
from .stage1_landmark_v161 import V160
from .stage1_landmark_v162_decode import ARMS, integrate
from .stage1_landmark_v163_reproduce import FIT_STAGES, V162, archived
from .stage1_landmark_v163_study import H0,H1R4,H2,H3,H4
from .stage1_transition_v155 import hypotheses, source_case

V163 = "stage1-model-b-v16-3-20261211"
SOURCES = {"A1":H0,"H2":H2,"H3":H3}
P0,P1A,P1B,P2 = (f"V164-{s}" for s in ("P0","P1a","P1b","P2"))


def point_labels(membership, labels):
    level = np.zeros(len(membership),np.int8)
    for i,l in labels.items():
        if not 1<=int(l)<=5 or not np.any(membership==int(i)) or int(i)<0:
            raise ValueError(f"Invalid measured cluster label {(i,l)}")
        level[membership==int(i)] = l
    return level


def point_signature(vertex, levels):
    return sha256(np.asarray(vertex,dtype="<i8").tobytes()+np.asarray(levels,dtype="i1").tobytes()).hexdigest()


def start_supported(item, partitions):
    """Test the sealed whole-candidate admission, including the shared anchor."""
    for partition in partitions:
        seen = set()
        for component in partition:
            allowed = [q for q in component["translations"] if item["anchor_index"] in q["passed"]]
            if not allowed:
                continue
            compat = next((q for q in allowed if all(item["labels"].get(int(i))==v
                                                   for i,v in q["labels"].items())),None)
            if compat is None:
                break
            seen.update(int(i) for i in compat["labels"])
        else:
            if seen==item["labels"].keys():
                return True
    return False


def graph_admission_failure(item, source, solver):
    if item["source"]!="signed graph":
        return "unexpected graph origin"
    if not start_supported(item,source["absolute_candidates"]):
        return "no common archived anchor across assigned components"
    if solver["incumbent"] and not solver["incumbent_admissible"]:
        return "solver principal incumbent is not anatomically admissible"
    if not solver["incumbent"] and solver["decoder"]!="confidence forest":
        return "no admissible solver incumbent or confidence forest"
    return None


def assembly(card, baseline, membership, vertex):
    completed_ids = {}
    candidates = []
    ranked_inputs = []
    no_change = labels_of(baseline)
    base_map = point_labels(membership,no_change)

    def add(labels, provenance):
        key = key_of({"labels":labels})
        if key not in completed_ids:
            completed_ids[key] = len(candidates)
            values = point_labels(membership,labels)
            changed = base_map!=values
            candidates.append({"identity":len(candidates),"completed":labels,
                "point_sha256":point_signature(vertex,values),"provenance":[],
                "changed":int(changed.sum()),"reassigned":int((changed&(base_map>0)).sum()),
                "removed":int(((base_map>0)&(values==0)).sum()), "filled":int(((base_map==0)&(values>0)).sum()),
                "relabeled":int((changed&(base_map>0)&(values>0)).sum()),
                "affected_clusters":sum(no_change.get(i)!=labels.get(i) for i in no_change.keys()|labels.keys())})
        i = completed_ids[key]
        candidates[i]["provenance"].append(provenance)
        return i

    add(no_change,{"family":"A1","kind":"exact no-change"})
    for family,arm in SOURCES.items():
        if arm not in card["arms"]:
            continue
        source = card["arms"][arm]
        solver = card["constrained"][arm]["solver"] if family!="A1" else None
        for position,item in enumerate(hypotheses(source["pool"])):
            if item["source"]=="signed graph" and family=="A1" or not (0<=item["anchor_index"]<len(card["anchors"])):
                raise ValueError("Unexpected candidate origin or anchor")
            if family!="A1" and graph_admission_failure(item,source,solver):
                raise ValueError("Graph candidate lacks archived anatomical admission")
            identity = add(item["completed"],{"family":family,"source":item["source"],"source_id":item["id"],
                "position":position,"raw":item["labels"],"completed":item["completed"],"anchor":item["anchor_index"],
                "solver":None if solver is None else {k:solver[k] for k in
                    ("decoder","certified","incumbent_admissible","status","gap")}})
            ranked_inputs.append({**item,"id":len(ranked_inputs),"identity":identity,"family":family})
    return candidates,ranked_inputs


def ranks(candidates, inputs, setup):
    ranked = raw_order(pool_features(inputs),setup["head"])
    for row in ranked:
        candidate = candidates[row["identity"]]
        if "rank" not in candidate:
            candidate.update(rank=sum("rank" in c for c in candidates)+1,
                             score=row["score"],raw_index=row["id"],evidence=row["evidence"])
    return ranked


def source(stage,root):
    prev = root/V163
    phase = "development" if stage in FIT_STAGES else "historical"
    folder = prev/"actor"/stage
    check(folder/"seal.json",sealed(prev/f"{phase}_predictions.json")["stages"][stage])
    freeze = sealed(folder/"seal.json")
    check(prev/"protocol.json",freeze["protocol"])
    old,old_seal = archived(root,stage)
    return folder,freeze,old,old_seal


def rank_inputs(inputs):
    # Preserve raw aliases of different completed maps and measured anchors.
    return list({(key_of(h),key_of({"labels":h["completed"]}),h["anchor_index"]):h
                 for h in reversed(inputs)}.values())[::-1]


def predict_case(root,sid,state,archive,old):
    n,pool,a1,anchors,_ = inputs(root,sid,state)
    selected = pool[a1["selected"]]["labels"] if a1["selected"] is not None else None
    baseline = a1["numbering"]
    assert baseline==archive["arms"][H0]["numbering"]==old["arms"][ARMS[0]]["numbering"]
    assert archive["arms"][H1R4]==old["arms"][ARMS[4]]
    assert anchors==archive["anchors"]
    setup=state[4]
    reproduced=raw_order(pool_features(pool),setup["head"])
    stored={key_of(h):h for h in pool}
    for x in reproduced:
        y=stored[key_of(x)]
        np.testing.assert_allclose(x["features"],y["features"],rtol=0,atol=1e-12)
        np.testing.assert_allclose(x["score"],y["score"],rtol=0,atol=1e-10)
    for previous, name, baseline_pool in ((old,ARMS[4],old["arms"][ARMS[3]]["pool"]),
        (archive,H4,archive["arms"][archive["selected_graph"]]["pool"])):
        final,ranked,why = integrate(n,pool,hypotheses(baseline_pool),baseline,selected,anchors,setup)
        assert labels_of(final)==labels_of(previous["arms"][name]["numbering"]) and why==previous["arms"][name]["disposition"]
        assert [key_of(h) for h in ranked]==[key_of(h) for h in previous["arms"][name]["pool"]]
    path=state[1]/"graph"/sid/"prediction.npz"
    check(path,sealed(path.with_name("actor.json"))["prediction_sha256"])
    measured=npz(path)
    membership,vertex=measured["membership"],measured["vertex_index"]
    assert len(np.unique(vertex))==len(vertex)
    cs,hyp=assembly(archive,baseline,membership,vertex)
    ranked=ranks(cs,rank_inputs(hyp),setup)
    for c in cs:
        if c["identity"]!=0:
            assert "rank" in c
    n.clear()
    return {"candidates":cs,"ranked_raw":ranked,"h3_available":H3 in archive["arms"],
            "original_assigned":int((maps(measured,baseline)[0]>0).sum()),
            "vertex_sha256":point_signature(vertex,np.zeros(len(vertex),np.int8)),
            "measured_source":str(path),"measured_sha256":file_sha256(path)}


def prepare(root,out,stage):
    folder,freeze,old,old_seal=source(stage,root)
    data={}
    state=load_stage(root,stage)
    for sid in freeze["anatomies"]:
        a=source_case(folder,sid,freeze)
        b=source_case(old,sid,old_seal)
        assert a["previous_actor_sha256"]==old_seal["anatomies"][sid]
        target=out/"inventory"/stage/f"{sid}.json"
        row=predict_case(root,sid,state,a,b)
        receipt(target,{**row,"v163_sha256":freeze["anatomies"][sid],"v162_sha256":old_seal["anatomies"][sid]})
        data[sid]=file_sha256(target)
    receipt(out/"inventory"/stage/"seal.json",{"anatomies":data,"protocol":file_sha256(out/"protocol.json")})


def measured_evidence(n, anchors, base, mapped, edges, p):
    common=base.keys()&mapped.keys()
    caudal_base=max(base.values(),default=0)
    caudal_new=max(mapped.values(),default=0)
    # Compare absolute starts only where exactly the same measured caudal group
    # can support both candidate identities.
    first0={i for i,v in base.items() if v==caudal_base}
    first1={i for i,v in mapped.items() if v==caudal_new}
    gains=[]
    if first0 and first0==first1:
        center=level_centers(label_groups({i:base[i] for i in first0}),n.by_id)[caudal_base]
        gains=[abs(float(anchor_error(center,caudal_base,a,n.prior,n.priors)))-
               abs(float(anchor_error(center,caudal_new,a,n.prior,n.priors))) for a in anchors if a["valid"]]
    differences=[q[mapped[j]-mapped[i]+4]-q[base[j]-base[i]+4] for (i,j),q in zip(edges,p,strict=True)
                 if i in common and j in common]
    changes=[mapped[i]-base[i] for i in sorted(common) if mapped[i]!=base[i]]
    return {"anchor_gains":gains,"mean_edge_probability_change":float(np.mean(differences)) if differences else None,
            "shared_edges":len(differences),"dominant_shift":max(set(changes),key=lambda k:(changes.count(k),-k))
            if changes else None}


def conservative(candidates, base_score, margin, margin_unit, anchor_margin, assigned):
    eligible=[]
    output={}
    for c in candidates:
        i=c["identity"]
        delta=None if base_score is None or "score" not in c else c["score"]-base_score
        test=c["comparison"]
        gains=test["anchor_gains"]
        support=len({p["family"] for p in c["provenance"]})
        value=None if delta is None else delta/max(margin_unit,1e-12)-c["reassigned"]/max(assigned,1)
        if i==0:
            reason="exact A1"
        elif delta is None or delta<=0:
            reason="no positive measured S2 difference"
        elif c["reassigned"]==0 and c["filled"]>0:
            eligible.append((value,c["score"],-i))
            reason="fill-only support"
        elif (margin is not None and delta>margin and value>0 and support>=2 and gains and
              min(gains)>=0 and max(gains)>=anchor_margin and test["mean_edge_probability_change"] is not None and
              test["mean_edge_probability_change"]>=-1e-12):
            eligible.append((value,c["score"],-i))
            reason="absolute anchor and cross-source support"
        else:
            reason="reassignment risk exceeds measured evidence"
        output[i]={"reason":reason,"score":value,"damage_upper_bound_measured":c["reassigned"]}
    chosen=-max(eligible)[2] if eligible else 0
    return chosen,output


def decide_case(n, inventory, archive, a1, anchors, setup, anchor_margin):
    candidates=inventory["candidates"]
    ranked=hypotheses(inventory["ranked_raw"])
    baseline=a1["numbering"]
    selected=a1["selected"]
    previous=archive["arms"][H0]["selected_raw"]
    base_variant=next((v for v in ranked if previous is not None and key_of(v)==key_of({"labels":previous})
                       and v["family"]=="A1"),None)
    base_score=base_variant["score"] if base_variant else None
    fraction,policy=setup["policy"]
    margin=None if fraction is None else fraction*setup["margin_unit"]
    actual_by_id={key_of({"labels":c["completed"]}):c["identity"] for c in candidates}
    local={v["id"]:v for v in ranked}
    results={P0:{"id":0,"numbering":baseline,"why":"exact A1"}}
    top=ranked[0] if ranked else None
    def render(identity):
        if identity==0:
            return baseline
        v=local[candidates[identity]["raw_index"]]
        proposal=n.apply([v],[],0.,"cautious",best=True,anchor=anchors[v["anchor_index"]],
                         anchors=[*n.anchors,*anchors[1:]])
        assert key_of({"labels":labels_of(proposal)})==key_of({"labels":candidates[identity]["completed"]})
        return proposal
    identity=top["identity"] if top else 0
    results[P1A]={"id":identity,"numbering":render(identity),"why":"frozen S2 best completed map" if identity else "exact A1"}
    out, why, identity = baseline,"exact A1 fallback",0
    if not top or top["family"]=="A1":
        why="highest S2 candidate is archived" if top else "no candidate"
    elif selected is None or base_variant is None:
        why="no archived comparison score"
    else:
        proposed, accepted=replace_map(n,ranked,baseline,previous,anchors,fraction,setup["margin_unit"],policy)
        identity=actual_by_id.get(key_of({"labels":labels_of(proposed)})) if accepted else 0
        if identity is None:
            identity,why=0,"legacy consensus map absent from sealed inventory"
        elif accepted and identity:
            out,why=proposed,"frozen replacement accepted"
        else:
            why="frozen replacement margin or exact A1"
    results[P1B]={"id":identity,"numbering":out,"why":why}
    base=labels_of(baseline)
    for c in candidates:
        mapper={int(i):v for i,v in c["completed"].items()}
        c["comparison"]=measured_evidence(n,anchors,base,mapper,archive["edges"],archive["probabilities"]["learned"])
    chosen, audit=conservative(candidates,base_score,margin,setup["margin_unit"],anchor_margin,inventory["original_assigned"])
    results[P2]={"id":chosen,"numbering":render(chosen),"why":audit[chosen]["reason"] if chosen else "exact A1 fallback"}
    for arm,r in results.items():
        if r["id"]==0 and r["numbering"]!=baseline:
            raise ValueError(f"Altered A1 fallback in {arm}")
    return {"arms":results,"p2":audit,"candidates":candidates,"base_s2":base_score,"margin":margin}


def predict(root,out,stage):
    if not sealed(out/"oracle_gate.json")["go"]:
        raise ValueError("The preservation oracle gate did not authorize actor comparisons")
    folder,freeze,_,_=source(stage,root)
    state=load_stage(root,stage)
    prior=sealed(root/V160/"protocol.json")
    public=out/"inventory"/stage
    lock=sealed(public/"seal.json")
    cases={}
    for sid in lock["anatomies"]:
        inventory=source_case(public,sid,lock)
        archive=source_case(folder,sid,freeze)
        n,_,a1,anchors,_=inputs(root,sid,state)
        row=decide_case(n,inventory,archive,a1,anchors,state[4],prior["anchor_margin"])
        target=out/"actor"/stage/f"{sid}.json"
        receipt(target,{**row,"inventory_sha256":lock["anatomies"][sid]})
        cases[sid]=file_sha256(target)
        n.clear()
    receipt(out/"actor"/stage/"seal.json",{"anatomies":cases,"protocol":file_sha256(out/"protocol.json")})
