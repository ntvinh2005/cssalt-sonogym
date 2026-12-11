"""Evaluate frozen V16.2 predictions against the original measured identities."""

from collections import Counter

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v131_evaluate import paired_interval
from .stage1_landmark_v131_run import cluster_score
from .stage1_landmark_v132_evaluate import engineering
from .stage1_landmark_v134a_evaluate import score, summary
from .stage1_landmark_v134b_priors import qualified_owners
from .stage1_landmark_v138_graph import items
from .stage1_landmark_v138_run import release
from .stage1_landmark_v142 import labels_of
from .stage1_landmark_v151 import load_actor, score_case
from .stage1_landmark_v153_evaluate import count, point_counts
from .stage1_landmark_v160 import context
from .stage1_landmark_v162_decode import ARMS
from .stage1_landmark_v162_relation import MODES
from .stage1_landmark_v162_reproduce import FIT_STAGES, V161
from .stage1_transition_v155 import hypotheses, source_case


def relation_score(card, owners, n):
    edges = [tuple(e) for e in card["edges"]]
    y = np.array([owners[j]-owners[i]+4 if i in owners and j in owners else -1 for i,j in edges])
    qualified = y>=0
    same = np.asarray([bool(n.by_id[i]["track"] and n.by_id[i]["track"]==n.by_id[j]["track"]) for i,j in edges])
    out = {"target_offset":[int(v)-4 if v>=0 else None for v in y],
           "same_track":same, "features_qualified":int(qualified.sum()),"estimators":{}}
    for method, values in card["probabilities"].items():
        p=np.array(values).reshape((-1,9))
        predicted=p.argmax(axis=1)
        conf=p.max(axis=1)
        hit=predicted==y
        cm=np.zeros((9,9),int)
        np.add.at(cm,(y[qualified],predicted[qualified]),1)
        bins=[]
        for ix in range(10):
            found=qualified & (np.minimum((conf*10).astype(int),9)==ix)
            bins.append([int(found.sum()),int((found&hit).sum()),float(conf[found].sum())])
        point=lambda x:[int(x.sum()),int((x&hit).sum())]
        out["estimators"][method]={"confusion":cm, "nll_sum":float(-np.log(np.maximum(p[qualified,y[qualified]],1e-12)).sum()),
          "same_track":point(qualified&same),"cross_track":point(qualified&~same),
          "confidence_bins":bins,"qualified_confidence":conf[qualified],"unqualified_confidence":conf[~qualified],
          "confidence_trials":{str(t):point(qualified&(conf>=t)) for t in (.55,.65,.75,.85,.9)}}
    return out


def grouping(component, edges, owners, old, weights, n):
    pos = {i:(k,v) for k,group in enumerate(component) for i,v in group}
    kept = [(i,j) for i,j in edges if i in owners and j in owners]
    correct = total = lost = cross = 0
    qualifiers = Counter((n.by_id[i]["track"],lev) for i,lev in owners.items() if n.by_id[i]["track"])
    tracks = {}
    for i,v in owners.items():
        tracks.setdefault(n.by_id[i]["track"],set()).add(v)
    subtotals={k:[0,0,0] for k in ("fragmented","incomplete_track","same_track","cross_track")}
    for i,j in kept:
        attached = i in pos and j in pos and pos[i][0]==pos[j][0]
        exact = attached and pos[j][1]-pos[i][1]==owners[j]-owners[i]
        correct += exact
        total += attached
        cross += attached and owners[i]!=owners[j]
        lost += i in old and j in old and old[j]-old[i]==owners[j]-owners[i] and not exact
        a,b=(n.by_id[x]["track"] for x in (i,j))
        strata = ["same_track" if a and a==b else "cross_track"]
        if qualifiers[a,owners[i]]>1 or qualifiers[b,owners[j]]>1:
            strata.append("fragmented")
        if (a and len(tracks[a])<5) or (b and len(tracks[b])<5):
            strata.append("incomplete_track")
        for k in strata:
            subtotals[k][0]+=1
            subtotals[k][1]+=attached
            subtotals[k][2]+=exact
    ideal = {}
    for group in component:
        hi=max(v for _,v in group)
        candidate=[{i:v+t for i,v in group} for t in range(1,6-hi)]
        if candidate:
            ideal.update(max(candidate,key=lambda q:count(q,weights)))
    return {"qualified":len(kept),"covered":total,"exact":correct,"A1_correct_lost":lost,"cross_level_covered":cross,
            "components":len(component),"spans":[max(v for _,v in c) for c in component],
            "unresolved_nodes":len(n.rows)-len(pos),"nodes":len(n.rows),
            "ideal_correct":count(ideal,weights),"ideal_labels":ideal,"strata":subtotals,
            "cycle_consistent":True}


def preservation(level,before,reference,qualified):
    a=qualified&(before==reference)
    b=qualified&(level==reference)
    return {"preserved":int((a&b).sum()),"damaged":int((a&~b).sum()),"gained":int((~a&b).sum())}


def evaluate(root,out,stage, *, control=ARMS[0], final_arm=ARMS[4], case_hook=None):
    category="development" if stage in FIT_STAGES else "historical"
    locks=sealed(out/f"{category}_predictions.json")
    folder=out/"actor"/stage
    check(folder/"seal.json",locks["stages"][stage])
    freeze=sealed(folder/"seal.json")
    check(folder/"fitting.json",freeze["fitting"])
    state,union,seal,archive=context(root,stage)
    role,base,path,_,setup,ctx,*_=state
    baseline=sealed(root/V161/"graph_evaluator"/f"{stage}.json")
    report={}
    for sid,_,_,_,args in items(root,archive,role,ctx["validation"]):
        card=source_case(folder,sid,freeze)
        loaded=load_actor(root,sid,state)
        n=loaded[0]
        actor,ref,mask,record=score_case(root,sid,state,loaded,args)
        _, old=record(None)
        official=npz(path/"S2/evaluator"/f"{sid}.npz")["R2"]
        owners=qualified_owners(actor,n.rows,ref)
        hist=point_counts(actor,ref,mask)
        q=int(mask.target.sum())
        oracle=baseline[sid]["options"]["E2"]["oracle"]
        old_union=baseline[sid]["union"]
        frozen=hypotheses(source_case(union,sid,seal)["candidates"])
        if max((count(h["completed"],hist) for h in frozen),default=0)!=old_union:
            raise ValueError("Frozen union outcome differs from reproduction")
        edge=sealed(base/"graph"/sid/"evaluation.json")["fitting"]["reference_edge"]
        structure=cluster_score(actor,ref)
        before=labels_of(card["arms"][control]["numbering"])
        arms, relative={},{}
        arrays={"vertex_index":mask.indices,"membership":mask.membership,"qualified":mask.target,
                "reference_owner":ref["owner"],"R2_G0":official}
        for arm,product in card["arms"].items():
            decision=product["numbering"]
            levels=maps(actor,decision)[0]
            value=score(actor,decision,ref,structure,edge,mask)
            h=hypotheses(product["pool"])
            correct=value["domains"]["target_semantic"]["correct"]
            raw=max((count(v["labels"],hist) for v in h),default=0)
            propagated=max((count(v["completed"],hist) for v in h),default=0)
            selected={int(i):l for i,l in (product["selected_raw"] or {}).items()}
            selected_complete=next((count(v["completed"],hist) for v in h if v["labels"]==selected),None)
            arms[arm]={"score":value,"candidate_count":len(h),"raw_ceiling":raw,"propagated_ceiling":propagated,
                       "union_ceiling":max(old_union,propagated),"raw_selected":count(selected,hist),
                       "selected_completed":selected_complete,"regret":max(propagated,correct)-correct,
                       "disposition":product.get("disposition"),"damage":{
                       name:preservation(levels,b,ref["owner"],mask.target) for name,b in (("A1",old),("R2",official))}}
            arrays[arm]=levels
            if "relative" in product:
                groups=product["relative"][0] if product["relative"] else ()
                relative[arm]=grouping(groups,card["edges"],owners,before,hist,n)
        np.testing.assert_array_equal(arrays[control],old,err_msg=f"{sid}: exact A1 changed")
        if card["arms"][final_arm]["disposition"]!="accepted graph candidate":
            np.testing.assert_array_equal(arrays[final_arm],old,err_msg=f"{sid}: exact fallback changed")
        arrays["gained"] = mask.target & (arrays[final_arm]==ref["owner"]) & (old!=ref["owner"])
        arrays["damaged"] = mask.target & (arrays[final_arm]!=ref["owner"]) & (old==ref["owner"])
        pointfile=out/"evaluated_maps"/f"{sid}.npz"
        digest=emit(pointfile,**arrays)
        relation=relation_score(card,owners,n)
        if relation["features_qualified"]!=baseline[sid]["options"]["E2"]["connectivity"]["qualified_edges"]:
            raise ValueError(f"{sid}: matched edge ownership differs")
        report[sid]={"cohort":role,"qualified":q,"perfect_cluster":int(mask.mask.sum()),"union":old_union,
                     "perfect_relation_sacrum":oracle["sacrum"]["correct"],"perfect_relation_ideal":oracle["ideal"]["correct"],
                     "arms":arms,"relative":relative,"relations":relation,"solver":card["solver"],"map_sha256":digest,
                     "actor_sha256":freeze["anatomies"][sid]}
        if case_hook is not None:
            case_hook(sid, card, report[sid], arrays, owners, hist, n)
        n.clear()
        print("Evaluated",stage,sid,[r["score"]["domains"]["target_semantic"]["correct"] for r in arms.values()],flush=True)
    receipt(out/"evaluation"/f"{stage}.json",report)


def arm_summary(cases, arm, *, control=ARMS[0]):
    entries = {s:r["arms"][arm] for s,r in cases.items()}
    measure = summary({s:r["score"] for s,r in entries.items()})
    target = measure["domains"]["target_semantic"]
    correct = lambda r:r["score"]["domains"]["target_semantic"]["correct"]
    old = {s:correct(r["arms"][control]) for s,r in cases.items()}
    improved=[s for s,r in entries.items() if correct(r)>old[s]]
    severe=[s for s,r in entries.items() if correct(r)<.2*cases[s]["qualified"]<=old[s]]
    trans={label:{k:sum(r["damage"][label][k] for r in entries.values())
                  for k in ("preserved","damaged","gained")} for label in ("A1","R2")}
    return {"measure":measure,"correct":target["correct"],"qualified":target["qualified"],"assigned":target["assigned"],
            "net":target["correct"]-sum(old.values()),"improved":improved,"new_catastrophes":severe,
            "damage":trans,"engineering":engineering({s:r["score"] for s,r in entries.items()}),
            **{k:sum(r[k] for r in entries.values()) for k in ("raw_ceiling","propagated_ceiling","union_ceiling","regret")}}


def decide(root,out,plan):
    stages={s:sealed(out/"evaluation"/f"{s}.json") for s in FIT_STAGES}
    data={sid:r for part in stages.values() for sid,r in part.items()}
    if len(data)!=28 or any(r["cohort"]!="D28" for r in data.values()):
        raise ValueError("Incomplete D28 evaluation")
    policies={}
    settings=[sealed(out/"actor"/s/"fitting.json") for s in FIT_STAGES]
    for mode in MODES:
        losses={}
        for study in settings:
            for cell in study["inner_validation"]["losses"][mode]:
                key=cell["regularization"],cell["temperature"]
                losses.setdefault(key,[]).append(cell["nll"])
        policies[mode]=min(losses,key=lambda k:np.mean(losses[k]))
    thresholds=Counter(v["confidence_threshold"] for v in settings)
    confidence=max(thresholds,key=lambda k:(thresholds[k],k))
    metrics={a:arm_summary(data,a) for a in ARMS}
    previous,new=metrics[ARMS[0]],metrics[ARMS[4]]
    r2=summary({s:r["R2"]["scores"]["E0"] for s,r in sealed(
                release(root,"6b")/"development.json")["cases"].items()})
    gates={"net":new["net"]>=plan["min_net"] and new["correct"]>=30524,
           "anatomies":len(new["improved"])>=plan["min_improved"],
           "preservation":new["damage"]["A1"]["damaged"]<=plan["max_damage"] and (
               new["damage"]["A1"]["preserved"]>=plan["min_retention"]*previous["correct"]),
           "no_new_catastrophes":not new["new_catastrophes"],"engineering":new["engineering"]["pass"]}
    official=r2["domains"]["target_semantic"]
    comparison=new["measure"]["domains"]["target_semantic"]
    r2_guards={"correct":comparison["correct"]>official["correct"],
               "macro":comparison["overall_accuracy_anatomy_macro"]>official["overall_accuracy_anatomy_macro"],
               "structures":all(new["measure"]["structures"][k]>=r2["structures"][k]
                                for k in ("numbered_50","numbered_75")),
               "failures":all(new["measure"]["reliability"][k]<=r2["reliability"][k]
                              for k in ("below_20","complete_abstention")),
               "preservation":new["damage"]["R2"]["damaged"]<=.01*official["correct"]}
    baseline={s:r["arms"][ARMS[0]]["score"]["domains"]["target_semantic"] for s,r in data.items()}
    paired={a:paired_interval({s:r["arms"][a]["score"]["domains"]["target_semantic"] for s,r in data.items()},
               baseline,"correct","qualified",draws=plan["bootstrap_replicates"],seed=plan["bootstrap_seed"]) for a in ARMS}
    receipt(out/"development.json",{"metrics":metrics,"gates":gates,"promotes":all(gates.values()),"paired":paired,
            "official_guards":r2_guards,"replaces_R2":all(gates.values()) and all(r2_guards.values()),
            "historical_parameters":policies,"historical_threshold":confidence,
            "evaluations":{s:file_sha256(out/"evaluation"/f"{s}.json") for s in FIT_STAGES}})
    print("D28 promotion checks",gates,"points",new["correct"],flush=True)
