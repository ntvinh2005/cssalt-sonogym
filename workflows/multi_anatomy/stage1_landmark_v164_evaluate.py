"""Join sealed candidate identities to the original evaluator and compute bounds."""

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
from .stage1_landmark_v138_graph import items
from .stage1_landmark_v138_run import release
from .stage1_landmark_v151 import load_actor, score_case
from .stage1_landmark_v160 import context
from .stage1_landmark_v162_decode import ARMS
from .stage1_landmark_v163_study import H0,H2,H3,H4
from .stage1_landmark_v164_actor import P0,P1A,P1B,P2,V162,V163,point_labels,point_signature,source
from .stage1_landmark_v164_oracle import Choice,budget,catastrophe,frontier,optimum,transitions
from .stage1_transition_v155 import source_case

INVENTORIES={"A1":{"A1"},"A1+H2":{"A1","H2"},"A1+H2+H3":{"A1","H2","H3"}}
ACTOR_ARMS=(P0,P1A,P1B,P2)


def views(row, group, top=None):
    return [c for c in row["candidates"] if c["identity"]==0
            or set(c["families"])&INVENTORIES[group] and (top is None or c["rank"]<=top)]


def selection_case(out,stage,sid,d,archive,old):
    base=archive["arms"][H0]["score"]["domains"]["target_semantic"]["correct"]
    q=archive["qualified"]
    mask,before,ref=d["qualified"],d[H0],d["reference_owner"]
    membership,vertex=d["membership"],d["vertex_index"]
    assert (np.count_nonzero(mask&(before==ref)),int(mask.sum()))==(base,q)
    assert not np.any(mask & (ref==0))
    assert point_signature(vertex,np.zeros(len(vertex),np.int8))==old["vertex_sha256"]
    public=npz(__import__("pathlib").Path(old["measured_source"]))
    for k in ("vertex_index","membership"):
        np.testing.assert_array_equal(public[k],d[k])
    results=[]
    for c in old["candidates"]:
        labels=point_labels(membership,c["completed"])
        assert point_signature(vertex,labels)==c["point_sha256"]
        counts=transitions(labels,before,ref,mask)
        assert counts["correct"]==base+counts["gained"]-counts["damaged"]
        families=sorted({r["family"] for r in c["provenance"]})
        raw={family:max((int((mask&(point_labels(membership,p["raw"])==ref)).sum())
                          for p in c["provenance"] if p["family"]==family and "raw" in p),default=None)
             for family in families}
        results.append({**counts,"net":counts["gained"]-counts["damaged"],"identity":c["identity"],
                        "catastrophic":catastrophe(base,counts["correct"],q),"families":families,
                        "rank":c.get("rank"),"raw_correct":raw})
    np.testing.assert_array_equal(point_labels(membership,old["candidates"][0]["completed"]),before)
    for key,arm in (("A1",H0),("H2",H2),("H3",H3)):
        c=[x["correct"] for x in results if any(p["family"]==key and "raw" in p
              for p in old["candidates"][x["identity"]]["provenance"])]
        if arm in archive["arms"]:
            assert max(c,default=0)==archive["arms"][arm]["propagated_ceiling"],(sid,arm)
        else:
            assert not c
    return {"cohort":archive["cohort"],"anatomy":sid,"qualified":q,"base":base,"h3_available":old["h3_available"],
            "perfect":archive["perfect_cluster"],"v155_diagnostic":archive["union"],
            "H4_completed_ceiling":archive["arms"][H4]["propagated_ceiling"],"candidates":results,
            "A1_info":archive["arms"][H0]["score"]["domains"]["target_semantic"]}


def evaluate_inventory(root,out,stage):
    public=out/"inventory"/stage
    lock=sealed(public/"seal.json")
    check(out/"protocol.json",lock["protocol"])
    old=sealed(root/V163/"evaluation"/f"{stage}.json")
    old162=sealed(root/V162/"evaluation"/f"{stage}.json")
    report={}
    assert set(lock["anatomies"])==set(old)==set(old162)
    for sid in lock["anatomies"]:
        a,b=old[sid],old162[sid]
        p=root/V163/"evaluated_maps"/f"{sid}.npz"
        p2=root/V162/"evaluated_maps"/f"{sid}.npz"
        check(p,a["map_sha256"])
        check(p2,b["map_sha256"])
        d,e=npz(p),npz(p2)
        for k in ("vertex_index","membership","qualified","reference_owner","R2_G0"):
            np.testing.assert_array_equal(d[k],e[k])
        np.testing.assert_array_equal(d[H0],e[ARMS[0]])
        np.testing.assert_array_equal(d["V163-H1-R4"],e[ARMS[4]])
        for name,val in ((H0,d[H0]),("V163-H1-R4",d["V163-H1-R4"]),(H4,d[H4])):
            values=transitions(val,d[H0],d["reference_owner"],d["qualified"])
            target=a["arms"][name]["score"]["domains"]["target_semantic"]
            assert values["correct"]==target["correct"]
            assert {k:values[k] for k in ("gained","damaged","preserved")}==a["arms"][name]["damage"]["A1"]
        card=source_case(public,sid,lock)
        assert a["actor_sha256"]==card["v163_sha256"] and b["actor_sha256"]==card["v162_sha256"]
        report[sid]=selection_case(out,stage,sid,d,a,card)
    receipt(out/"candidate_evaluator"/f"{stage}.json",report)
    print("Exact candidate evaluation",stage,len(report),flush=True)


def grouped_result(cases,plan,cohort):
    ids=sorted(cases)
    baseline=sum(cases[s]["base"] for s in ids)
    qualified=sum(cases[s]["qualified"] for s in ids)
    lines,complete,selections={}, {},{}
    for inv in INVENTORIES:
        options=[]
        for sid in ids:
            options.append([Choice(c["identity"],c["gained"],c["damaged"]) for c in views(cases[sid],inv)
                            if not c["catastrophic"]])
        paths=frontier(options,min_improved=plan["minimum_improved"])
        complete[inv]=[{k:r[k] for k in ("damaged","net","improved","gained")}
                       for r in paths]
        lines[inv]={}
        selections[inv]={}
        for bp in [*plan["budget_basis_points"],None]:
            cap=None if bp is None else budget(baseline,bp)
            best=optimum(paths,cap)
            name="unconstrained" if bp is None else str(bp)
            lines[inv][name]={k:v for k,v in best.items() if k!="ids"}
            lines[inv][name].update(correct=baseline+best["net"],accuracy=(baseline+best["net"])/qualified,
                preserved=baseline-best["damaged"],preservation=(baseline-best["damaged"])/baseline,
                budget=cap,worsened=0,new_catastrophes=0,qualified=qualified)
            selections[inv][name]=dict(zip(ids,best["ids"],strict=True))
        if inv=="A1+H2+H3":
            feasible=optimum(paths,budget(baseline,100),plan["minimum_improved"])
    top={str(k):sum(max(v["correct"] for v in views(cases[s],"A1+H2+H3",k)) for s in ids) for k in (3,5)}
    result={"cohort":cohort,"anatomies":len(ids),"baseline":baseline,"qualified":qualified,
            "lines":lines,"top_s2":top,"perfect":sum(cases[s]["perfect"] for s in ids),
            "reference_conditioned_v155_union":sum(cases[s]["v155_diagnostic"] for s in ids),
            "H4_completed_ceiling":sum(cases[s]["H4_completed_ceiling"] for s in ids)}
    gate=None
    if cohort=="D28":
        assert (baseline,qualified,result["perfect"],result["reference_conditioned_v155_union"],result["H4_completed_ceiling"])==(
            30353,34023,33509,32438,32004)
        assert budget(baseline,100)==plan["maximum_d28_damage"]
        gate={"go":feasible is not None and feasible["net"]>=plan["minimum_net"] and
              baseline+feasible["net"]>=plan["minimum_d28_correct"],
              "complete_frontier":True,
              "feasible_at_two_improved":None if feasible is None else {k:v for k,v in feasible.items() if k!="ids"},
              "scientific_target_unconstrained":lines["A1+H2+H3"]["unconstrained"]["correct"]>=plan["scientific_target"],
              "scientific_target_99_preserved":lines["A1+H2+H3"]["100"]["correct"]>=plan["scientific_target"]}
    return result,complete,selections,gate


def evaluate_actor(root,out,stage):
    folder=out/"actor"/stage
    lock=sealed(folder/"seal.json")
    check(out/"protocol.json",lock["protocol"])
    state,_,_,archive=context(root,stage)
    role,base,*_=state
    previous=sealed(root/V163/"evaluation"/f"{stage}.json")
    utility=sealed(out/"candidate_evaluator"/f"{stage}.json")
    report={}
    for sid,_,_,_,args in items(root,archive,role,lock["anatomies"]):
        row=source_case(folder,sid,lock)
        loaded=load_actor(root,sid,state)
        n=loaded[0]
        actor,ref,mask,baseline=score_case(root,sid,state,loaded,args)
        _,before=baseline(None)
        path=root/V163/"evaluated_maps"/f"{sid}.npz"
        check(path,previous[sid]["map_sha256"])
        old=npz(path)
        for k,v in (("vertex_index",mask.indices),("membership",mask.membership),("qualified",mask.target),
                    ("reference_owner",ref["owner"]),(H0,before)):
            np.testing.assert_array_equal(old[k],v)
        structure=cluster_score(actor,ref)
        edge=sealed(base/"graph"/sid/"evaluation.json")["fitting"]["reference_edge"]
        options={c["identity"]:c for c in utility[sid]["candidates"]}
        arrays={}
        record={}
        for arm,data in row["arms"].items():
            numbering=data["numbering"]
            pred=maps(actor,numbering)[0]
            counts=transitions(pred,before,ref["owner"],mask.target)
            opt=options[data["id"]]
            assert counts["correct"]==opt["correct"] and counts["damaged"]==opt["damaged"]
            candidate=row["candidates"][data["id"]]
            assert point_signature(mask.indices,pred)==candidate["point_sha256"]
            if data["id"]==0:
                np.testing.assert_array_equal(before,pred)
            value=score(actor,numbering,ref,structure,edge,mask)
            assert counts["correct"]==value["domains"]["target_semantic"]["correct"]
            arrays[arm]=pred
            record[arm]={"score":value,"A1":counts,
                "R2":transitions(pred,old["R2_G0"],ref["owner"],mask.target),
                "disposition":data["why"],"identity":data["id"],"regret":max(r["correct"] for r in options.values())-counts["correct"]}
        digest=emit(out/"evaluated_maps"/f"{sid}.npz",vertex_index=mask.indices,**arrays)
        n.clear()
        report[sid]={"cohort":role,"arms":record,"array_sha256":digest}
    receipt(out/"evaluation"/f"{stage}.json",report)
    print("Scored actor",stage,len(report),flush=True)


def cohort_actor(cases, plan):
    result={}
    for arm in ACTOR_ARMS:
        values={s:r["arms"][arm] for s,r in cases.items()}
        origin={s:r["arms"][P0]["score"]["domains"]["target_semantic"] for s,r in cases.items()}
        target={s:v["score"]["domains"]["target_semantic"] for s,v in values.items()}
        standard=summary({s:v["score"] for s,v in values.items()})
        gross={b:{k:sum(v[b][k] for v in values.values()) for k in ("gained","damaged","preserved")} for b in ("A1","R2")}
        result[arm]={"metrics":standard,"A1":gross["A1"],"R2":gross["R2"],
                     "net":gross["A1"]["gained"]-gross["A1"]["damaged"],
                     "improved":sum(t["correct"]>origin[s]["correct"] for s,t in target.items()),
                     "new_catastrophic":[s for s,t in target.items() if catastrophe(origin[s]["correct"],t["correct"],t["qualified"])],
                     "engineering":engineering({s:v["score"] for s,v in values.items()}),
                     "regret":sum(v["regret"] for v in values.values()),
                     "accepted":sum(v["identity"]!=0 for v in values.values()),
                     "reasons":dict(Counter(v["disposition"] for v in values.values())),
                     "paired":paired_interval(target,origin,"correct","qualified",draws=plan["bootstrap_replicates"],seed=plan["bootstrap_seed"])}
    return result


def decision(root,out,cases,plan):
    result=cohort_actor(cases,plan)
    official=summary({s:r["R2"]["scores"]["E0"] for s,r in sealed(
        release(root,"6b")/"development.json")["cases"].items()})
    reference=official["domains"]["target_semantic"]
    for arm,r in result.items():
        target=r["metrics"]["domains"]["target_semantic"]
        r["gates"]={"net":r["net"]>=plan["minimum_net"] and target["correct"]>=plan["minimum_d28_correct"],
            "anatomies":r["improved"]>=plan["minimum_improved"],"preservation":r["A1"]["damaged"]<=plan["maximum_d28_damage"],
            "catastrophes":not r["new_catastrophic"],"engineering":r["engineering"]["pass"]}
        r["official_guards"]={"correct":target["correct"]>reference["correct"],
            "macro":target["overall_accuracy_anatomy_macro"]>reference["overall_accuracy_anatomy_macro"],
            "structures":all(r["metrics"]["structures"][k]>=official["structures"][k] for k in ("numbered_50","numbered_75")),
            "failures":all(r["metrics"]["reliability"][k]<=official["reliability"][k] for k in ("below_20","complete_abstention")),
            "preservation":r["R2"]["damaged"]<=budget(reference["correct"],100)}
    choice=P2 if all(result[P2]["gates"].values()) else P0
    receipt(out/"development.json",{"selected":choice,"reference_official_correct":reference["correct"],"results":result,
        "promoted":choice!=P0,"P3":"ineligible without complete nested upstream lineage"})
    print("V16.4 D28 lock",choice,flush=True)
