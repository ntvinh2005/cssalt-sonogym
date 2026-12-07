"""Train hard-error repair heads, lock calibration and score measured partitions."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v8_audit import PROTOCOL as V8
from .stage1_landmark_v8_evaluation import PARTS
from .stage1_landmark_v9_evaluate import challenge_pairs
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v93_binary import fit_logistic
from .stage1_landmark_v10_evaluate import action_quality, changes, evaluate
from .stage1_landmark_v101_metrics import cohort_metrics
from .stage1_landmark_v11_evaluate import semantic_score
from .stage1_landmark_v111_run import merge_types, score_other, score_targets
from .stage1_landmark_v112_graph import FEATURES, build_graph, fit, predict, raw_score
from .stage1_landmark_v112_run import EXPECTED, PROTOCOL as V112, guards, inputs, oracle_outputs, refined
from .stage1_landmark_v12_data import graph_record, target_scene
from .stage1_landmark_v12_refine import conservative, semantic_probability, train_correction
from .stage1_landmark_v12_train import PROTOCOL, load_joint, prediction

INITIAL = ("A0","B0","J0")
PARENT = {"R0":"J0","R1":"J0","R2":"J0","R3":"J0","R4":"J0","R5":"J0","JH":"JC","JH-R":"JH"}


def cached(work, kinds):
    cases, audits = [], {}
    for kind in kinds:
        dest = work / "graph_data" / kind
        manifest = sealed(dest / "manifest.json")
        check(work / "roles.json", manifest["roles_sha256"])
        for sid, record in manifest["cases"].items():
            p = dest / f"{sid}.npz"
            j = dest / f"{sid}.json"
            check(p, record["graph_sha256"])
            check(j, record["audit_sha256"])
            cases.append({**npz(p),"anatomy":sid, "tier":kind})
            audits[f"{kind}/{sid}"] = sealed(j)
    return cases, audits


def grouped(rows):
    """Balance by anatomy even when a new view adds another labeled scene."""
    anatomies = sorted({r["anatomy"] for r in rows})
    result = []
    for sid in anatomies:
        candidates = [r for r in rows if r["anatomy"] == sid]
        data = {k:np.concatenate([r[k] for r in candidates]) for k in
                ("features","target","evidence","stratum","hard")}
        groups, offset = [], 0
        for row in candidates:
            groups.append(row["group"]+offset)
            offset += row["group"].max(initial=0)+1
        data["group"] = np.concatenate(groups)
        data["anatomy"] = sid
        result.append(data)
    return result


def affinity_head(rows, settings):
    scenes = grouped(rows)
    prob, target, weights = [],[],[]
    audits = []
    for i in range(2):
        model,_ = fit(scenes[i::2],settings)
        for row in scenes[1-i::2]:
            use = row["target"] >= 0
            if not use.any():
                continue
            prob.append(raw_score(row,model)[use])
            target.append(row["target"][use])
            audits.append((row["anatomy"],row["hard"][use],row["stratum"][use],row["evidence"][use]))
            weights.append(np.full(use.sum(),1/use.sum()))
    x,y,w=map(np.concatenate,(prob,target,weights))
    w/=w.sum()
    scale, losses = fit_logistic(x[:,None],y,w,penalty=.001,increasing=True)
    model,summary = fit(scenes,settings)
    model["feature_names"] = np.asarray(FEATURES)
    model["calibration"] = scale
    pred = expit(x*scale[0]+scale[1])
    edge = {}
    hard, strata, evidence = [np.concatenate([a[i] for a in audits]) for i in (1,2,3)]
    for k,name in enumerate((*PARTS,"cross_part")):
        for tag, mask in (("hard",hard),("all",np.ones(len(y),bool))):
            select = (strata==k)&mask
            edge[f"{name}/{tag}"] = {"positive":int(((y==1)&select).sum()),"negative":int(((y==0)&select).sum()),
                "positive_correct":int(((pred>=.5)&(y==1)&select).sum()),
                "negative_correct":int(((pred<.5)&(y==0)&select).sum()),
                "complete_edges":int(((evidence==1)&select).sum())}
    summary["held_fitting"] = {"edges":len(y),"anatomies":len(scenes),"training_calibration_loss":losses,
        "calibrated_brier":float(np.average((pred-y)**2,weights=w)), "edge_groups":edge}
    return model,summary


def unique_relationships(audits):
    result = {}
    for key, row in audits.items():
        sid=key.split("/",1)[1]
        for relationship, pairs in row["relationships"].items():
            result.setdefault(relationship,set()).update((sid,*pair) for pair in pairs)
    return result


def heads(out):
    settings=read_json(V112)["training"]
    folder=out/"heads"
    folder.mkdir(exist_ok=True)
    stage=[]
    for name,kinds in (("fitting",("core",)),("natural",("fold","graph")),
                       ("hard",("fold","graph","target") if (out/"graph_data/target/manifest.json").exists()
                        and sealed(out/"graph_data/target/manifest.json")["cases"] else ("fold","graph"))):
        cases,audits=cached(out,kinds)
        model,report=affinity_head(cases,settings)
        checkpoint=emit(folder/f"{name}.npz",**model)
        groups=unique_relationships(audits)
        stage.append((name,groups))
        receipt(folder/f"{name}.json",{**report,"tiers":list(kinds),"checkpoint_sha256":checkpoint,
            "cases":sorted(audits),"independent_relationships":{k:len(v) for k,v in groups.items()},
            "relationship_groups":{k:sorted(v) for k,v in groups.items()},
            "anatomies_per_relationship":{k:len({row[0] for row in v}) for k,v in groups.items()}})
        if name=="hard":
            correction,checklist=train_correction(cases,settings,model)
            stamp=emit(folder/"semantic.npz",**correction)
            receipt(folder/"semantic.json",{**checklist,"checkpoint_sha256":stamp})
    groups={tag:{k:len(v) for k,v in values.items()} for tag,values in stage}
    hard_extra={k:sorted(values-stage[1][1].get(k,set())) for k,values in stage[2][1].items()}
    receipt(out/"Graph-Hard.json",{"roles_sha256":file_sha256(out/"roles.json"),"independent_groups":groups,
        "additional_target_groups":hard_extra,"target_views_used":sealed(folder/"hard.json")["tiers"][-1]=="target",
        "graph_development_tiers":["fold","graph"],"synthetic_corruption":False})
    print("Graph heads trained",groups,flush=True)


def load_head(out,name):
    card=sealed(out/"heads"/f"{name}.json")
    path=out/"heads"/f"{name}.npz"
    check(path,card["checkpoint_sha256"])
    return npz(path)


def preserved(base, graph, affinity, config, correction=None, other=False):
    membership, classes, actions, audit=conservative(graph,affinity,config,correction=correction,other=other)
    semantic=base["semantic"].copy()
    use=graph["vertex_node"]>=0
    semantic[use]=classes[graph["vertex_node"][use]]
    eligibility=base["decoder_eligible"] & (semantic != 4)
    if np.any((membership>=0)&~eligibility):
        raise ValueError("Refinement left target foreground or assigned an Other group")
    return {**base,"membership":membership,"semantic":semantic,"decoder_eligible":eligibility},actions,audit


def arguments(previous_graph, work):
    archived=sealed(previous_graph/"selection.json")
    models={name:load_head(work,name) for name in ("natural","hard","semantic")}
    check(previous_graph/"J0/affinity.npz",archived["models"]["J0"])
    models["old"]=npz(previous_graph/"J0/affinity.npz")
    return models


def predict_all(original, scene, split, trained, models, config, v112, policy, archived=None):
    base=original["J0"]
    graph=build_graph(base,v112["graph"])
    predictions=dict(original)
    operations, provenance, graphs={}, {}, {}
    if archived is not None:
        predictions["R0"]=archived
    else:
        predictions["R0"],operations["R0"]=refined(base,graph,predict(graph,models["old"]),v112["partition"],True)
        graphs["R0"]=graph
    for arm,name in (("R1","natural"),("R2","hard")):
        if arm=="R2" and not config["target_views_used"]:
            continue
        predictions[arm],operations[arm]=refined(base,graph,predict(graph,models[name]),v112["partition"],True)
        graphs[arm]=graph
    affinity=predict(graph,models["hard"])
    correct=semantic_probability(graph,affinity,models["semantic"])
    for arm in ("R3","R4","R5"):
        predictions[arm],operations[arm],provenance[arm]=preserved(
            base,graph,affinity,config["preservation"],None if arm=="R3" else correct,other=arm=="R5")
        graphs[arm]=graph
    for arm in ("JC","JH"):
        if arm in trained:
            predictions[arm]=prediction(scene,split,trained[arm],torch.device("cpu"))
    if "JC" not in predictions:
        # V11.1 J1 used the same seed, initialization, fitting scenes and budget.
        predictions["JC"]=base
    if "JH" in predictions:
        hard=predictions["JH"]
        hard_graph=build_graph(hard,v112["graph"])
        p=predict(hard_graph,models["hard"])
        q=None if policy=="R3" else semantic_probability(hard_graph,p,models["semantic"])
        predictions["JH-R"],operations["JH-R"],provenance["JH-R"]=preserved(
            hard,hard_graph,p,config["preservation"],q,other=policy=="R5")
        graphs["JH-R"]=hard_graph
    return predictions,operations,graphs,provenance


def score_case(scene, ref, other, predictions, operations, graphs, provenance):
    pairs=challenge_pairs(scene["xyz"],ref["references"])
    scores={arm:evaluate(p,ref,pairs) for arm,p in predictions.items()}
    semantics={}
    for arm,value in predictions.items():
        scores[arm]["merge_types"]=merge_types(scores[arm],ref["references"],read_json(V8))
        semantics[arm]=semantic_score(ref["semantic_target"],other["expanded_target"],other["source_native"],
                                      value["semantic"],value["decoder_eligible"])
    edits={}
    truth=np.where(ref["semantic_target"]>=0,ref["semantic_target"],other["expanded_target"])
    for arm,parent in PARENT.items():
        if arm not in predictions or parent not in predictions:
            continue
        before,after=predictions[parent]["semantic"],predictions[arm]["semantic"]
        changed=before!=after
        matrix=np.zeros((6,5,5),dtype=int)
        np.add.at(matrix,(np.where(truth[changed]>=0,truth[changed],5),before[changed],after[changed]),1)
        q=provenance.get(arm,{})
        qualifies=Counter()
        if arm in graphs:
            node=graphs[arm]["vertex_node"]
            for candidate in q.get("semantic_proposals",[]):
                at=(node==candidate["node"])
                reference=truth[at]
                qualifies["qualified_wrong_points_proposed"]+=int(
                    ((reference==candidate["proposed"])&(reference!=candidate["initial"])).sum())
                qualifies["qualified_wrong_points_accepted"]+=int(
                    ((reference==candidate["proposed"])&(reference!=candidate["initial"])).sum()) if candidate["status"]=="accepted" else 0
        target=(truth>=0)&(truth<3)
        row=changes(scores[parent],scores[arm])
        edits[arm]={"changes":row,"operations":dict(Counter(op["kind"] for op in operations.get(arm,[]))),
            "semantic_confusion_by_truth":matrix.tolist(),"changed":int(changed.sum()),
            "verified_correct":int((changed&(truth==after)).sum()),"verified_incorrect":int((changed&(truth>=0)&(truth!=after)).sum()),
            "unqualified":int((changed&(truth<0)).sum()),"target_removed_as_Other":int((target&(after==4)).sum()),
            "qualified_Other_removed":int(((truth==4)&(after==4)).sum()),
            "qualified_semantic_errors_eligible":int(((truth>=0)&(truth!=before)&predictions[parent]["decoder_eligible"]).sum()),
            "correctly_preserved_semantics":int(((truth>=0)&(truth==before)&~changed).sum()),
            "edit_proposals":dict(qualifies),"operation_quality":action_quality(operations[arm],graphs[arm],ref) if arm in graphs else []}
    eligibility=[]
    for arm, predicted in predictions.items():
        absent=[]
        for item in ref["references"]:
            at=np.asarray(item["vertices"])
            if item["eligible"] and predicted["decoder_eligible"][at].sum()<.5*len(at):
                absent.append(item["identity"])
        eligibility.append((arm,absent))
    return {"anatomy":scene["anatomy"],"measured":len(scene["xyz"]),"scores":scores,
            "semantic":semantics,"edits":edits,"eligibility_impossible":dict(eligibility)}


def freeze_code():
    root=Path(__file__).parent
    names=("stage1_landmark_v12_run.py","stage1_landmark_v12_data.py","stage1_landmark_v12_refine.py",
           "stage1_landmark_v112_graph.py","stage1_landmark_v112_partition.py","stage1_landmark_v91_decoder.py",
           "stage1_landmark_v11_model.py","stage1_landmark_v8_evaluation.py")
    paths=[PROTOCOL,V112,V8,*[root/p for p in names]]
    return {str(p.resolve().relative_to(Path.cwd())):file_sha256(p) for p in paths}


def model_paths(work):
    return {k:p for k in ("JC","JH") if (p:=work/"joint"/k/"checkpoints/J1/checkpoint.pt").is_file()}


def candidates(metrics, sessions, selection):
    result={}
    for arm in ("R3","R4","R5","JH","JH-R"):
        if arm not in metrics["summary"]["overall"]:
            continue
        parent=PARENT[arm]
        checks={b:guards(metrics,sessions,arm,b,selection,need_gain=b==parent,sp_only=b=="J0" and b!=parent)
                for b in dict.fromkeys((parent,"A0","J0"))}
        result[arm]={"guards":checks,"passed":all(not x["failed"] for x in checks.values())}
    return result


def choose(metrics, options):
    def key(arm):
        a=metrics["summary"]["overall"][arm]
        return (a["strict"]["matched"],a["coverage_75"]["matched"])
    return max(options,key=key,default=None)


def archive_prediction(path, role, sid):
    if role not in ("calibration","fresh","historical"):
        return None
    p=path/"J0"/role/f"{sid}-J2.npz"
    if role!="calibration":
        manifest=sealed(path/f"{role}-predictions.json")
        check(p,manifest["cases"][sid]["J2"])
    ref=sealed(path/f"{role}.json")
    if sid not in ref["sessions"]:
        raise ValueError("Archived R0 is outside its previous measured scope")
    return npz(p)


def emit_scene(out, role, sid, predictions, operations, graphs, provenance):
    dest=out/"eval"/role/sid
    dest.mkdir(parents=True,exist_ok=True)
    hashes={arm:emit(dest/f"{arm}.npz",**{k:p[k] for k in
        ("xyz_mm","vertex_index","semantic","probability","membership","decoder_eligible")}) for arm,p in predictions.items()}
    receipt(dest/"operations.json",operations)
    receipt(dest/"proposals.json",provenance)
    for arm,graph in graphs.items():
        emit(dest/f"{arm}-graph.npz",**{k:graph[k] for k in ("node_xyz","vertex_node","node_part")})
    return hashes


def arm_report(role, sessions, previous, config):
    arms=list(next(iter(sessions.values()))["scores"])
    metrics=cohort_metrics(sessions,arms,read_json(V112)["bootstrap"])
    for arm,expected in zip(INITIAL,EXPECTED[role]):
        a=metrics["summary"]["overall"][arm]
        if (a["strict"]["matched"],a["coverage_75"]["matched"],a["strict"]["eligible"])!=expected:
            raise ValueError(f"Baseline changed in {role}: {arm}")
    return {"role":role,"sessions":sessions,"arms":arms,"metrics":metrics}


def select(data, previous, old_graph, out):
    config=read_json(PROTOCOL)
    graph_source=sealed(out/"Graph-Hard.json")
    config["target_views_used"]=graph_source["target_views_used"]
    prior=read_json(V112)
    models=arguments(old_graph,out)
    trained={k:load_joint(p,torch.device("cpu")) for k,p in model_paths(out).items()}
    sessions={}
    items=list(inputs(data,previous,"calibration"))
    graph_cache={}
    for sid,_,scene,original,root,bundle,split,_ in items:
        ref,others=score_targets(root,bundle,scene,split,"calibration"),score_other(root,bundle,scene,"calibration")
        preds,logs,graphs,audits=predict_all(original,scene,split,{},models,config,prior,"R3",
                                            archive_prediction(old_graph,"calibration",sid))
        sessions[sid]=score_case(scene,ref,others,preds,logs,graphs,audits)
        graph_cache[sid]=(ref,others)
    partial=arm_report("calibration",sessions,previous,config)
    ranking=candidates(partial["metrics"],sessions,prior["selection"])
    improved=choose(partial["metrics"],[k for k,row in ranking.items() if row["passed"]]) or "R3"
    sessions,outputs={},{}
    oracles={}
    for sid,_,scene,original,root,bundle,split,_ in items:
        ref,others=graph_cache[sid]
        preds,logs,graphs,audits=predict_all(original,scene,split,trained,models,config,prior,improved,
                                            archive_prediction(old_graph,"calibration",sid))
        sessions[sid]=score_case(scene,ref,others,preds,logs,graphs,audits)
        outputs[sid]=emit_scene(out,"calibration",sid,preds,logs,graphs,audits)
        h=preds.get("JH",original["J0"])
        g,label=graph_record(h,ref,others,scene,prior)
        out_oracles=oracle_outputs(h,g,label,split,prior["partition"],ref,others)
        pair=challenge_pairs(scene["xyz"],ref["references"])
        oracles[sid]={k:evaluate(p,ref,pair) for k,p in out_oracles.items()}
    report=arm_report("calibration",sessions,previous,config)
    receipt(out/"calibration.json",report)
    receipt(out/"calibration_oracles.json",oracles)
    rank=candidates(report["metrics"],sessions,prior["selection"])
    best=choose(report["metrics"],[k for k,row in rank.items() if row["passed"]])
    locked={"selected":best,"guard_results":rank,"JH_refinement_policy":improved,"actor_code_sha256":freeze_code(),
            "calibration_sha256":file_sha256(out/"calibration.json"),"roles_sha256":file_sha256(out/"roles.json"),
            "calibration_actor":outputs,"checkpoints":{k:file_sha256(p) for k,p in model_paths(out).items()},
            "trained_heads":{k:file_sha256(out/"heads"/f"{k}.npz") for k in ("hard","natural","semantic")},
            "Graph-Hard_sha256":file_sha256(out/"Graph-Hard.json"),"target_views_used":config["target_views_used"]}
    receipt(out/"selection.json",locked)
    print("Calibration selection",best,"JH refinement",improved,flush=True)


def locked_models(out):
    lock=sealed(out/"selection.json")
    for name,h in lock["actor_code_sha256"].items():
        check(Path(name),h)
    check(out/"calibration.json",lock["calibration_sha256"])
    check(out/"roles.json",lock["roles_sha256"])
    check(out/"Graph-Hard.json",lock["Graph-Hard_sha256"])
    for key,stamp in lock["trained_heads"].items():
        check(out/"heads"/f"{key}.npz",stamp)
    paths=model_paths(out)
    if set(paths)!=set(lock["checkpoints"]):
        raise ValueError("Joint checkpoints changed after selection")
    for k,path in paths.items():
        check(path,lock["checkpoints"][k])
    return lock,{k:load_joint(p,torch.device("cpu")) for k,p in paths.items()}


def retrospective(data,previous,old_graph,out):
    lock,trained=locked_models(out)
    config={**read_json(PROTOCOL),"target_views_used":lock["target_views_used"]}
    prior=read_json(V112)
    models=arguments(old_graph,out)
    outputs={}
    for sid,_,scene,original,root,bundle,split,_ in inputs(data,previous,"fresh"):
        if sid not in sealed(out/"roles.json")["roles"]["retrospective"]:
            raise ValueError("Unexpected retrospective anatomy")
        p,logs,g,diag=predict_all(original,scene,split,trained,models,config,prior,
                                  lock["JH_refinement_policy"],archive_prediction(old_graph,"fresh",sid))
        outputs[sid]=emit_scene(out,"retrospective",sid,p,logs,g,diag)
        print("Sealed retrospective actor",sid,flush=True)
    receipt(out/"retrospective_predictions.json",{"actors":outputs,"selection_sha256":file_sha256(out/"selection.json")})
    sealed_actor=sealed(out/"retrospective_predictions.json")
    check(out/"selection.json",sealed_actor["selection_sha256"])
    sessions={}
    for sid,_,scene,_,root,bundle,split,prior_seal in inputs(data,previous,"fresh"):
        dest=out/"eval/retrospective"/sid
        arrays={}
        for arm,h in sealed_actor["actors"][sid].items():
            p=dest/f"{arm}.npz"
            check(p,h)
            arrays[arm]=npz(p)
        ref=score_targets(root,bundle,scene,split,"fresh",prior_seal)
        others=score_other(root,bundle,scene,"fresh")
        logs=sealed(dest/"operations.json")
        diag=sealed(dest/"proposals.json")
        graphs={a:npz(dest/f"{a}-graph.npz") for a in logs}
        sessions[sid]=score_case(scene,ref,others,arrays,logs,graphs,diag)
    report=arm_report("fresh",sessions,previous,config)
    receipt(out/"retrospective.json",report)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("heads","select","retrospective"))
    for name in ("data","previous","refinement","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    torch.set_num_threads(2)
    if a.mode=="heads":
        heads(a.out)
    elif a.mode=="select":
        select(a.data,a.previous,a.refinement,a.out)
    else:
        retrospective(a.data,a.previous,a.refinement,a.out)
