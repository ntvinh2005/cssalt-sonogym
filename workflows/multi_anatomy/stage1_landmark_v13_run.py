"""Select and freeze V13 rules before scoring the retrospective cohort."""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v9_evaluate import score_prediction
from .stage1_landmark_v9_review import load_geometry
from .stage1_landmark_v13_data import ARMS, reference_data, scenes, source
from .stage1_landmark_v13_evaluate import complement, maps, oracle_results, robustness, score
from .stage1_landmark_v13_rules import PROTOCOL, descriptors, label, positions, sacral_support


def assemble(args, cfg, prior, margin):
    sid,row,scene,actors,_=args
    x=positions(scene["xyz"],cfg)
    _,visits=load_geometry(row)
    result = {}
    for arm,actor in actors.items():
        p=actor["probability"].copy()
        p[actor["semantic"]==4]=0.
        anchor=sacral_support(x,p,cfg)
        naive=sacral_support(x,p,cfg,naive=True)
        rows=descriptors(x,actor["semantic"],actor["probability"],actor["membership"],visits,anchor,cfg)
        alternatives={}
        for rule in cfg["rules"]:
            alternatives[rule]=label(rows,naive if rule=="C0" else anchor,prior,cfg,rule,margin)
        result[arm]={"descriptors":rows,"rules":alternatives}
    return result


def measure(item, actor_results, cfg):
    _,_,scene,actors,refs=item
    ref=reference_data(refs)
    x=positions(scene["xyz"],cfg)
    p=np.zeros_like(next(iter(actors.values()))["probability"])
    p[ref["sacrum"],3]=1
    edge=sacral_support(x,p,cfg)
    by_arm={}
    for arm,at in actor_results.items():
        actor=actors[arm]
        base=score_prediction(actor["membership"],actor["semantic"],ref["truth"],ref["references"])
        rows={}
        unmodified=maps(actor,at["rules"]["C0"])[0]
        correct_before=ref["lumbar"]&(unmodified==ref["owner"])
        for rule,result in at["rules"].items():
            row=score(actor,result,ref,base)
            anch=result["anchor"]
            if anch.get("s") is not None and edge["valid"]:
                row["anchor_edge_error_mm"]=float(anch["s"]-edge["s"])
            else:
                row["anchor_edge_error_mm"]=None
            row["anchor_qualified_sacrum_points"]=int(ref["sacrum"][anch["vertices"]].sum())
            row["anchor_support_points"]=len(anch["vertices"])
            family={"C1":"TP","C2":"SAP","C3":"TP","C4":"TP","C0":"TP"}[rule]
            row["chain_positions"]=len(result["chains"][family]["positions"])
            row["aligned_positions"]=len(result["cross_chain_pairs"])
            changed=maps(actor,result)[0]
            row["naive_correct_points"]=int(correct_before.sum())
            row["naive_correct_preserved"]=int((correct_before&(changed==ref["owner"])).sum())
            rows[rule]=row
        by_arm[arm]=rows
    return by_arm


def ratio(k,n):
    return k/n if n else 0.


def summary(cases,cfg,train=False):
    arms = ("A0","J0") if train else ARMS
    result={}
    for arm,rule in product(arms,cfg["rules"]):
        rows=[x[arm][rule] for x in cases.values()]
        correct,assigned,qualified=[sum(r["owner"][k] for r in rows) for k in ("correct","assigned","qualified")]
        row={"correct":correct,"assigned":assigned,"qualified":qualified,
             "total_accuracy":ratio(correct,qualified),"assigned_accuracy":ratio(correct,assigned),
             "coverage":ratio(assigned,qualified),
             "anatomy_macro":float(np.mean([ratio(r["owner"]["correct"],r["owner"]["qualified"]) for r in rows])),
             "per_level":{l:{k:sum(r["levels"][l][k] for r in rows)
                         for k in ("qualified","assigned","correct","unknown","off_by_one","off_by_more")} for l in map(str,range(1,6))},
             "per_part":{part:{k:sum(r["parts"][part][k] for r in rows) for k in ("qualified","numbered_50","numbered_75")}
                         for part in ("TP","SAP","SP")}}
        for k in ("numbered_50","numbered_75","eligible_instances","matched_before_numbering","exact_observed_chain",
                  "five_observed","L5_first_correct","L5_recovered","anchor_valid","duplicate_hypotheses","part_level_points",
                  "joint_denominator","part_instance_level_points","geometric_side_assigned","geometric_side_correct",
                  "naive_correct_points","naive_correct_preserved"):
            row[k]=sum(r[k] for r in rows)
        for k in ("unknown","off_by_one","off_by_more"):
            row[k]=sum(r["owner"][k] for r in rows)
        if sum(x["correct"] for x in row["per_level"].values())!=correct:
            raise ValueError("Point denominators differ by level")
        for k,p in (("numbered_50","numbered_50"),("numbered_75","numbered_75"),("eligible_instances","qualified")):
            if sum(x[p] for x in row["per_part"].values())!=row[k]:
                raise ValueError("Instance denominators differ by part")
        row["systematic_shift_anatomies"]=sum(bool(r["systematic_shift"]) for r in rows)
        row["anchor_error_scored"]=sum(r["anchor_edge_error_mm"] is not None for r in rows)
        row["anchor_error_within_tolerance"]=sum(r["anchor_edge_error_mm"] is not None and
            abs(r["anchor_edge_error_mm"])<=cfg["anchor_edge_tolerance_mm"] for r in rows)
        row["anatomies"]=len(rows)
        result[f"{arm}/{rule}"]=row
    return result


def gates(row,cfg):
    return {"assigned_accuracy":row["assigned_accuracy"]>=cfg["absolute_assigned_accuracy_target"],
            "total_accuracy":row["total_accuracy"]>=cfg["absolute_total_accuracy_target"],
            "L5":ratio(row["L5_first_correct"],row["five_observed"])>=cfg["l5_accuracy_target"],
            "global_shift":ratio(row["systematic_shift_anatomies"],row["anatomies"])<=cfg["maximum_global_shift_rate"]}


def freeze_files():
    targets=[PROTOCOL]
    targets.extend(Path(__file__).with_name(f"stage1_landmark_v13_{name}.py") for name in ("data","rules","evaluate","run"))
    return {str(path):file_sha256(path) for path in targets}


def select(root,out):
    cfg=read_json(PROTOCOL)
    prior=sealed(out/"fitting_statistics.json")["prior"]
    source_manifest=sealed(out/"source_manifest.json")
    for path,digest in source_manifest["source_sha256"].items():
        check(Path(path),digest)
    check(PROTOCOL,source_manifest["protocol_sha256"])
    calibration=list(scenes(root,"calibration"))
    scores={}
    for margin in cfg["calibration_margins"]:
        cases={item[0]:measure(item,assemble(item,cfg,prior,margin),cfg) for item in calibration}
        scores[str(margin)]={"records":cases,"summary":summary(cases,cfg)}
    candidates=[]
    for margin in cfg["calibration_margins"]:
        for name,row in scores[str(margin)]["summary"].items():
            arm,rule=name.split("/")
            if rule=="C0":
                continue
            passing=all(gates(row,cfg).values())
            rank=(passing,row["correct"],-row["systematic_shift_anatomies"],row["numbered_50"],row["assigned_accuracy"],margin)
            candidates.append((rank,margin,arm,rule))
    _,margin,arm,rule=max(candidates)
    receipt(out/"calibration.json",scores)
    decision={"margin":margin,"arm":arm,"rule":rule,"guards":gates(scores[str(margin)]["summary"][f"{arm}/{rule}"],cfg),
              "calibration_sha256":file_sha256(out/"calibration.json"),"fitting_sha256":file_sha256(out/"fitting_statistics.json"),
              "source_sha256":file_sha256(out/"source_manifest.json"),"frozen_code":freeze_files()}
    receipt(out/"selection.json",decision)
    print("Locked V13 preference",decision["arm"],decision["rule"],decision["margin"],decision["guards"],flush=True)


def sealed_configuration(out):
    lock=sealed(out/"selection.json")
    for key,name in (("calibration_sha256","calibration.json"),("fitting_sha256","fitting_statistics.json"),
                     ("source_sha256","source_manifest.json")):
        check(out/name,lock[key])
    for path,digest in lock["frozen_code"].items():
        check(Path(path),digest)
    return read_json(PROTOCOL),sealed(out/"fitting_statistics.json")["prior"],lock


def diagnose(root,out):
    cfg,prior,lock=sealed_configuration(out)
    margin, rule=lock["margin"],lock["rule"]
    fit_results={}
    results={}
    for mode in ("fitting","calibration"):
        results[mode]={}
        for item in scenes(root,mode):
            sid,row,scene,actors,_=item
            x=positions(scene["xyz"],cfg)
            cached=assemble(item,cfg,prior,margin)
            if mode=="fitting":
                fit_results[sid]=measure(item,cached,cfg)
            results[mode][sid]={arm:robustness(data["descriptors"],data["rules"][rule]["anchor"],
                                    prior,cfg,rule,margin,x,actors[arm]) for arm,data in cached.items()}
    receipt(out/"fitting_diagnostics.json",{"cases":fit_results,"summary":summary(fit_results,cfg,train=True)})
    receipt(out/"robustness.json",results)
    print("Finished fitting and calibration perturbations",flush=True)


def intervals(cases,cfg,lock):
    n=len(cases)
    rng=np.random.default_rng(cfg["bootstrap"]["seed"])
    idx=rng.integers(0,n,(cfg["bootstrap"]["draws"],n))
    keys=[(a,r) for a in ARMS for r in cfg["rules"]]
    arr={f"{a}/{r}":np.array([ratio(row[a][r]["owner"]["correct"],row[a][r]["owner"]["qualified"])
                             for row in cases.values()]) for a,r in keys}
    comparators={f"{a}/C{k}-C{j}":(f"{a}/C{k}",f"{a}/C{j}") for a in ARMS for k,j in ((1,0),(2,0),(3,1),(3,2),(4,3))}
    comparators.update({f"{a}-{b}/{r}":(f"{a}/{r}",f"{b}/{r}") for a,b in (("J0","A0"),("JH","J0"),("R2","J0"))
                        for r in (lock["rule"],)})
    result={}
    for name,(a,b) in comparators.items():
        delta=arr[a]-arr[b]
        result[name]={"anatomy_macro_difference":float(delta.mean()),"paired_95_interval":np.quantile(delta[idx].mean(axis=1),[.025,.975])}
    return result


def evaluate(root,out):
    cfg,prior,lock=sealed_configuration(out)
    actors_dir=out/"actor"
    actors_dir.mkdir(exist_ok=True)
    stamps={}
    for role in ("calibration","retrospective"):
        for item in scenes(root,role):
            sid=item[0]
            path=actors_dir/f"{sid}.json"
            receipt(path,assemble(item,cfg,prior,lock["margin"]))
            stamps[sid]=file_sha256(path)
    receipt(out/"actor_freeze.json",{"selection_sha256":file_sha256(out/"selection.json"),"actors":stamps})
    permission=sealed(out/"actor_freeze.json")
    cases,calibration,oracles={}, {}, {}
    for role in ("calibration","retrospective"):
        destination=calibration if role=="calibration" else cases
        for item in scenes(root,role):
            sid,row,scene,clustering,args=item
            path=actors_dir/f"{sid}.json"
            check(path,permission["actors"][sid])
            predictions=sealed(path)
            # Restore the array used to index measured vertices.
            for arm in predictions.values():
                for value in arm["rules"].values():
                    value["anchor"]["vertices"]=np.asarray(value["anchor"]["vertices"],int)
            destination[sid]=measure(item,predictions,cfg)
            ref=reference_data(args)
            x=positions(scene["xyz"],cfg)
            _,visits=load_geometry(row)
            oracles[sid]={a:oracle_results(x,actor,visits,ref,cfg,prior,lock["margin"],lock["rule"])
                          for a,actor in clustering.items()}
            print("Scored",role,sid,flush=True)
    results={"cases":cases,"summary":summary(cases,cfg),"calibration_cases":calibration,
             "intervals":intervals(cases,cfg,lock),
             "complementarity":{sid:{a:complement(rows) for a,rows in by_arm.items()} for sid,by_arm in cases.items()}}
    receipt(out/"retrospective.json",results)
    receipt(out/"evaluator_oracles.json",oracles)
    with (out/"levels_per_anatomy.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(("anatomy","cluster_input","rule","correct_owner","assigned_owner","qualified_owner","numbered_50","numbered_75","eligible_instances"))
        for sid,case in cases.items():
            for arm,rows in case.items():
                for rule,row in rows.items():
                    w.writerow((sid,arm,rule,row["owner"]["correct"],row["owner"]["assigned"],row["owner"]["qualified"],
                                 row["numbered_50"],row["numbered_75"],row["eligible_instances"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("select","diagnose","evaluate"))
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    {"select":select,"diagnose":diagnose,"evaluate":evaluate}[args.mode](args.root,args.out)
