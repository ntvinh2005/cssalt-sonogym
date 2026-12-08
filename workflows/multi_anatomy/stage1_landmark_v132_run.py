"""Calibrate, seal and evaluate multi-track vertebral numbering."""

import argparse
import csv
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v13_data import ARMS, BASELINE, reference_data
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v13_rules import PROTOCOL as ORIGINAL, descriptors as frozen_descriptors, label
from .stage1_landmark_v131_run import case_context, changes, cluster_score, original_case, qualified_anchor
from .stage1_landmark_v132_data import PROTOCOL, archive, archived_case, scenes
from .stage1_landmark_v132_evaluate import aggregate, compare, consensus_delta, engineering, measure, paired_targets
from .stage1_landmark_v132_rules import TRACKS, correction, descriptors, relative_paths, solve, tracks

PRIMARY = ("B0", "V13.1", "B1", "B2", "B3", "B4", "B4/best")
OPTIONS = {
    "B4/unbounded": {"constraint":False},
    "B4/ordinary": {"vote":"ordinary"},
    "B4/TP": {"family":(0,)},
    "B4/SAP": {"family":(1,)},
    "B4/TP-SAP": {"family":(0,1)},
    **{f"B4/{track}":{"single_track":track} for track in TRACKS},
}


def parameters(root):
    parent = archive(root)
    return (read_json(PROTOCOL), read_json(ORIGINAL), sealed(parent/"fitting_statistics.json"),
            sealed(root/"stage1-model-b-v13-20261207"/"fitting_statistics.json"))


def cached_solve(rows, anchor, prior, cfg, shared, method, options=None, **kwargs):
    options = dict(options or {})
    independent, cache = shared
    limited = options.pop("single_track",None)
    if limited:
        independent = {k:v if k==limited else {"positions":[]} for k,v in independent.items()}
    key = (method=="B1",options.get("family",(0,1,2)),options.get("vote","weighted"),
           options.get("constraint",True),limited)
    if key not in cache:
        gap, family, vote, constraint, _ = key
        cache[key]=relative_paths(rows,prior,cfg,method,family,vote,constraint,independent)
    return solve(rows,anchor,prior,cfg,method,**options,independent=independent,cached=cache[key],**kwargs)


def context(item, root, cfg, original, fit, prior=None, fitting=False):
    sid, _, _, actors, _ = item
    prior = fit["prior"] if prior is None else prior
    x, visits = case_context(item, original)
    archived = None if fitting else archived_case(root,sid)
    output = {}
    for arm, actor in actors.items():
        _, old, original_rows, _ = original_case(x,visits,actor,original,prior,fit["old_margin"])
        bias = fit["bias"][arm]
        current_anchor = correction(old,bias,cfg)
        rows = descriptors(original_rows,prior,cfg)
        shared = (tracks(rows,prior,cfg), {})
        if archived is not None:
            old_b1 = archived[arm]["rules"]["B1"]
            if not np.isclose(current_anchor.get("s") or 0,old_b1["anchor"].get("s") or 0):
                raise ValueError(f"V13.1 S1 edge changed for {sid}/{arm}")
            b0 = old_b1
            comparator = archived[arm]["rules"]["B3/SAP"]
        else:
            translated = {**current_anchor, "interval":None if old.get("interval") is None else
                          [v-bias["bias_mm"] for v in old["interval"]]}
            b0 = label(original_rows,translated,prior,original,"C1",fit["old_margin"])
            comparator = None
        output[arm] = {"rows":rows,"anchor":current_anchor,"shared":shared,"B0":b0,"V13.1":comparator}
    return output


def infer(data, prior, cfg, method, margin=None):
    if method in ("B0","V13.1"):
        return data[method]
    options = OPTIONS.get(method, {})
    return cached_solve(data["rows"],data["anchor"],prior,cfg,data["shared"],method.split("/")[0],
                        options,margin=margin,best_estimate=method=="B4/best")


def verify_source(out):
    source = sealed(out/"source_manifest.json")
    for path,digest in source["sha256"].items():
        check(Path(path),digest)
    return source


def annotate(item, root, cfg, original, fit, margin):
    prepared = context(item,root,cfg,original,fit)
    return {arm:{"descriptors":data["rows"],"rules":{
                key:infer(data,fit["prior"],cfg,key,margin) for key in (*PRIMARY,*OPTIONS)}}
            for arm,data in prepared.items()}


def score_case(item, original):
    ref = reference_data(item[-1])
    x,visits = case_context(item,original)
    return x,visits,ref,qualified_anchor(x,ref,original)


def check_counts(role, scores):
    totals = {arm:[0,0] for arm in ARMS}
    for anatomy in scores.values():
        for arm,row in anatomy.items():
            totals[arm][0]+=row["B0"]["conditional"]["strict"]["recovered"]
            totals[arm][1]+=row["B0"]["conditional"]["coverage_75"]["recovered"]
    if tuple(tuple(totals[arm]) for arm in ARMS)!=BASELINE[role]:
        raise ValueError(f"Frozen V8 matches changed in {role}: {totals}")


def calibration_rank(rows, baseline, cfg, key):
    gate = engineering(rows)
    a,t = aggregate(rows),aggregate(baseline)
    d = a["domains"]["target_semantic"]
    b = t["domains"]["target_semantic"]
    exact = a["structures"]["numbered_50"]
    improved = (d["correct"]>b["correct"] and exact>=t["structures"]["numbered_50"]
                and a["structures"]["numbered_75"]>=t["structures"]["numbered_75"])
    wrong = d["assigned"]-d["correct"]
    shifts = gate["rates"]["global_shift_rate"]["numerator"]
    return (gate["pass"] and (improved or key=="B0"), improved,
            d["correct"]-wrong-250*shifts, exact, d["correct"])


def candidate_methods(cfg):
    return [("B0",cfg["default_margin"])] + [(name,margin) for name in ("B1","B2","B3","B4")
                      for margin in cfg["conservative_margins"]]


def priority(rows,cfg,omitted=None):
    hold = [r for sid,r in rows.items() if sid!=omitted]
    ranks = []
    for arm in ARMS:
        base = [r[arm]["B0"] for r in hold]
        for name,margin in candidate_methods(cfg):
            key=f"{name}@{margin}"
            score=[r[arm][key] for r in hold]
            ranks.append((calibration_rank(score,base,cfg,name),arm,name,margin))
    return max(ranks)


def freeze_file_hashes():
    here = Path(__file__).parent
    paths = [PROTOCOL, ORIGINAL]
    paths += [here/f"stage1_landmark_v132_{name}.py" for name in ("data","rules","evaluate","run")]
    return {str(path):file_sha256(path) for path in paths}


def select(root,out):
    verify_source(out)
    cfg,original,fit,_ = parameters(root)
    scores={}
    for item in scenes(root,"calibration"):
        _,_,ref,ref_anchor = score_case(item,original)
        data = context(item,root,cfg,original,fit)
        rules={}
        for arm,current in data.items():
            actor = item[3][arm]
            base = cluster_score(actor,ref)
            arm_scores = {"B0":measure(actor,current["B0"],ref,base,ref_anchor),
                           "V13.1":measure(actor,current["V13.1"],ref,base,ref_anchor)}
            for name,margin in candidate_methods(cfg):
                result = infer(current,fit["prior"],cfg,name,margin)
                arm_scores[f"{name}@{margin}"]=measure(actor,result,ref,base,ref_anchor)
            rules[arm]=arm_scores
        scores[item[0]]=rules
        print("Calibration",item[0],flush=True)
    check_counts("calibration",scores)
    rank,arm,method,margin=priority(scores,cfg)
    sensitivity={}
    for sid in scores:
        _,a,m,v=priority(scores,cfg,sid)
        sensitivity[sid]={"arm":a,"method":m,"margin":v,
                          "held_score":scores[sid][a][f"{m}@{v}"]}
    receipt(out/"calibration.json",{"cases":scores,"leave_one_calibration_anatomy_out":sensitivity,
                                  "ranking":rank})
    inputs = ("source_manifest","calibration","observability_fitting")
    sealed(out/"observability_fitting.json")
    lock={"arm":arm,"method":method,"margin":margin,"family":"",
          "code":freeze_file_hashes(),"inputs":{k:file_sha256(out/f"{k}.json") for k in inputs},
          "selection":"Target guards then within-arm strict and 75% preservation with more correct target points, then correct minus wrong minus 250 per informative shift.",
          "targets":cfg["targets"]}
    receipt(out/"selection.json",lock)
    print("Selected V13.2",arm,method,margin,flush=True)


def frozen(root,out):
    lock=sealed(out/"selection.json")

    code = dict(lock["code"])
    repair_path = out/"evaluator_repair.json"
    if repair_path.is_file():
        repair = sealed(repair_path)
        check(out/"selection.json",repair["parent_selection_sha256"])
        check(out/"actor_freeze.json",repair["actor_freeze_sha256"])
        repaired = str(Path(__file__).resolve())
        if repair["path"] != repaired or repair["before"] != code[repaired]:
            raise ValueError("Evaluator repair lineage differs from the original frozen code")
        code[repaired] = repair["after"]
    for p,d in code.items():
        check(Path(p),d)
    for k,d in lock["inputs"].items():
        check(out/f"{k}.json",d)
    return lock,parameters(root)


def seal_actors(root,out):
    lock,(cfg,original,fit,_) = frozen(root,out)
    hashes={}
    for role in ("calibration","retrospective"):
        for item in scenes(root,role):
            sid=item[0]
            path=out/"actor"/f"{sid}.json"
            receipt(path, annotate(item,root,cfg,original,fit,lock["margin"]))
            hashes[sid]=file_sha256(path)
            print("Actor sealed",role,sid,flush=True)
    receipt(out/"actor_freeze.json",{"actors":hashes,"selection_sha256":file_sha256(out/"selection.json")})


def start_oracle(x,ref,prior):
    for level in range(5,0,-1):
        observed=[r for r in ref["references"] if r["eligible"] and int(r["identity"][1])==level]
        if observed:
            center=float(np.median([np.median(x[r["vertices"],0])-prior["offset"][r["part"]] for r in observed]))
            return center,level
    return None


def relative_oracle(rows,actor,ref):
    groups={}
    expected=ref["owner"]
    target=ref["lumbar"] & np.isin(ref["part"],(0,1,2))
    for row in rows:
        ids=np.flatnonzero((actor["membership"]==row["id"]) & target)
        counts=np.bincount(expected[ids],minlength=6)
        if len(ids)>=3 and counts.max()>=.85*len(ids):
            groups.setdefault(int(counts.argmax()),[]).append(row)
    nodes=[]
    for group in groups.values():
        center=float(np.median([r["s_common"] for r in group]))
        families=sorted({r["part"] for r in group})
        names=sorted({r["track"] for r in group if r["track"]})
        nodes.append({"center":center,"members":[r["id"] for r in group],"tracks":names,
                      "families":families,"missing_tracks":[t for t in TRACKS if t not in names],
                      "duplicate_ids":[],"suppression":[],"support":1.,"quality":1.,
                      "reward":2.5,"bilateral":len(names)>len(families)})
    return sorted(nodes,key=lambda r:r["center"])


def perfect_levels(initial,actor,ref):
    target = ref["lumbar"] & np.isin(ref["part"],(0,1,2))
    result = []
    for row in initial["clusters"]:
        v = ref["owner"][target & (actor["membership"]==row["id"])]
        label_level = int(np.bincount(v).argmax()) if len(v) else None
        result.append({**row,"level":label_level,
                       "reason":"offline majority qualified target level" if label_level is not None
                                else "no qualified target evidence for the offline majority",
                       "reason_code":"assigned" if label_level is not None else "insufficient_evidence"})
    return {**initial,"clusters":result,"first_level":None}


def oracles(x,visits,actor,data,ref,reference,original,prior,cfg,margin):
    raw=data["rules"]["B4"]
    anchor=raw["anchor"]
    correct={**reference,"source":"reference edge","uncertainty_mm":0.}
    rows=data["descriptors"]
    truth=ref["truth"]
    qualified=truth>=0
    sem=actor["semantic"].copy()
    sem[qualified]=ref["part"][qualified]
    pp=actor["probability"].copy()
    pp[qualified]=0
    pp[np.flatnonzero(qualified),sem[qualified]]=1
    clean={**actor,"semantic":sem,"probability":pp,"membership":np.where(qualified,truth,-1)}
    clean_rows=descriptors(frozen_descriptors(x,sem,pp,clean["membership"],visits,anchor,original),prior,cfg)
    start=start_oracle(x,ref,prior)
    variants={
        "A":(actor,solve(rows,correct,prior,cfg,"B4",margin=margin)),
        "Start":(actor,solve(rows,anchor,prior,cfg,"B4",margin=margin,start=start)),
        "C":(clean,solve(clean_rows,anchor,prior,cfg,"B4",margin=margin)),
        "AC":(clean,solve(clean_rows,correct,prior,cfg,"B4",margin=margin)),
        "Relative":(actor,solve(rows,anchor,prior,cfg,"B4",margin=margin,oracle_positions=relative_oracle(rows,actor,ref))),
        "Perfect":(actor,perfect_levels(raw,actor,ref)),
    }
    return {name:{"numbering":result,"score":measure(cloud,result,ref,cluster_score(cloud,ref),reference),
                  "reference_membership":cloud is clean} for name,(cloud,result) in variants.items()}


def write_csv(out,cases):
    path=out/"levels_per_anatomy.csv"
    with path.open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(("cohort","anatomy","arm","method","target_correct","target_assigned",
                    "target_qualified","owner_correct","owner_qualified","strict","high_coverage","structures",
                    "L5","systematic_shift"))
        for role,by_id in cases.items():
            for sid,by_arm in by_id.items():
                for arm,by_rule in by_arm.items():
                    for method,r in by_rule.items():
                        target=r["domains"]["target_semantic"]
                        owner=r["domains"]["owner"]
                        w.writerow([role,sid,arm,method,target["correct"],target["assigned"],target["qualified"],
                                    owner["correct"],owner["qualified"],r["numbered_50"],r["numbered_75"],
                                    r["eligible_instances"],r["L5_first_correct"],r["systematic_shift"]])


def evaluate(root,out):
    lock,(cfg,original,fit,_)=frozen(root,out)
    hashes=sealed(out/"actor_freeze.json")
    check(out/"selection.json",hashes["selection_sha256"])
    cases, comparisons, oracle_rows = {}, {}, {}
    for role in ("calibration","retrospective"):
        cases[role]={}
        for item in scenes(root,role):
            sid=item[0]
            path=out/"actor"/f"{sid}.json"
            check(path,hashes["actors"][sid])
            data=sealed(path)
            x,visits,ref,reference=score_case(item,original)
            scores, transition, diagnostic = {}, {}, {}
            for arm,row in data.items():
                actor=item[3][arm]
                base=cluster_score(actor,ref)
                methods=row["rules"]
                scores[arm]={m:measure(actor,r,ref,base,reference) for m,r in methods.items()}
                s=scores[arm]
                pairs=(("B0","B4"),("B1","B2"),("B2","B3"),("B3","B4"),("B4","B4/best"),
                       ("B4/unbounded","B4"),("B4/ordinary","B4"))
                transition[arm]={f"{a}->{b}":compare(actor,methods[a],methods[b],ref,base) for a,b in pairs}
                transition[arm]["consensus_effect"]=consensus_delta(s["B4"],s["B1"],[s[f"B4/{t}"] for t in TRACKS])
                diagnostic[arm]=oracles(x,visits,actor,row,ref,reference,original,fit["prior"],cfg,lock["margin"])
            cases[role][sid]=scores
            comparisons[sid]=transition
            oracle_rows[sid]=diagnostic
            print("Evaluated",role,sid,flush=True)
        check_counts(role,cases[role])
    summary={}
    for role,by_id in cases.items():
        summary[role]={arm:{m:aggregate([r[arm][m] for r in by_id.values()])
                  for m in next(iter(by_id.values()))[arm]} for arm in ARMS}
    retro=summary["retrospective"]
    expected=retro["JH"]["B0"]
    d=expected["domains"]["target_semantic"]
    if (d["correct"],d["assigned"],d["qualified"],expected["structures"]["numbered_50"],
        expected["structures"]["numbered_75"])!=(9656,10659,14083,155,150):
        raise ValueError("V13.1 anchor-correction benchmark did not reproduce")
    held=cases["retrospective"]
    pairs={}
    for arm in ARMS:
        for m in ("B1","B2","B3","B4","B4/best",lock["method"]):
            pairs[f"{arm}/{m} minus B0"]=paired_targets(
                {sid:r[arm][m] for sid,r in held.items()},{sid:r[arm]["B0"] for sid,r in held.items()},
                **cfg["bootstrap"])
    oracle_summary={arm:{key:aggregate([oracle_rows[sid][arm][key]["score"] for sid in held])
                   for key in oracle_rows[next(iter(held))][arm]} for arm in ARMS}
    receipt(out/"retrospective.json",{"cases":cases,"summary":summary,"transitions":comparisons,
                                      "paired":pairs,"oracles":oracle_summary})
    receipt(out/"evaluator_oracles.json",oracle_rows)
    write_csv(out,cases)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("select","seal_actors","evaluate"))
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    globals()[args.phase](args.root,args.out)
