"""Evaluator compartment for V27 feasibility, evidence and locked end-to-end scoring."""

import argparse
from collections import defaultdict
from itertools import combinations
from math import ceil
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v13_evaluate import maps, point_counts
from .stage1_landmark_v131_run import qualified_anchor
from .stage1_landmark_v138_run import config
from .stage1_landmark_v142 import labels_of
from .stage1_landmark_v151 import load_stage
from .stage1_landmark_v162_reproduce import FIT_STAGES
from .stage1_landmark_v163_reproduce import archived
from .stage1_landmark_v164_actor import point_labels, point_signature
from .stage1_landmark_v17_data import measured
from .stage1_landmark_v18 import PROTOCOL as V18
from .stage1_landmark_v18_evaluate import counts_for, fixed_correct, ideal_grouping, measure, reference_counts, relative_metrics
from .stage1_landmark_v19_evaluate import boot, write_csv
from .stage1_landmark_v25 import scene_coordinates, track_config
from .stage1_landmark_v26 import phase_cases, same_a2, targets, upstream
from .stage1_landmark_v27 import PRIMARY, PROTOCOL, load_scene
from .stage1_landmark_v27_solver import precedence, structural_ceiling


def native_success(correct, den):
    return 10*correct > 9*den


def reference(root,v17,plan,fold,sid,phase,pred):
    p = v17/"evaluation"/f"{sid}.npz"
    check(p,sealed(p.with_suffix(".json"))["reference_sha256"])
    if phase=="held":
        a = npz(p)
        arm = sealed(v17/"fitting"/f"{fold}.json")["selected"]
        owner,part = (a[f"{arm}_reference_{key}"] for key in ("level","part"))
        index = a[f"{arm}_fixed_index"]
        np.testing.assert_array_equal(pred["vertex_index"],a[f"{arm}_vertex_index"])
    else:
        with np.load(p,allow_pickle=False) as f:
            a = {k:f[k] for k in ("xyz","owner","part","side")}
        cloud,_,fused,_ = same_a2(root,v17,plan,fold,sid,phase)
        target,_ = targets(v17,fold,sid,"D1",cloud)
        owner,part = target["owner"],target["part"]
        dist, ix = cKDTree(fused["xyz_mm"]).query(a["xyz"])
        index = np.where(dist<=2.,ix,-1)
    return owner,part,(owner>0)&np.isin(part,(0,1,2)),a,index


def parameter_prior(root, fold, cohort):
    setup = load_stage(root,fold if fold!="final" else cohort)[4]
    return setup, setup["prior"]["prior"]["spacing"]


def baseline_case(root,out,plan,model,fold,sid,cfg):
    v17,_ = upstream(root)
    d, card, pred = load_scene(out,plan,"held",model,fold,sid)
    owner,part,q,a,index = reference(root,v17,plan,fold,sid,"held",pred)
    counts = reference_counts(pred["membership"],owner,q)
    nodes = {r["id"]: r for r in card["nodes"]}
    setup,spacing = parameter_prior(root,fold,card["cohort"])
    v18 = read_json(V18)
    solver = sealed(root/"stage1-model-b-v16-0-20261210"/"protocol.json")
    edges = [tuple(e) for e in card["edges"]]
    known, ideal, owners, old_rejected = ideal_grouping(
        nodes,edges,counts,card["anchors"],setup["prior"],config()[2]["absolute_anchor_limit"],v18)
    order = precedence(nodes,spacing,cfg)
    best, certificate = structural_ceiling(nodes,counts,order,cfg["oracle_seconds"])
    scores = {c["identity"]:counts_for(counts,{int(i):v for i,v in c["completed"].items()})
              for c in card["inventory"]}
    actual = int((q&(owner==pred["level"])).sum())
    cluster = sum(int(c.max()) for c in counts.values())
    best_score = max(scores.values())
    fixed = fixed_correct(pred,a,index,pred["level"])
    full,lumbar = int(fixed.sum()),int((fixed&(a["part"]<3)).sum())
    if model==PRIMARY:
        old_path = out.parent/"sonogym-v25-1"/"evaluator"/f"{sid}.json"
        old = sealed(old_path)["scores"]["D1"]
    else:
        old_v26 = sealed(out.parent/"sonogym-v26"/"held"/"evaluator"/fold/f"{sid}.json")
        old = old_v26["scores"][model]["S1"]
    got = (actual,cluster,best_score,full,lumbar,int(q.sum()))
    expected = tuple(old[k] for k in ("native","oracle","candidate_oracle","full","lumbar","native_den"))
    if got!=expected:
        raise ValueError(f"{model} {sid} archived baseline changed: {got} != {expected}")
    anchor = card["numbering"]["anchor"]
    chosen = card["inventory"][card["selected_id"]]
    if chosen["identity"]!=card["selected_id"]:
        raise ValueError("Unexpected sealed candidate index")
    receipt(out/"baseline"/model/fold/f"{sid}.json",
       {"model":model,"sid":sid,"fold":fold,"cohort":card["cohort"],"native_den":int(q.sum()),
        "G0_native":actual,"cluster":cluster,"G0_candidate":best_score,"G0_full":full,"G0_lumbar":lumbar,
        "ideal_measured_anchor":counts_for(counts,known),"ideal_absolute":counts_for(counts,ideal),
        "structural_ceiling":counts_for(counts,best),"certificate":certificate,
        "legacy_ideal_rejected_nodes":old_rejected,"solver_anchor_margin":solver["anchor_margin"],
        "candidates":[{"id":c["identity"],"utility":scores[c["identity"]],"score":c.get("score"),
                       "rank":c.get("rank"),"provenance":c["provenance"]} for c in card["inventory"]],
        "anchor_options":[a for a in card["anchors"]],"selected_anchor":anchor,"selected":card["selected_id"],
        "selected_rank":chosen.get("rank"),"fallback":card["p2"][str(card["selected_id"])],
        "graph_nodes":len(nodes),"graph_edges":len(edges),"unresolved_nodes":len(nodes)-len(chosen["completed"]),
        "shift":point_counts(owner,pred["level"],q)["signed_errors"],
        **relative_metrics(labels_of(card["numbering"]),owners,edges,counts,v18)})
    print("exact sealed baseline",model,sid,got,flush=True)


def prepare(root,out):
    v17,plan = upstream(root)
    v26 = out.parent/"sonogym-v26"
    inherited = sealed(v26/"lineage.json")
    check(v17/"plan.json",inherited["v17_plan_sha256"])
    cfg = read_json(PROTOCOL)
    fitting = []
    for fold,sid in phase_cases(plan,"reassess"):
        f = inherited["checkpoints"][fold]
        if sid not in f["models"]["JLong"]["clean_inner"] or sid in f["models"]["E4"]["direct"]:
            continue
        a = sealed(v26/"reassess"/"evaluator"/fold/f"{sid}.json")
        fitting.append({"sid":sid,"fold":fold,"source":file_sha256(v26/"reassess"/"evaluator"/fold/f"{sid}.json"),
                        **{m:{k:a["scores"][m]["S1"][k] for k in ("oracle","candidate_oracle","native","native_den")}
                           for m in cfg["capacity_controls"]}})
    if not fitting:
        raise ValueError("No matched fitting-side capacity controls")
    by_id = defaultdict(list)
    for row in fitting:
        by_id[row["sid"]].append(row)
    distinct = {m:float(np.mean([np.mean([r[m]["oracle"]/r[m]["native_den"] for r in rows])
                                 for rows in by_id.values()])) for m in cfg["capacity_controls"]}
    control = max(distinct,key=lambda m:(distinct[m],m))
    lineage = {}
    for fold in (*FIT_STAGES,"calibration","retrospective"):
        phase = fold if fold in FIT_STAGES else "final"
        models = inherited["checkpoints"][phase]
        directory,_ = archived(root,fold)
        relation = sealed(directory/"fitting.json")
        setup = load_stage(root,fold)[4]
        held = set(relation["held"])
        s2 = set(setup["fit"])
        if held & (s2 | set(relation["fit"])):
            raise ValueError("Observed overlap in relation or S2 direct fitting")
        lineage[fold] = {"held":sorted(held),"A2":models["a2"],"V17_selected":models["selected"],
                         "Model_B":models["models"],"relation_fit":relation["fit"],
                         "relation_sha256":file_sha256(directory/"fitting.json"),
                         "S2_fit":sorted(s2),"S2_source":relation["source_numbering_configuration"],
                         "archived_JLong_in_relation_input_dependencies":inherited["archived_b"]["dependencies"],
                         "archive_Model_A_training":inherited["archived_a"],
                         "landmark_route":fold if fold in FIT_STAGES else None}
    receipt(out/"capacity.json",{"selected":control,"distinct_anatomies":len(by_id),"fitting_rows":fitting,
            "macro_cluster":distinct,"diagnostic_exposure":True})
    receipt(out/"lineage.json",lineage)
    paths = [PROTOCOL,*Path(__file__).parent.glob("stage1_landmark_v27*.py"),
             Path("workflows/multi_anatomy/stage1_landmark_v160_graph.py")]
    receipt(out/"protocol_lock.json",{"files":{str(p):file_sha256(p) for p in paths},
                                     "capacity":file_sha256(out/"capacity.json")})
    print("Capacity control locked",control,distinct,"on",len(by_id),"distinct fitting anatomies",flush=True)


def pair_rows(card, scores, masses, edges, cfg, native_den):
    items = {c["identity"]:c for c in card["inventory"]}
    evidence = card["evidence"]
    for a,b in combinations(items,2):
        hi,lo = sorted((a,b),key=lambda i:(-scores[i],i))
        if (scores[hi]-scores[lo])/native_den < cfg["pair_min_utility_gap"]:
            continue
        x,y = items[hi],items[lo]
        h,l = ({int(i):v for i,v in c["completed"].items()} for c in (x,y))
        weighted = lambda ids:sum(masses.get(i,0) for i in ids)
        common = h.keys()&l.keys()
        fraction = weighted(common)/max(1,weighted(h.keys()|l.keys()))
        offsets = {h[i]-l[i] for i in common}
        observed = [(i,j) for i,j in edges if i in common and j in common]
        different = any(h[j]-h[i]!=l[j]-l[i] for i,j in observed)
        features = {"S2":None if x.get("score") is None or y.get("score") is None else x["score"]-y["score"]}
        for key in ("relative","cross_track","support","reliable_support","sacrum","landmark"):
            s,t = (evidence[str(i)][key] for i in (hi,lo))
            features[key] = s-t if s is not None and t is not None else None
        yield {"hi":hi,"lo":lo,"hi_utility":scores[hi],"lo_utility":scores[lo],
               "matched":fraction>=cfg["matched_support"],"common_fraction":fraction,"group_disagreement":different,
               "translation":len(offsets)==1 and offsets!={0},"support_disagreement":h.keys()!=l.keys(),
               "severe":5*scores[lo]<native_den and native_success(scores[hi],native_den),
               "threshold_pair":native_success(scores[hi],native_den) and not native_success(scores[lo],native_den),
               "preference":features}


def score(root,out,plan,phase,model,fold,sid,cfg):
    v17,_ = upstream(root)
    actor_path = out/phase/"actor"/model/fold/f"{sid}.json"
    card = sealed(actor_path)
    d,old,pred = load_scene(out,plan,phase,model,fold,sid)
    check(d/"actor.json",card["source_sha256"])
    owner,part,q,archive,index = reference(root,v17,plan,fold,sid,phase,pred)
    den = int(q.sum())
    counts = reference_counts(pred["membership"],owner,q)
    edges = [tuple(e) for e in old["edges"]]
    scores = {}
    for c in card["inventory"]:
        label = {int(i):v for i,v in c["completed"].items()}
        signature = point_signature(pred["vertex_index"],point_labels(pred["membership"],label))
        if signature!=c["point_sha256"]:
            raise ValueError("Sealed candidate point signature changed")
        scores[c["identity"]] = counts_for(counts,label)
    n_old = card["original_count"]
    original = max(v for i,v in scores.items() if i<n_old)
    first = set(t["candidate"] for t in card["solver"]
                if t["trial"]<cfg["initial_attempts"] and "candidate" in t)
    capacity = max(scores.values())
    masses = {r["id"]:r["point_count"] for r in old["nodes"]}
    pairs = list(pair_rows(card,scores,masses,edges,cfg,den))
    v18 = read_json(V18)
    owners = {i:int(c.argmax()) for i,c in counts.items() if c.sum()>=v18["minimum_qualified_cluster_vertices"]
              and c.max()>=c.sum()*v18["minimum_cluster_owner_purity"]}
    luminosity = archive["part"]<3
    base = fixed_correct(pred,archive,index,pred["level"])
    matched = index>=0
    g = {"G0":card["G0"],"G1":card["G1"] or card["G0"]}

    raw,_,_ = measured(Path(old["reconstruction_dir"]))
    cfg13 = track_config(root)[2]
    x,_ = scene_coordinates(pred,raw,cfg13)
    truth_anchor = qualified_anchor(x,{"sacrum":part==3},cfg13)
    ref_edge = truth_anchor["s"] if truth_anchor["valid"] else None
    for arm, val in g.items():
        levels,_,side,_ = maps(pred,val["numbering"])
        fixed = fixed_correct({**pred,"side":side},archive,index,levels)
        measured_native = int((q&(levels==owner)).sum())
        if measured_native!=scores[val["id"]]:
            raise ValueError("Emitted map differs from complete candidate")
        anchor = val["numbering"]["anchor"]
        edge = anchor["s"] if anchor["valid"] else None
        end = {"fixed_full_den":len(base),"fixed_lumbar_den":int(luminosity.sum()),"native":measured_native,
               "top_native":scores[val["top"]],"selected_anchor":edge,
               "selected_anchor_error":abs(edge-ref_edge) if edge is not None and ref_edge is not None else None,
               "assigned":int((q&(levels>0)).sum()),
               "level_shift":point_counts(owner,levels,q)["signed_errors"]}
        if phase=="held":
            sealed_v251 = sealed(out.parent/"sonogym-v25-1"/"evaluator"/f"{sid}.json")
            path = out.parent/"sonogym-v25-1"/"evaluator"/f"{sid}.npz"
            check(path,sealed_v251["sha256"])
            b = npz(path)
            a0 = measure(fixed,b["D0_fixed"],archive["E0_fixed_correct"],matched,archive["E0_fixed_index"]>=0,luminosity)
            end.update(vs_R2=a0["vs_same"],vs_E0=a0["vs_R0"])
        preservation = measure(fixed,base,base,matched,matched,luminosity)
        end.update(full=preservation["full"],lumbar=preservation["lumbar"],vs_G0=preservation["vs_same"])
        end.update(relative_metrics(labels_of(val["numbering"]),owners,edges,counts,v18))
        g[arm] = {**{k:val[k] for k in ("id","top","p2")},**end}
    receipt(out/phase/"evaluator"/model/fold/f"{sid}.json",{"model":model,"sid":sid,"fold":fold,"cohort":old["cohort"],
             "native_den":den,"cluster":sum(int(c.max()) for c in counts.values()),"original":original,
             "short":max([original,*[scores[i] for i in first]]),"expanded":capacity,
             "candidate_scores":scores,"comparisons":pairs,"arms":g,"s2_compatible":card["s2_compatible"],
             "original_count":n_old,"count":len(scores),"actor_sha256":file_sha256(actor_path),
             "landmark_available":bool(card["landmark"].get("hypotheses")) and not card["landmark"].get("ambiguous",False),
             "wrong_gap_proxy_count":card["landmark"].get("wrong_gap_proxy_count",0),
             "seconds":card["seconds"],"solved":sum(t["incumbent"] for t in card["solver"]),
             "certified":sum(t["certified"] for t in card["solver"]),
             "attempted":len(card["solver"])})
    print("scored",phase,model,sid,original,capacity,g["G0"]["native"],g["G1"]["native"],flush=True)


def report_pairs(rows,cfg):
    # Equal weight per distinct anatomy, averaging repetitions inside anatomy.
    groups = {
        "all":lambda p:True,"matched":lambda p:p["matched"],
        "grouping":lambda p:p["matched"] and p["group_disagreement"],
        "translation":lambda p:p["matched"] and p["translation"],
        "support":lambda p:p["support_disagreement"],"severe":lambda p:p["severe"],
        "threshold_AUROC":lambda p:p["threshold_pair"]}
    result = []
    for tag, include in groups.items():
        for method in ("S2","relative","cross_track","support","reliable_support","sacrum","landmark"):
            per_sid = defaultdict(list)
            n = 0
            for row in rows:
                pairs = [(p["preference"][method],p["preference"]["S2"]) for p in row["comparisons"] if include(p)
                         and p["preference"][method] is not None and p["preference"]["S2"] is not None]
                if not pairs:
                    continue
                win = lambda value:float(value>1e-10)+.5*float(abs(value)<=1e-10)
                per_sid[row["sid"]].append((np.mean([win(x) for x,y in pairs]),np.mean([win(y) for x,y in pairs])))
                n += len(pairs)
            vals = np.asarray([np.mean(v,axis=0) for v in per_sid.values()])
            ci = boot([(x-y,1) for x,y in vals],cfg) if len(vals) else None
            result.append({"stratum":tag,"family":method,"anatomies":len(vals),"pairs":n,
                           "preference":float(vals[:,0].mean()) if len(vals) else None,
                           "matched_S2":float(vals[:,1].mean()) if len(vals) else None,"delta_ci":ci})
    return result


def phase_rows(out,plan,phase):
    control = sealed(out/"capacity.json")["selected"]
    return [sealed(out/phase/"evaluator"/m/f/f"{s}.json")
            for f,s in phase_cases(plan,"held" if phase=="held" else "reassess")
            for m in (PRIMARY,control)]


def lock_method(root,out,plan,cfg):
    rows = phase_rows(out,plan,"fitting")
    by_fold = {}
    for fold in (*FIT_STAGES,"final"):
        eligible = [r for r in rows if r["model"]==PRIMARY and (r["fold"]==fold or fold=="final")]
        improved = {r["sid"] for r in eligible if r["expanded"]>r["short"]}
        by_fold[fold] = {"attempts":cfg["extended_attempts"] if len(improved)>=cfg["extension_min_improved_fitting_anatomies"]
                          else cfg["initial_attempts"],"improved":sorted(improved)}
    pairs = report_pairs([r for r in rows if r["model"]==PRIMARY],cfg)
    eligible = [r for r in pairs if r["stratum"]=="matched" and r["family"]!="S2"
                and r["anatomies"]>=cfg["minimum_pair_anatomies"] and r["delta_ci"][0]>0]
    receipt(out/"method_lock.json",{"protocol":file_sha256(out/"protocol_lock.json"),"attempts":by_fold,
             "discriminatory_families":eligible,"selector_eligible":False,
             "reason":"V26 inner actors use the outer V16.2 relation head and frozen S2 trained on those same inner anatomies. No complete split-compatible nested fit/validation inventories exist. Other outer folds include the current held anatomies.",
             "pairs":pairs})
    print("V27 method locked",by_fold,"incremental evidence",eligible,"learned selector ineligible",flush=True)


def distribution(tallies,cfg):
    correct = sum(n for n,d in tallies)
    den = sum(d for n,d in tallies)
    values = sorted(n/d for n,d in tallies)
    return {"correct":correct,"den":den,"pooled":correct/den,"macro":float(np.mean(values)),
            "minimum":values[0],"lowest_quartile":float(np.mean(values[:ceil(len(values)*cfg["minority_tail_fraction"])])),
            "median":float(np.median(values)),"above90":sum(native_success(n,d) for n,d in tallies),
            "below20":sum(5*n<d for n,d in tallies)}


def outcomes(rows, scope, model, arm, cfg, comparator):
    c0 = [r["arms"]["G0"] for r in rows]
    a = [r["arms"][arm] for r in rows]
    ds = [r["native_den"] for r in rows]
    native = distribution([(v["native"],d) for v,d in zip(a,ds,strict=True)],cfg)
    candidate = distribution([(r["original" if arm=="G0" else "expanded"],d) for r,d in zip(rows,ds,strict=True)],cfg)
    cluster = distribution([(r["cluster"],d) for r,d in zip(rows,ds,strict=True)],cfg)
    end = {"cohort":scope,"model":model,"arm":arm,"cases":len(rows),
           "native":native,"candidate":candidate,"cluster":cluster,
           "worst_anatomies":[r["sid"] for r,x,d in zip(rows,a,ds,strict=True) if x["native"]/d==native["minimum"]],
           "representation_gap":cluster["den"]-cluster["correct"],
           "generation_gap":cluster["correct"]-candidate["correct"],
           "selection_gap":candidate["correct"]-native["correct"],
           "full":sum(x["full"] for x in a),"full_den":sum(x["fixed_full_den"] for x in a),
           "lumbar":sum(x["lumbar"] for x in a),"lumbar_den":sum(x["fixed_lumbar_den"] for x in a),
           "top_native":sum(x["top_native"] for x in a),"s2_incompatible":sum(not r["s2_compatible"] for r in rows),
           "newly_below90":[r["sid"] for r,x,y,d in zip(rows,a,c0,ds,strict=True)
                            if native_success(y["native"],d) and not native_success(x["native"],d)],
           "new_native_catastrophes":[r["sid"] for r,x,y,d in zip(rows,a,c0,ds,strict=True)
                                     if 5*x["native"]<d<=5*y["native"]],
           "gained_90":[r["sid"] for r,x,y,d in zip(rows,a,c0,ds,strict=True)
                            if native_success(x["native"],d) and not native_success(y["native"],d)],
           "selected_changed":sum(x["id"]!=y["id"] for x,y in zip(a,c0,strict=True))}
    for ref in ("G0","R2","E0"):
        b = ([r["arms"]["G0"] for r in rows] if ref=="G0" else [comparator[ref][r["sid"]] for r in rows])
        result = {}
        for category in ("full","lumbar"):
            counts = {k:sum(x["vs_"+ref][category][k] for x in a) for k in ("gained","damaged","preserved")}
            result[category] = {**counts,"preservation":counts["preserved"]/max(1,counts["preserved"]+counts["damaged"]),
                "delta":sum(x[category]-y[category] for x,y in zip(a,b,strict=True))}
        result["catastrophes"] = [r["sid"] for r,x,y in zip(rows,a,b,strict=True)
                if 5*x["lumbar"]<x["fixed_lumbar_den"]<=5*y["lumbar"]]
        end["vs_"+ref] = result
    delta = [(x["native"]-y["native"],d) for x,y,d in zip(a,c0,ds,strict=True)]
    end["native_macro_ci"] = boot([(p/d,1.) for p,d in delta],cfg)
    end["native_pooled_ci"] = boot(delta,cfg)
    end["lumbar_pooled_ci"] = boot([(x["lumbar"]-y["lumbar"],x["fixed_lumbar_den"])
                                   for x,y in zip(a,c0,strict=True)],cfg)
    anchor_deltas = [x["selected_anchor_error"]-y["selected_anchor_error"] for x,y in zip(a,c0,strict=True)
                     if x["selected_anchor_error"] is not None and y["selected_anchor_error"] is not None]
    end["raw_anchor_shift_mm"] = 0.
    end["selected_anchor_max_increase_mm"] = max(anchor_deltas,default=0.)
    end["lost_selected_anchor"] = sum(x["selected_anchor"] is None and y["selected_anchor"] is not None
                                     for x,y in zip(a,c0,strict=True))
    return end


def gates(table,cfg):
    result = {}
    for model in {r["model"] for r in table}:
        groups = {(r["cohort"],r["arm"]):r for r in table if r["model"]==model}
        old,new = groups["all44","G0"],groups["all44","G1"]
        comparisons = {}
        for ref in ("G0","R2","E0"):
            reasons = []
            for scope in ("D28","calibration","retrospective"):
                a,b = groups[scope,"G1"],groups[scope,"G0"]
                cross = a["vs_"+ref]
                if any(cross[k]["preservation"]<cfg["minimum_preservation"] for k in ("full","lumbar")):
                    reasons.append(scope+" shared preservation")
                if cross["catastrophes"]:
                    reasons.append(scope+" fixed lumbar catastrophe")
                if a["newly_below90"] or a["new_native_catastrophes"]:
                    reasons.append(scope+" newly failing native threshold")
                if cross["full"]["delta"]<0 or cross["lumbar"]["delta"]<0:
                    reasons.append(scope+" fixed regression")
                if a["lost_selected_anchor"] or a["selected_anchor_max_increase_mm"]>cfg["max_selected_anchor_error_increase_mm"]:
                    reasons.append(scope+" selected anchor protection")
                if scope!="D28" and a["native"]["correct"]<b["native"]["correct"]:
                    reasons.append(scope+" historical native regression vs G0")
                if scope=="D28" and (cross["lumbar"]["delta"]<cfg["minimum_fixed_lumbar_gain"]
                                     or a["lumbar_pooled_ci"][0]<=0):
                    reasons.append(scope+" paired lumbar efficacy")
            for key in ("pooled","macro","minimum","lowest_quartile","above90"):
                if new["native"][key]<=old["native"][key]:
                    reasons.append("no positive all-44 native "+key)
            if new["native_macro_ci"][0]<=cfg["minimum_native_macro_gain_ci"]:
                reasons.append("paired native macro efficacy")
            comparisons[ref] = {"pass":not reasons,"failures":reasons}
        result[model] = {"generation_gain":new["candidate"]["correct"]-old["candidate"]["correct"],
                         "generation_above90_delta":new["candidate"]["above90"]-old["candidate"]["above90"],
                         "comparisons":comparisons}
    return result


def summarize(root,out,plan,cfg):
    rows = phase_rows(out,plan,"held")
    control = sealed(out/"capacity.json")["selected"]
    comparator = {"R2":{},"E0":{},"V25.1 S1":{}}
    baseline = {}
    for fold,sid in phase_cases(plan,"held"):
        old = sealed(out.parent/"sonogym-v25-1"/"evaluator"/f"{sid}.json")
        comparator["R2"][sid] = old["scores"]["D0"]
        comparator["V25.1 S1"][sid] = old["scores"]["D1"]
        comparator["E0"][sid] = old["E0"]
        for model in (PRIMARY,control):
            baseline[model,sid] = sealed(out/"baseline"/model/fold/f"{sid}.json")
    table = []
    references = []
    scopes = ("D28","calibration","retrospective","all44")
    for scope in scopes:
        group = [r for r in rows if scope=="all44" or r["cohort"]==scope]
        ids = sorted(set(r["sid"] for r in group))
        for m, b in comparator.items():
            references.append({"cohort":scope,"model":m,**{metric:distribution([(b[s][field],b[s]["native_den"]) for s in ids],cfg)
                for metric,field in (("native","native"),("candidate","candidate_oracle"),("cluster","oracle"))},
                "full":sum(b[s]["full"] for s in ids),"lumbar":sum(b[s]["lumbar"] for s in ids)})
        for m in (PRIMARY,control):
            for arm in ("G0","G1"):
                table.append(outcomes([r for r in group if r["model"]==m],scope,m,arm,cfg,comparator))
    decisions = gates(table,cfg)
    directory = out/"results"
    directory.mkdir(exist_ok=True)
    receipt(directory/"cohort.json",{"rows":table,"comparators":references,"decisions":decisions,
                                     "G2":"not eligible","G3":"not eligible"})
    flat = lambda data: {f"{k}_{z}":u for k,v in data.items() if isinstance(v,dict) for z,u in v.items()}
    write_csv(directory/"per_cohort.csv",[{**{k:v for k,v in r.items() if not isinstance(v,dict)},**flat(r)}
                                         for r in table])
    cases = []
    for r in rows:
        b = baseline[r["model"],r["sid"]]
        cap = {"cluster":r["cluster"],"candidate_G0":r["original"],"candidate_G1":r["expanded"],
               **{k:b[k] for k in ("ideal_measured_anchor","ideal_absolute","structural_ceiling")}}
        for arm in ("G0","G1"):
            a = r["arms"][arm]
            n = cap["candidate_"+arm]
            cases.append({**{k:r[k] for k in ("sid","fold","model","cohort","native_den","s2_compatible",
                       "original_count","count","landmark_available","wrong_gap_proxy_count","seconds",
                       "solved","certified","attempted")},**cap,**a,"arm":arm,
                "native_gain_vs_G0":a["native"]-r["arms"]["G0"]["native"],
                "representation_gap":r["native_den"]-cap["cluster"],"generation_gap":cap["cluster"]-n,
                "selection_gap":n-a["native"],"threshold":(9*r["native_den"])//10+1,
                **{f"gt90_{k}":native_success(v,r["native_den"]) for k,v in {**cap,"native":a["native"]}.items()}})
    write_csv(directory/"per_anatomy.csv",cases)
    pairs = [{"phase":phase,"model":m,**r}
             for phase in ("fitting","held") for m in (PRIMARY,control)
             for r in report_pairs([r for r in phase_rows(out,plan,phase) if r["model"]==m],cfg)]
    write_csv(directory/"evidence.csv",pairs)
    receipt(directory/"advancement.json",decisions)
    print("V27 aggregate complete",decisions,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("stage",choices=("prepare","fitting","held","lock-method","summary"))
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--shard",type=int,default=0)
    a = p.parse_args()
    cfg = read_json(PROTOCOL)
    _,plan = upstream(a.root)
    if a.stage=="prepare":
        prepare(a.root,a.out)
    elif a.stage in ("fitting","held"):
        models = (PRIMARY,sealed(a.out/"capacity.json")["selected"])
        scenes = phase_cases(plan,"held" if a.stage=="held" else "reassess")
        for fold,sid in scenes[a.shard::a.workers]:
            for m in models:
                score(a.root,a.out,plan,a.stage,m,fold,sid,cfg)
    elif a.stage=="lock-method":
        lock_method(a.root,a.out,plan,cfg)
    else:
        summarize(a.root,a.out,plan,cfg)


if __name__=="__main__":
    main()
