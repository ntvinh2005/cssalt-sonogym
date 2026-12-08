"""Run the numbering-side Sacrum and measured-pair ablation."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import json_value, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v13_data import reference_data
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v13_rules import positions, sacral_regions, sacral_support
from .stage1_landmark_v131_run import case_context, cluster_score
from .stage1_landmark_v132_rules import correction
from .stage1_landmark_v134a_evaluate import paired_targets, perfect_mask, score, summary
from .stage1_landmark_v134a_rules import absolute_hypotheses, common_score, key_of, propagate, ranked_pool
from .stage1_landmark_v134b_rules import Numbering, pool_features
from .stage1_landmark_v134b_run import scores_from_counts
from .stage1_landmark_v135a_rank import raw_order
from .stage1_landmark_v138_graph import cohorts, items
from .stage1_landmark_v138_run import archived_actor, config, measured, release, training_records
from .stage1_landmark_v141_relation import compare_pairs, fit_relation, relation_score, training_pairs

ARM = "J-Long"
ARMS = ("A0", "A1", "A2", "A3")
DIAGNOSTIC = ("s1123", "s1391", "s1372", "s1233", "s0727")


def directories(root, role, index):
    base = release(root, "9")/ARM
    relative = f"fold-{index}" if role == "D28" else f"historical/{role}"
    previous = f"fold-{index}" if role == "D28" else f"locked/{role}"
    return base, base/relative, previous


def pairs(base, archive, stats, ids):
    records = training_records(base, archive, ids, ARM)
    return {s:training_pairs(actor[ARM], ref["owners"][ARM], stats, config()[0])
            for s, (actor, ref) in records.items()}


def balanced(confusion):
    counts = np.asarray(confusion)
    support = counts.sum(axis=1)
    return float(np.mean(counts.diagonal()[support > 0]/support[support > 0]))


def pair_mean(cases, method):
    return float(np.mean([balanced(row[method]) for row in cases if np.sum(row[method])]))


def inner_evidence(base, folder, archive):
    inner = []
    for i in range(3):
        path = folder/f"inner-{i}"
        setup = sealed(path/"actor.json")
        if set(setup["fit"]) & set(setup["validation"]):
            raise ValueError("Inner anatomy overlap")
        stats = sealed(path/"pools.json")["prior"]
        fitted = fit_relation(list(pairs(base, archive, stats, setup["fit"]).values()))
        held = pairs(base, archive, stats, setup["validation"])
        inner.extend(compare_pairs(data, fitted) for data in held.values())
    return {"geometry":pair_mean(inner,"geometry"),"learned":pair_mean(inner,"learned"),
            "anatomies":len(inner),"confusions":inner}


def anchor_options(x, prediction, visits, raw, stats, cfg, old):
    probability = prediction["probability"].copy()
    probability[prediction["semantic"] == 4] = 0
    supplied = sacral_regions(x, probability, visits, cfg)
    options = []
    for region in supplied:
        known = [r["s"] for r in options]
        if raw["valid"]:
            known.append(raw["s"])
        if (region["valid"] and len(region["lanes"]) >= 2 and
                all(abs(region["s"]-s) > cfg["anchor_edge_tolerance_mm"] for s in known)):
            options.append(region)
        if len(options) == 2:
            break
    return supplied, [correction(r,stats["bias"],old) for r in options]


def make_variant(n, old_pool, old_ranked, old_actor, alignments, alternatives, setup, relation=None):
    head = setup["head"]
    frac, policy = setup["policy"]
    margin = frac*setup["margin_unit"]
    learned = relation is not None
    if learned:
        def alignment_score(a, b):
            old = n.pair(min(a,b),max(a,b),"longitudinal")["score"]
            return .5*(np.tanh(old)+relation(a,b))
        alignments = (n.alignment("local", alignment_score) +
                      n.alignment("longitudinal", alignment_score))
        def evidence(a, b):
            old = n.extent(a,b)
            return {**old,"score":.5*(np.tanh(old["score"])+relation(a,b))}
    else:
        evidence = n.extent
    anchors = [n.anchor, *alternatives]
    # Reuse relative alignments and admit absolute starts with the unchanged residual gate.
    candidates = []
    for i, anchor in enumerate(anchors):
        base = old_pool if i == 0 else ()
        raw = list(base)
        if i or learned:
            raw.extend(absolute_hypotheses(alignments,anchor,n.prior,n.priors,n.cfg))
        candidates.extend({**h,"anchor_index":i} for h in ranked_pool(
            raw,n.by_id,n.tracks,anchor,n.prior,n.cfg,n.priors,evidence))
    unique = {}
    for h in candidates:
        unique.setdefault(key_of(h), h)
    ranked = raw_order(pool_features([{**h,"id":i} for i,h in enumerate(unique.values())]),head)
    old_key = key_of(old_ranked[0]) if old_ranked else None
    old_candidate = next((h for h in ranked if key_of(h) == old_key), None)
    win = ranked[0] if ranked else None
    changed = bool(win and key_of(win) != old_key and
                   (old_candidate is None or win["score"]-old_candidate["score"] > margin))
    if changed:
        result = n.apply(ranked,alignments,margin,policy,anchor=anchors[win["anchor_index"]],
                         anchors=[*n.anchors,*alternatives])
    else:
        result = old_actor["numbering"]
    complete = [propagate(h,n.by_id,n.prior,n.cfg,n.extent,True) for h in ranked]
    return {"numbering":result,"raw":[h["labels"] for h in ranked],"propagated":complete,
            "ranked":[{"score":h["score"],"anchor_index":h["anchor_index"],"same_level":h["features"][1]}
                      for h in ranked],"selected_raw":win["labels"] if changed else
                          (old_ranked[0]["labels"] if old_ranked else {}),
            "changed":changed,"selected_anchor":win["anchor_index"] if changed else 0,
            "changed_anchor_edges":[r["s"] for r in anchors if r.get("valid")]}


def relation_rank_audit(n, model, raw, correct):
    relation = relation_score(n,model)
    def learned(a,b):
        value = n.extent(a,b)
        return {**value,"score":.5*(np.tanh(value["score"])+relation(a,b))}
    maps = {key_of({"labels":h}) for h in raw}
    labels = [dict(k) for k in sorted(maps)]
    truth = np.asarray([correct(h) for h in labels])
    preferred = truth[:,None]>truth
    report = {"pairs":int(preferred.sum())}
    for method,evidence in (("geometry",n.extent),("learned",learned)):
        fit = [common_score({"labels":h},n.by_id,n.tracks,n.anchor,n.prior,n.cfg,n.priors,evidence)[1]["same_level"]
               for h in labels]
        delta = np.asarray(fit)[:,None]-np.asarray(fit)
        report[method] = float(np.sum((delta[preferred]>0)+.5*(delta[preferred]==0)))
    return report


def write_actors(root, out, role, index):
    start = perf_counter()
    base, folder, _ = directories(root,role,index)
    archive, _, _ = cohorts(root)
    setup = sealed(folder/"S2/configuration.json")
    if set(setup["fit"]) & set(setup["validation"]):
        raise ValueError("Outer anatomy overlap")
    stats = setup["prior"]
    destination = out/(f"fold-{index}" if role=="D28" else role)
    combined = role=="D28" and (out/"combined.sha256").exists()
    if combined:
        destination = destination/"combined"
    if (destination/"actor_freeze.sha256").exists():
        return destination, setup
    if role == "D28":
        inner = inner_evidence(base,folder,archive)
        active = inner["learned"] > inner["geometry"]
        arms = ARMS[:3]
    else:
        lock = sealed(out/"development.json")
        inner = lock["inner"]
        active = lock["relation_active"]
        arms = lock["arms"]
    if combined:
        arms = ("A3",)
    model = fit_relation(list(pairs(base,archive,stats,setup["fit"]).values()))
    prior = sealed(folder/"pools.json")
    if prior["prior"] != stats:
        raise ValueError("The numbering cache and frozen priors disagree")
    seal = {}
    for item in items(root,archive,role,setup["validation"]):
        sid, _, _, _, _ = item
        cloud_path = base/"graph"/sid/"prediction.npz"
        graph_card = sealed(cloud_path.with_name("actor.json"))
        check(cloud_path,graph_card["prediction_sha256"])
        cloud = npz(cloud_path)
        x, visits = case_context(item,config()[1])
        raw = measured(base,sid,ARM)
        original = archived_actor(folder/"S2",sid)
        n = Numbering(raw,stats,*config())
        old_pool = [{**h,"labels":dict(key_of(h))} for h in prior["pools"][sid]]
        ranked = raw_order(old_pool,setup["head"])
        alignments = n.alignment("local")+n.alignment("longitudinal")
        frac,policy = setup["policy"]
        replay = n.apply(ranked,alignments,frac*setup["margin_unit"],policy)
        if [r["level"] for r in replay["clusters"]] != [r["level"] for r in original["numbering"]["clusters"]]:
            raise ValueError(f"A0 replay changed a frozen level on {sid}")
        if [dict(key_of({"labels":h})) for h in original["raw"]] != [h["labels"] for h in ranked]:
            raise ValueError(f"A0 replay changed a frozen candidate on {sid}")
        regions, alternatives = anchor_options(x,cloud,visits,raw["anchor"],stats,config()[1],config()[0])
        probability = cloud["probability"].copy()
        probability[cloud["semantic"]==4]=0
        if sacral_support(x,probability,config()[1]).get("s") != raw["anchor"].get("s"):
            raise ValueError(f"A0 replay changed measured anchor on {sid}")
        relation = relation_score(n,model) if active else None
        predictions = {}
        for arm in arms:
            if arm=="A0" or (arm=="A1" and not alternatives) or (arm=="A2" and relation is None):
                predictions[arm] = {**original,"changed":False,"selected_anchor":0,
                                    "selected_raw":ranked[0]["labels"] if ranked else {}}
            else:
                predictions[arm] = make_variant(n,old_pool,ranked,original,alignments,
                    alternatives if arm in ("A1","A3") else [],setup,relation if arm in ("A2","A3") else None)
        record = {"arms":predictions,"regions":regions,"alternatives":alternatives,"original":raw["anchor"],
                  "prediction_sha256":graph_card["prediction_sha256"],"baseline_sha256":
                  file_sha256(folder/"S2/actor"/f"{sid}.json")}
        path = destination/"actor"/f"{sid}.json"
        receipt(path,record)
        seal[sid] = file_sha256(path)
        n.clear()
        print("Sealed",role,index,sid,arms,flush=True)
    receipt(destination/"actor_freeze.json",{"actors":seal,"inner":inner,"relation_active":active,
            "classifier":model,"arms":arms,"configuration_sha256":file_sha256(folder/"S2/configuration.json"),
            "elapsed":perf_counter()-start})
    return destination,setup


def caudal_region(regions, longitudinal, policy):
    qualified = [r for r in regions if r["valid"] and len(r["lanes"])>=2]
    if not qualified:
        return None
    center = np.asarray([np.median(longitudinal[r["vertices"]]) for r in qualified])
    score = -center
    if policy == "P2":
        support = np.asarray([len(r["vertices"])*r["confidence"] for r in qualified])
        score = .5*(score-score.min())/max(np.ptp(score),1e-9)+.5*(support-support.min())/max(np.ptp(support),1e-9)
    return qualified[int(np.argmax(score))]


def write_caudal(root,out,role,index,policy):
    base, folder, _ = directories(root,role,index)
    setup = sealed(folder/"S2/configuration.json")
    relative = f"fold-{index}" if role=="D28" else role
    source = out/relative
    dest = out/"caudal"/policy/relative
    if (dest/"actor_freeze.sha256").exists():
        return dest,setup
    if role != "D28" and policy not in sealed(out/"caudal/selection.json")["evaluated"]:
        raise PermissionError("Historical anchor evaluation requires the D28 decision")
    freeze = sealed(source/"actor_freeze.json")
    actors = {}
    for sid in setup["validation"]:
        path = source/"actor"/f"{sid}.json"
        check(path,freeze["actors"][sid])
        original = sealed(path)
        cloud = base/"graph"/sid/"prediction.npz"
        check(cloud,original["prediction_sha256"])
        n = Numbering(measured(base,sid,ARM),setup["prior"],*config())
        long = positions(npz(cloud)["xyz_mm"],config()[1])[:,0]
        region = caudal_region(original["regions"],long,policy)
        old = original["arms"]["A0"]
        if region is not None and (not original["original"]["valid"] or
                                   not np.isclose(region["s"],original["original"].get("s",np.inf),rtol=0,atol=1e-6)):
            anchor = correction(region,setup["prior"]["bias"],config()[0])
            relative_tracks = n.alignment("local")+n.alignment("longitudinal")
            raw = absolute_hypotheses(relative_tracks,anchor,n.prior,n.priors,n.cfg)
            pool = ranked_pool(raw,n.by_id,n.tracks,anchor,n.prior,n.cfg,n.priors,n.extent)
            ranked = raw_order(pool_features(pool),setup["head"])
            frac, propagation = setup["policy"]
            emit = n.apply(ranked,relative_tracks,frac*setup["margin_unit"],propagation,
                           anchor=anchor,anchors=[anchor,region])
            result = {"numbering":emit,"raw":[h["labels"] for h in ranked],
                      "propagated":[propagate(h,n.by_id,n.prior,n.cfg,n.extent,True) for h in ranked],
                      "changed":True,"selected_anchor":1,"selected_raw":ranked[0]["labels"] if ranked else {}}
        else:
            result = old
        path = dest/"actor"/f"{sid}.json"
        receipt(path,{**original,"arms":{policy:result},"chosen_region":region,
                      "chosen_raw_edge":(region or original["original"]).get("s")})
        actors[sid] = file_sha256(path)
        n.clear()
    receipt(dest/"actor_freeze.json",{"actors":actors,"arms":[policy],"source_sha256":
            file_sha256(source/"actor_freeze.json")})
    return dest,setup


def evaluate(root, out, role, index, anchor_policy=None):
    base, folder, previous = directories(root,role,index)
    archive, _, _ = cohorts(root)
    destination, setup = (write_caudal(root,out,role,index,anchor_policy) if anchor_policy else
                          write_actors(root,out,role,index))
    freeze = sealed(destination/"actor_freeze.json")
    sources = sealed(folder/"S2/evaluation.json")["cases"]
    stats = setup["prior"]
    results = {}
    for sid, row, scene, cloud, args in items(root,archive,role,setup["validation"]):
        path = destination/"actor"/f"{sid}.json"
        check(path,freeze["actors"][sid])
        actor = sealed(path)
        pred = base/"graph"/sid/"prediction.npz"
        check(pred,actor["prediction_sha256"])
        prediction = npz(pred)
        ref = reference_data(args)
        oracle = perfect_mask(prediction,ref)
        original = sealed(base/"graph"/sid/"evaluation.json")
        with np.load(pred.with_name("perfect.npz"),allow_pickle=False) as cache:
            check(pred.with_name("perfect.npz"),original["oracle"]["sha256"])
            np.testing.assert_array_equal(cache["vertex_index"],oracle.indices)
            np.testing.assert_array_equal(cache["oracle_correct_mask"],oracle.mask)
        np.testing.assert_array_equal(prediction["xyz_mm"],scene["xyz"])
        baseline_file = folder/"S2/evaluator"/f"{sid}.npz"
        with np.load(baseline_file,allow_pickle=False) as before:
            np.testing.assert_array_equal(before["vertex_index"],oracle.indices)
            np.testing.assert_array_equal(before["target"],oracle.target)
            np.testing.assert_array_equal(before["membership"],prediction["membership"])
            labels = {a:before[a] for a in (ARM,"R2")}
        q = oracle.target
        target = ref["owner"]
        initial = {a:q & (keys==target) for a,keys in labels.items()}
        edge = original["fitting"]["reference_edge"]
        counts = original["fitting"]["counts"][ARM]
        correct = lambda h:scores_from_counts(h,counts)[0]
        structure = cluster_score(prediction,ref)
        rows = {}
        for arm, result in actor["arms"].items():
            out_map = maps(prediction,result["numbering"])[0]
            actual = q & (out_map==target)
            measured_score = score(prediction,result["numbering"],ref,structure,edge,oracle)
            if arm == "A0":
                np.testing.assert_array_equal(out_map,labels[ARM],err_msg=f"A0 labels on {sid}")
                if json_value(measured_score["domains"]) != sources[sid]["score"]["domains"]:
                    raise ValueError(f"A0 scoring domains changed on {sid}")
            utilities = list(map(correct,result["raw"]))
            top = correct(result["selected_raw"])
            best = max(utilities,default=0)
            winners = [i+1 for i,u in enumerate(utilities) if u==best]
            rows[arm] = {"score":measured_score,"pool":best,"raw_top":top,
                         "post_pool":max(map(correct,result["propagated"]),default=0),
                         "pool_size":len(utilities),"best_raw_rank":min(winners,default=None),
                         "selected_anchor":result["selected_anchor"],"changed":result["changed"],
                         "anchor_s":result["numbering"]["anchor"].get("s"),
                         "anchor_valid":result["numbering"]["anchor"]["valid"],
                         "transitions":{a:{"gained":int(np.sum(actual&~correct_before)),
                                          "damaged":int(np.sum(correct_before&~actual)),
                                          "preserved":int(np.sum(correct_before&actual))}
                                        for a,correct_before in initial.items()}}
        if anchor_policy:
            results[sid] = {"arms":rows, "reference_edge_mm":edge.get("s"),
                            "reference_valid":edge["valid"],"chosen_raw_edge":actor["chosen_raw_edge"]}
            print("Scored",role,index,sid,anchor_policy,flush=True)
            continue
        pair_data = training_pairs(measured(base,sid,ARM),original["fitting"]["owners"][ARM],stats,config()[0])
        n = Numbering(measured(base,sid,ARM),stats,*config())
        relative = n.alignment("local")+n.alignment("longitudinal")
        anchor_oracle = []
        for label, anchor in [("original",n.anchor),*(("measured alternative",a) for a in actor["alternatives"]),
                              ("reference edge",edge)]:
            pool = absolute_hypotheses(relative,anchor,n.prior,n.priors,n.cfg)
            anchor_oracle.append({"kind":label,"edge_mm":anchor.get("s"),"candidates":len(pool),
                                  "raw_oracle":max((correct(h["labels"]) for h in pool),default=0),
                                  "propagated_oracle":max((correct(propagate(h,n.by_id,n.prior,n.cfg,n.extent,True))
                                                           for h in pool),default=0)})
        rank_audit = relation_rank_audit(n,freeze["classifier"],
                                        [h for r in actor["arms"].values() for h in r["raw"]],correct)
        n.clear()
        results[sid] = {"arms":rows,"pair":compare_pairs(pair_data,freeze["classifier"]),"anchor_oracle":anchor_oracle,
                        "pair_rank_audit":rank_audit,
                        "measured_regions":len(actor["regions"]),"admitted_regions":len(actor["alternatives"]),
                        "reference_edge_mm":edge.get("s"),"original_raw_edge_mm":actor["original"].get("s")}
        print("Scored",role,index,sid,{a:r["score"]["domains"]["target_semantic"]["correct"] for a,r in rows.items()},
              flush=True)
    receipt(destination/"evaluation.json",{"cases":results,"arms":freeze["arms"],"inner":freeze.get("inner"),
                                           "relation_active":freeze.get("relation_active"),
                                           "actor_sha256":file_sha256(destination/"actor_freeze.json")})


def summarize(rows):
    scores = {sid:r["score"] for sid,r in rows.items()}
    result = {"metrics":summary(scores)}
    for name in ("pool","raw_top","post_pool","pool_size"):
        result[name] = sum(r[name] for r in rows.values())
    result["rank_regret"] = result["pool"]-result["raw_top"]
    result["changed"] = sum(r["changed"] for r in rows.values())
    result["transitions"] = {a:{k:sum(r["transitions"][a][k] for r in rows.values())
                               for k in ("gained","damaged","preserved")} for a in (ARM,"R2")}
    return result


def decide(root, out):
    folds = [sealed(out/f"fold-{i}"/"evaluation.json") for i in range(4)]
    cases = {s:c for f in folds for s,c in f["cases"].items()}
    arms = list(ARMS[:3])
    if (out/"combined.sha256").exists():
        arms.append("A3")
        for i in range(4):
            for sid,record in sealed(out/f"fold-{i}/combined/evaluation.json")["cases"].items():
                cases[sid]["arms"]["A3"] = record["arms"]["A3"]
    scores = {a:summarize({s:r["arms"][a] for s,r in cases.items()}) for a in arms}
    correct = lambda a:scores[a]["metrics"]["domains"]["target_semantic"]["correct"]
    exact = lambda s,a:cases[s]["arms"][a]["score"]["domains"]["target_semantic"]["correct"]
    if ("A3" not in arms and all(correct(a)>correct("A0") for a in ("A1","A2")) and
        all(any(exact(s,a)>max(exact(s,b),exact(s,"A0")) for s in cases)
            for a,b in (("A1","A2"),("A2","A1")))):
        receipt(out/"combined.json",{"reason":"both arms gain points and improve different anatomies"})
        return
    fixed = sealed(release(root,"6b")/"development.json")["cases"]
    r2 = summary({s:r["R2"]["scores"]["E0"] for s,r in fixed.items()})
    r2_target = r2["domains"]["target_semantic"]
    base_correct = correct("A0")
    for a,row in scores.items():
        metric=row["metrics"]
        domain=metric["domains"]["target_semantic"]
        row["improves_J_Long"]=(correct(a)>base_correct and
                              row["transitions"][ARM]["damaged"]<=.01*base_correct and
                              metric["engineering"]["pass"])
        row["replaces_R2"]=(a!="A0" and row["improves_J_Long"] and correct(a)>r2_target["correct"] and
                            domain["overall_accuracy_anatomy_macro"]>r2_target["overall_accuracy_anatomy_macro"] and
                            row["transitions"]["R2"]["damaged"]<=.01*r2_target["correct"] and
                            all(metric["structures"][k]>=r2["structures"][k] for k in ("numbered_50","numbered_75")) and
                            all(metric["reliability"][k]<=r2["reliability"][k] for k in ("below_20","complete_abstention")))
        row["paired"]={b:paired_targets({s:r["arms"][a]["score"] for s,r in cases.items()}, baseline,seed=141)
                       for b,baseline in (("A0",{s:r["arms"]["A0"]["score"] for s,r in cases.items()}),
                                          ("R2",{s:r["R2"]["scores"]["E0"] for s,r in fixed.items()}))}
    print("D28", {a:(correct(a),r["transitions"][ARM],r["replaces_R2"]) for a,r in scores.items()},flush=True)
    inner = {k:float(np.mean([f["inner"][k] for f in folds])) for k in ("geometry","learned")}
    replacement = max((a for a in arms if scores[a]["replaces_R2"]),key=correct,default="R2/G0")
    receipt(out/"development.json",{"arms":arms,"cases":cases,"summary":scores,"inner":inner,
            "relation_active":inner["learned"]>inner["geometry"],"retained":replacement})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("evaluate","select"))
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--role",choices=("D28","calibration","retrospective"),default="D28")
    p.add_argument("--fold",type=int,choices=range(4))
    p.add_argument("--anchor-policy",choices=("P1","P2"))
    args = p.parse_args()
    if args.stage=="select":
        decide(args.root,args.out)
    else:
        evaluate(args.root,args.out,args.role,args.fold,args.anchor_policy)
