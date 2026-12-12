"""Evaluate absolute shifts, evidence discrimination and preservation on sealed V17 domains."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v162_decode import ordered
from .stage1_landmark_v164_actor import point_labels
from .stage1_landmark_v164_oracle import Choice, budget, frontier, optimum
from .stage1_landmark_v17_actor import fold_for
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v138_run import config
from .stage1_landmark_v18 import (
    EVIDENCE, PROTOCOL, REPRESENTATIONS, absolute_options, components, inputs,
    map_from, parameter_source,
)


def fixed_correct(pred, archive, index, levels):
    seen = index >= 0
    lookup = np.maximum(index,0)
    part = pred["semantic"][lookup]
    side = np.where(part==2,2,pred["side"][lookup])
    return (seen&(part==archive["part"])
            &((levels[lookup]==archive["owner"])|(part==3))
            &((side==archive["side"])|(part==3)))


def measure(good, before, baseline, matched, baseline_matched, lumbar):
    shared = matched & baseline_matched
    def tally(original,support):
        out={}
        original=original & support
        for scope,mask in (("full",np.ones_like(lumbar)),("lumbar",lumbar)):
            out[scope] = {"gained": int((good & ~original & support & mask).sum()),
                          "damaged": int((~good & original & mask).sum()),
                          "preserved": int((good & original & mask).sum())}
        return out
    return {"full":int(good.sum()), "lumbar":int((good&lumbar).sum()),
            "shared_vs_R0":int(shared.sum()),"shared_lumbar_vs_R0":int((shared&lumbar).sum()),
            "vs_same":tally(before,matched),"vs_R0":tally(baseline,shared)}


def reference_counts(member, owner, qualified):
    out={}
    for i in np.unique(member[qualified&(member>=0)]):
        out[int(i)]=np.bincount(owner[qualified & (member==i)],minlength=6)
    return out


def counts_for(counts, labels):
    return sum(int(counts[i][l]) for i,l in labels.items() if i in counts)


def ideal_grouping(nodes, edges, counts, anchors, prior, limit, protocol):
    owners={}
    for i,c in counts.items():
        if i in nodes and c.sum()>=protocol["minimum_qualified_cluster_vertices"] and c.max()>=(
            protocol["minimum_cluster_owner_purity"]*c.sum()):
            owners[i]=int(c.argmax())
    per_anchor=[{} for a in anchors]
    ideal={}
    rejected=[]
    for members in components(owners,edges):
        truth={i: owners[i] for i in members}
        min_level=min(truth.values())
        grouping=[(i, l-min_level) for i,l in truth.items()]
        if not ordered([grouping], nodes, prior["prior"]["spacing"]):
            rejected.extend(members)
            continue
        choices=absolute_options(truth,nodes,anchors,prior,limit)
        for index,population in enumerate(per_anchor):
            admitted=[row["labels"] for row in choices if index in row["anchors"]]
            population.update(max(admitted,key=lambda labels: counts_for(counts,labels),default={}))
        ideal.update(truth)
    measured=max(per_anchor,key=lambda labels:counts_for(counts,labels),default={})
    return measured, ideal, owners, rejected


def relative_metrics(labels, owners, edges, counts, protocol):
    comparable=[(i,j) for i,j in edges if i in labels and j in labels and i in owners and j in owners]
    agree=sum(labels[j]-labels[i]==owners[j]-owners[i] for i,j in comparable)
    qualified_edges=sum(i in owners and j in owners for i,j in edges)
    owner_nodes=owners.keys() & labels.keys()
    l5={i for i in owner_nodes if owners[i]==5}
    predicted_l5={i for i in owner_nodes if labels[i]==5}
    modes=Counter()
    for i in owner_nodes:
        modes[labels[i]-owners[i]]+=sum(counts[i])
    shift=None
    if len(comparable)>=protocol["minimum_relative_edges"] and agree>=.9*len(comparable) and modes:
        mode,mass=modes.most_common(1)[0]
        if mass>=.9*sum(modes.values()):
            shift=int(mode)
    return {"relative_edges_correct":int(agree),"relative_edges_assigned":len(comparable),
            "relative_edges_qualified":qualified_edges,"relative_conditioned_shift":shift,
            "L5_correct_nodes":len(l5&predicted_l5),"L5_predicted_nodes":len(predicted_l5),
            "L5_assigned_true_nodes":len(l5),"L5_true_nodes":sum(l==5 for l in owners.values()),
            "unresolved_qualified_nodes":len(owners.keys()-labels.keys())}


def pair_truth(pair, maps, counts, protocol):
    left,right=maps[pair["left"]],maps[pair["right"]]
    ids=pair["common"]
    lc=counts_for(counts,{i:left[i] for i in ids})
    rc=counts_for(counts,{i:right[i] for i in ids})
    n=sum(int(counts[i].sum()) for i in ids if i in counts)
    usable=bool(n and abs(lc-rc)>=protocol["minimum_pair_truth_gap_points"]
                and max(lc,rc)>=protocol["minimum_pair_winner_accuracy"]*n)
    return {"winner":int(np.sign(lc-rc)) if usable else 0,"left_correct":lc,"right_correct":rc,
            "common_qualified":n,"qualified":usable}


def identify(candidates, selected, pairs, choices, plan):
    group=next(r for r in choices if selected in r["candidates"])
    admitted=sum(bool(row["anchors"]) for row in group["translations"])
    exact=[r for r in pairs if r["exact"] and {r["left"],r["right"]} <= set(group["candidates"])]
    # Evidence-supported uniqueness requires a win over all other observed exact alternatives.
    preferred=[]
    for i in group["candidates"]:
        comparable=[r for r in exact if i in (r["left"],r["right"])]
        if len(comparable)!=len(group["candidates"])-1 or not comparable:
            continue
        if all(robust_pair(r,i,plan,"Combined") for r in comparable):
            preferred.append(i)
    decision=("supported against all observed exact alternatives" if preferred and
              len(group["candidates"])>=admitted else
              "unique measured admission" if admitted==1 else
              "ambiguous measured admission" if admitted>1 else "no measured admission")
    return {"status":decision,"admissible":admitted,"evidence_preferred":preferred,
            "legal":len(group["translations"]),"archived_exact_group":len(group["candidates"]),
            "absent_admissible":sum(bool(q["anchors"]) and q["labels"] not in
                                   [maps_by_id(candidates,i) for i in group["candidates"]] for q in group["translations"])}


def maps_by_id(candidates,i):
    return next(c["completed"] for c in candidates if c["identity"]==i)


def robust_pair(row, proposed, protocol, family):
    sign=1 if proposed==row["left"] else -1
    margin=row["margins"][family]
    thresholds={"Sacrum-stable":protocol["sacrum_standardized_margin"],
                "C1":protocol["c1_standardized_margin"],"Combined":1.}
    if margin is None or sign*margin < thresholds[family]:
        return False
    if family in ("C1","Combined"):
        cost=row["margins"]["c1_left_max_cost" if sign==1 else "c1_right_max_cost"]
        if cost is None or cost>protocol["c1_max_cost"]:
            return False
    return True


def observation_audit(path):
    record=sealed(path)
    lanes=defaultdict(Counter)
    for frame in record["frames"]:
        gap=frame["gaps"]["27"]
        lane=lanes[str(frame["lane"])]
        lane["frames"]+=1
        lane["intersects_plane"]+=gap["plane"]
        lane["paired_geometric_first_hits"]+=all(gap["first_hits"])
        lane["paired_archived_Model_A_hits"]+=all(gap["predicted_echo_hits"])
    return {"summary":record["counts"],"sha256":file_sha256(path),
            "valid_stations":record["valid_stations"],"lanes":dict(lanes)}


def write_cases(root,out,protocol,v17,manifest):
    from .stage1_landmark_v17_data import V3

    for sid in sorted(manifest["cases"]):
        path=v17/"evaluation"/f"{sid}.json"
        original=sealed(path)
        check(path.with_suffix(".npz"),original["reference_sha256"])
        archive=npz(path.with_suffix(".npz"))
        stage=fold_for(manifest,sid)
        if stage=="final":
            stage=original["cohort"]
        lumbar=archive["part"]<3
        visibility=observation_audit(root/protocol["observability"]/"observability"/sid/"inventory.json")
        a2=sealed(root/V3/"evaluation"/f"{sid}.json")["reconstruction"]["A2"]
        visibility["A2_verified_echo"]=a2["2d"]["loss"]
        visibility["A2_coverage"]=a2["3d"]["echo"] if "echo" in a2["3d"] else {
            k:v for k,v in a2["3d"].items() if "echo" in k}

        result={}
        for rep in REPRESENTATIONS:
            public=sealed(out/"actor"/rep/f"{sid}.json")
            check(PROTOCOL,public["protocol_sha256"])
            folder=Path(public["folder"])
            check(folder/"actor.json",public["source_sha256"])
            actor=sealed(folder/"actor.json")
            check(folder/"prediction.npz",actor["sha256"])
            pred=npz(folder/"prediction.npz")
            arm=public["arm"]
            prior=parameter_source(root,v17,stage,rep)[0]["prior"]
            nodes={r["id"]:r for r in actor["nodes"]}
            owner=archive[f"{arm}_reference_level"]
            part=archive[f"{arm}_reference_part"]
            qualified=(owner>0)&np.isin(part,(0,1,2))
            np.testing.assert_array_equal(archive[f"{arm}_vertex_index"],pred["vertex_index"])
            index=archive[f"{arm}_fixed_index"]
            if len(index)!=len(lumbar) or not np.all((index>=-1)&(index<len(owner))):
                raise ValueError("Fixed archive correspondence differs")
            before=archive[f"{arm}_fixed_correct"]
            selected=public["selected"]
            baseline=archive["E0_fixed_correct"]
            base_matched=archive["E0_fixed_index"]>=0
            counts=reference_counts(pred["membership"],owner,qualified)
            maps={c["identity"]:map_from(c) for c in public["candidates"]}
            past=original["arms"][arm]["native"]
            for measure_name, n, d in (("full_identity",int(before.sum()),len(index)),
                                      ("lumbar_correct",int((before&lumbar).sum()),int(lumbar.sum()))):
                assert n==original["arms"][arm]["fixed"][measure_name], (sid,rep,measure_name,d)
            unconstrained=sum(int(values.max()) for values in counts.values())
            assert unconstrained==past["perfect"], (sid,rep,unconstrained,past["perfect"])
            identifiers={}
            for k,labels in maps.items():
                levels=point_labels(pred["membership"],labels)
                good=fixed_correct(pred,archive,index,levels)
                identifiers[k]={"native":counts_for(counts,labels),"native_assigned":int(((levels>0)&qualified).sum()),
                                **measure(good,before,baseline,index>=0,base_matched,lumbar)}
                if k==selected:
                    np.testing.assert_array_equal(levels,pred["level"])
                    np.testing.assert_array_equal(good,before)
            best=max(identifiers,key=lambda i: (identifiers[i]["native"],-i))
            assert identifiers[best]["native"]==past["candidate"], (sid,rep,"candidate oracle")
            assert identifiers[selected]["native"]==past["numbering"]["correct"], (sid,rep,"native")
            assert int(qualified.sum())==past["numbering"]["qualified"], (sid,rep,"native denominator")
            chosen=maps[selected]
            candidates=public["selected_translations"]
            legal=max([counts_for(counts,{int(i):l for i,l in r["labels"].items()}) for r in candidates],default=0)
            allowed=[r for r in candidates if r["anchors"]]
            o3=max([counts_for(counts,{int(i):l for i,l in r["labels"].items()}) for r in allowed],default=0)
            limit=config()[2]["absolute_anchor_limit"]
            measured,perfect,owners,excluded=ideal_grouping(nodes,actor["edges"],counts,actor["anchors"],prior,limit,protocol)
            pair_labels=[{**row,**pair_truth(row,maps,counts,protocol)} for row in public["pairs"]]
            selected_key=next(r for r in public["groups"] if selected in r["candidates"])
            results={"actual":identifiers[selected]["native"],"qualified":int(qualified.sum()),
                      "O1":unconstrained,"O2":past["candidate"],"O3":o3,"O3_legal":legal,
                      "O3_admissible":len(allowed),"O3_archived":max(identifiers[i]["native"] for i in selected_key["candidates"]),
                      "O3_with_fallback":max(o3,identifiers[selected]["native"]),
                      "O4":counts_for(counts,measured),"O5":counts_for(counts,perfect),
                      "fixed_full_den":len(index),"fixed_lumbar_den":int(lumbar.sum()),
                      "fixed_full":int(before.sum()),"fixed_lumbar":int((before&lumbar).sum()),
                      "scored_candidates":len(identifiers),"selected":selected,"oracle_selected":best,
                      "relative_groups":len(public["groups"]),
                      "groups_with_multiple_admissible":sum(sum(bool(t["anchors"]) for t in g["translations"])>1 for g in public["groups"]),
                      "selected_anchor_error":past["anchor"]["absolute_error_mm"],
                      "O5_excluded_conflicting_nodes":len(excluded),
                      **relative_metrics(chosen,owners,actor["edges"],counts,protocol)}
            matches=identify(public["candidates"],selected,public["pairs"],public["groups"],protocol)
            oracle_edges=[(i,j) for i,j in actor["edges"] if i in owners and j in owners]
            def represented(i,j,exact=False):
                return any(i in labels and j in labels and (
                    (labels[i],labels[j])==(owners[i],owners[j]) if exact
                    else labels[j]-labels[i]==owners[j]-owners[i]) for labels in maps.values())
            absent=[i for i in owners if not any(labels.get(i)==owners[i] for labels in maps.values())]
            comparison={"observability":visibility,
                       "generation":{"qualified_components":components(owners,actor["edges"]),
                                     "absent_correct_slot_nodes":absent,
                                     "missing_relative_edges":[edge for edge in oracle_edges if not represented(*edge)],
                                     "missing_absolute_edges":[edge for edge in oracle_edges if not represented(*edge,exact=True)],
                                     "conflicting_track_nodes":excluded,
                                     "constraints":"Reference graph diagnostic only. No evaluator map enters actor inventory."},
                       "weak_sacrum":matches["admissible"]!=1 or public["anchor"]["raw"].get("valid") is not True,
                        "starts":len({l for i,l in chosen.items() if i in owners}),
                        "C1":public["c1"]["reason"],"best_anchored_map":measured,
                        "best_structural_map":perfect,"correct_on_reference_clusters":owners}
            result[rep]={"metrics":results,"candidate_metrics":identifiers,"pairs":pair_labels,
                         "absolute_status":matches,"diagnostics":comparison}
        receipt(out/"evaluator"/f"{sid}.json",{"cohort":original["cohort"],"arms":result,
                    "reference_sha256":original["reference_sha256"]})
        print("Reproduced",sid,flush=True)


def preservation_oracle(rows, rep, plan):
    cases=[]
    preserved=sum(r["arms"][rep]["metrics"]["fixed_full"] for r in rows)
    for record in rows:
        arm=record["arms"][rep]
        m=arm["metrics"]
        values=[Choice(0,0,0)]
        for i,r in arm["candidate_metrics"].items():
            if i==str(m["selected"]) or r["lumbar"]<plan["catastrophe_threshold"]*m["fixed_lumbar_den"]<=m["fixed_lumbar"]:
                continue
            # Objective is correct full-identity gain, with full fixed-domain damage.
            gain=r["vs_same"]["full"]["gained"]
            damage=m["fixed_full"]-r["vs_same"]["full"]["preserved"]
            values.append(Choice(int(i)+1,gain,damage))
        cases.append(values)
    cap=budget(preserved,round(10000*(1-plan["minimum_preservation"])))
    result=optimum(frontier(cases,cap,min_improved=0),cap)
    return {**result,"base":preserved,"O6_full":preserved+result["net"],"damage_budget":cap,
            "ids":[int(i)-1 if i else None for i in result["ids"]]}


def pair_statistics(rows, plan):
    table=[]
    pool=defaultdict(list)
    by_anatomy=defaultdict(list)
    for sid,r in rows.items():
        for rep,arm in r["arms"].items():
            for pair in arm["pairs"]:
                strata=["all shifts", "one level" if abs(pair["shift"])==1 else "multiple levels"]
                strata.append("weak Sacrum" if arm["diagnostics"]["weak_sacrum"] else "single measured admission")
                strata.append("C1 localized" if arm["diagnostics"]["C1"]=="accepted landmark" else "C1 unavailable")
                for support in (["all matched","exact"] if pair["exact"] else ["all matched","partial only"]):
                    for family in EVIDENCE:
                        margin=pair["margins"][family]
                        old=pair["margins"]["S2"]
                        row={"cohort":r["cohort"],"anatomy":sid,"representation":rep,"evidence":family,
                             "qualified":pair["qualified"],"margin":margin,
                             "winner":pair["winner"],"old":old}
                        for stratum in strata:
                            k=(r["cohort"],rep,support,stratum,family)
                            pool[k].append(row)
                        key=(r["cohort"],rep,support,family,sid)
                        by_anatomy[key].append(row)
    rng=np.random.default_rng(plan["bootstrap_seed"])
    for key, items in sorted(pool.items()):
        cohort,rep,support,shift,family=key
        qualified=[r for r in items if r["qualified"]]
        eligible=[r for r in qualified if r["margin"] is not None]
        def score(r, key):
            delta=r[key]*r["winner"]
            return 1. if delta>1e-12 else 0. if delta< -1e-12 else .5
        groups=defaultdict(list)
        balance=defaultdict(list)
        paired=defaultdict(list)
        signed=[]
        for row in eligible:
            value=score(row,"margin")
            sid=row["anatomy"]
            groups[sid].append(value)
            balance[row["winner"]].append(value)
            signed.append(row["margin"]*row["winner"])
            if row["old"] is not None:
                paired[sid].append(value-score(row,"old"))
        means=np.asarray([np.mean(x) for x in groups.values()])
        change=np.asarray([np.mean(x) for x in paired.values()])
        ci=np.percentile(rng.choice(change,(plan["bootstrap_draws"],len(change))).mean(1),[2.5,97.5]).tolist() if len(change) else None
        # Paired preference AUROC over both orientations, weighted equally per anatomy.
        auc=None
        if len(signed):
            # Symmetric positive/negative margins compare their ranks with midranks on ties.
            weight=np.asarray([1/len(groups[r["anatomy"]]) for r in eligible])
            x=np.asarray(signed)
            order=np.argsort(-x)
            grid=-x[order]
            ordered_weights=weight[order]
            cumulative=np.r_[0,np.cumsum(ordered_weights)]
            lo=np.searchsorted(grid,x,"left")
            hi=np.searchsorted(grid,x,"right")
            auc=float(np.dot(weight,(cumulative[lo]+cumulative[hi])*0.5)/weight.sum()**2)
        threshold={"C1":plan["c1_standardized_margin"],"Sacrum-stable":plan["sacrum_standardized_margin"],
                   "Combined":1.}.get(family)
        wrong_confident=sum(v<=-threshold for v in signed) if threshold is not None else None
        confident=sum(abs(v)>=threshold for v in signed) if threshold is not None else None
        table.append({"cohort":cohort,"representation":rep,"support":support,"shift":shift,"evidence":family,
                      "total_pairs":len(items),"qualified_pairs":len(qualified),"available_pairs":len(eligible),
                      "paired_anatomies":len(paired),"anatomies":len(groups),
                      "macro":float(means.mean()) if len(means) else None,
                      "pooled":float(np.mean([v for x in groups.values() for v in x])) if len(means) else None,
                      "balanced":float(np.mean([np.mean(x) for x in balance.values()])) if len(balance)==2 else None,
                      "AUROC":auc,"ties":sum(abs(v)<=1e-12 for v in signed),
                      "confident":confident,"incorrect_confident":wrong_confident,
                      "median_winner_margin":float(np.median(signed)) if signed else None,
                      "increment_over_S2":float(change.mean()) if len(change) else None,
                      "paired_anatomy_95ci":ci})
    detail=[]
    for (cohort,rep,support,family,sid),group in sorted(by_anatomy.items()):
        eligible=[r for r in group if r["qualified"] and r["margin"] is not None]
        signed=[r["margin"]*r["winner"] for r in eligible]
        detail.append({"cohort":cohort,"representation":rep,"support":support,"anatomy":sid,
                       "evidence":family,"pairs":len(group),"available":len(signed),
                       "accuracy":float(np.mean([1. if v>1e-12 else 0. if v< -1e-12 else .5 for v in signed])) if signed else None})
    return table,detail


def evidence_gate(table, plan):
    records={r["evidence"]:r for r in table if (r["cohort"],r["representation"],r["support"],r["shift"])==
             ("D28","R2","exact","all shifts")}
    for family in ("Combined","C1","Sacrum-stable"):
        r=records.get(family)
        if (r and r["paired_anatomies"]>=plan["minimum_evidence_anatomies"] and
            r["macro"]>=plan["minimum_anatomy_macro_accuracy"] and r["paired_anatomy_95ci"][0]>0):
            return family
    return None


def exact_verification(public, family, plan):
    original=public["selected"]
    candidates={r["identity"]:r for r in public["candidates"]}
    changes=[]
    reasons={}
    for i, row in candidates.items():
        if i==original:
            continue
        pair=next((p for p in public["pairs"] if {p["left"],p["right"]}=={original,i}),None)
        if not row["track_order_admissible"]:
            reasons[i]="completed labels violate measured track order"
        elif not pair:
            reasons[i]="different relative assignment or insufficient shared support"
        elif not robust_pair(pair,i,plan,family):
            reasons[i]="unavailable, conflicting or insufficient measured margin"
        else:
            changes.append(i)
            reasons[i]="passes bounded measured check"
    def original_accepts(i):
        return (candidates[i]["decision"] or {}).get("reason") in (
            "fill-only support","absolute anchor and cross-source support")
    def exact_support(i):
        return candidates[i]["completed"].keys()==candidates[original]["completed"].keys()
    def unique(rows):
        return rows[0] if len(rows)==1 else original
    def first(rows):
        return max(rows,key=lambda i:candidates[i].get("score",-np.inf),default=original)
    # Strict V3 preserves the exact set of assigned measured structures.
    v1=unique([i for i in changes if exact_support(i)])
    v2=first(changes)
    v3=v1
    ranked_p2=first([i for i in changes if original_accepts(i)])
    selected_only=[i for i in changes if exact_support(i)]
    old_rank_new_verification=(first(selected_only) if selected_only else original)
    return {"V0":original,"V1":v1,"V2":v2,"V3":v3,"new_rank_original_acceptance":ranked_p2,
            "original_rank_new_acceptance":old_rank_new_verification,"alternatives":reasons}


def finalize(root,out,protocol,v17,manifest):
    cases={sid:sealed(out/"evaluator"/f"{sid}.json") for sid in sorted(manifest["cases"])}
    table, detail=pair_statistics(cases,protocol)
    family=evidence_gate(table,protocol)
    cohorts={}
    for cohort in ("D28","calibration","retrospective"):
        rows=[v for v in cases.values() if v["cohort"]==cohort]
        cohorts[cohort]={rep:preservation_oracle(rows,rep,protocol) for rep in REPRESENTATIONS}
    receipt(out/"diagnostic.json",{"gate_family":family,"discrimination":table,"per_anatomy":detail,
                                  "O6":cohorts,"protocol_sha256":file_sha256(PROTOCOL)})
    for sid,row in cases.items():
        for rep in REPRESENTATIONS:
            public=sealed(out/"actor"/rep/f"{sid}.json")
            choice={"V0":public["selected"],"reason":"predeclared discriminability gate not met"}
            if family and rep in ("R0","R1","R2"):
                choice=exact_verification(public,family,protocol)
            receipt(out/"verification"/rep/f"{sid}.json",
                    {**choice,"evidence_family":family,"actor_only":True,
                     "source_sha256":file_sha256(out/"actor"/rep/f"{sid}.json")})
    print("Evidence gate",family,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    plan,v17,manifest=inputs(args.root,PROTOCOL)
    write_cases(args.root,args.out,plan,v17,manifest)
    finalize(args.root,args.out,plan,v17,manifest)


if __name__=="__main__":
    main()
