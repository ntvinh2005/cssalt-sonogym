"""Evaluate anatomical reference geometry against unchanged A1 candidate maps."""

import argparse
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, json_value, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v13_data import reference_data
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v131_run import cluster_score
from .stage1_landmark_v134a_evaluate import paired_targets, perfect_mask, score, summary, whole_case_oracle
from .stage1_landmark_v134b_rules import Numbering
from .stage1_landmark_v138_graph import cohorts, items
from .stage1_landmark_v138_run import config, measured
from .stage1_landmark_v141 import ARM, directories
from .stage1_landmark_v142 import frozen_actor, labels_of
from .stage1_landmark_v143 import compare
from .stage1_landmark_v150 import REVIEW

PERTURBATIONS = (2, 5, 10, 15)
AXES = ("cranial", "lateral", "posterior")
MIN_FAMILIES = 2
MIN_ANATOMIES = 4
GAIN = .5
MAX_COST = 2.5


def fit_offsets(root, out, parents):
    fitting = {p: [] for p in range(3)}
    release = root/"stage1-model-b-v13-9-20261208/J-Long"
    for sid in parents:
        card = sealed(out/"observability"/sid/"inventory.json")
        region = card["reference_support"]
        if region is None:
            continue
        study = sealed(release/"graph"/sid/"evaluation.json")
        measured_rows = measured(release,sid,ARM)["rows"]
        counts = study["fitting"]["counts"][ARM]
        origin = np.array(region["center_robot_mm"])*[-1,1,1]
        for part in fitting:
            offsets = []
            for r in measured_rows:
                c = counts.get(str(r["id"]), [0]*6)
                if r["part"]==part and c[5]>=6 and c[5]>=.8*sum(c):
                    offsets.append(offset_vector(r,origin))
            if offsets:
                fitting[part].append((sid,np.median(offsets,axis=0)))
    output={}
    for part,data in fitting.items():
        if len(data)<MIN_ANATOMIES:
            continue
        names,values = zip(*data)
        x = np.asarray(values)
        center = np.median(x,axis=0)
        scale = np.maximum(1.4826*np.median(np.abs(x-center),axis=0),[3.,5.,4.])
        output[str(part)]={"median_mm":center,"scale_mm":scale, "anatomies":list(names)}
    return output


def offset_vector(row, origin):
    offset = np.array(row["median"])-origin
    # A lateral pair lies on either side of the annotated region.
    offset[1] = abs(offset[1])
    return offset


def l5_costs(candidate, observations, origin, uncertainty, offsets):
    data = {}
    for cid,level in candidate["labels"].items():
        if level != 5:
            continue
        r = observations[cid]
        part = str(r["part"])
        fit = offsets.get(part)
        if r["point_count"]<4 or r["reliability"]<.12 or not fit:
            continue
        expected = np.asarray(fit["median_mm"])
        spatial = offset_vector(r,origin)
        residual = np.abs(spatial-expected)/np.hypot(fit["scale_mm"],uncertainty)
        # Weight the signed longitudinal relation most strongly. Lateral and depth
        # constrain extreme incompatibility with the observed surface family.
        cost = residual[0]+.25*np.sum(residual[1:])
        data.setdefault(part,[]).append((cid,float(cost),r["reliability"]))
    if not data:
        return {}, {}
    by_family = {p:float(np.average([r[1] for r in rs],weights=[r[2] for r in rs])) for p,rs in data.items()}
    return by_family,data


def select_replacement(pool, selected, eligible, observations, offset_model, landmark):
    costs = []
    if landmark is None:
        return None, {"reason":"undefined or unobserved posterior reference region","scores":costs}
    if selected is None:
        return None, {"reason":"no archived baseline hypothesis","scores":costs}
    origin,extent = landmark
    terms = [l5_costs(h,observations,origin,extent,offset_model) for h in pool]
    base = terms[selected][0]
    passed = []
    for i, (family,detail) in enumerate(terms):
        common = sorted(base.keys()&family.keys())
        if i == selected:
            costs.append({"index":i,"families":family,"clusters":detail,"reason":"baseline"})
            continue
        comparison = eligible[i]
        gain = penalty = None
        if len(common)<MIN_FAMILIES:
            reason="insufficient comparable L5 family support"
        else:
            gain=float(np.mean([base[p]-family[p] for p in common]))
            penalty=float(np.mean([family[p] for p in common]))
            if not comparison:
                reason="relative grouping or support differs"
            elif penalty>MAX_COST:
                reason="landmark incompatible"
            elif gain<GAIN:
                reason="landmark evidence inconclusive"
            else:
                reason="admissible"
                passed.append((i,gain,penalty))
        costs.append({"index":i,"families":family,"clusters":detail,
                      "shared_families":common,"gain":gain,"cost":penalty,"reason":reason})
    if not passed:
        return None,{"reason":"no justified replacement","scores":costs}
    winner,gain,cost = max(passed,key=lambda x:(x[1],-x[2],pool[x[0]]["score"]))
    return winner, {"reason":"replacement","gain":gain,"cost":cost,"scores":costs}


def role_path(root, role, index):
    name = f"fold-{index}" if role=="D28" else role
    return root/"stage1-model-b-v14-2-20261208"/name


def landmark_arms(card, compatible):
    landmark = card["reference_support"]
    if landmark is None:
        return {name:None for name in ("O1","O1-observed",*(
                f"O2/{axis}/{sign*m:+}" for axis in AXES for m in PERTURBATIONS for sign in (-1,1)))}
    xyz = np.array(landmark["center_robot_mm"])*[-1,1,1]
    shell = np.array(landmark["half_extent_robot_mm"])
    arms = {"O1":(xyz,shell),"O1-observed":(xyz,shell) if compatible else None}
    for i,axis in enumerate(AXES):
        for m in PERTURBATIONS:
            for sign in (-1,1):
                shifted = xyz+np.eye(3)[i]*sign*m
                arms[f"O2/{axis}/{sign*m:+}"] = shifted,shell
    return arms


def freeze_stage(root,out,role,index):
    archive,inv,groups = cohorts(root)
    target = inv["folds"][index]["validation"] if role=="D28" else groups[role]
    parents = inv["folds"][index]["fit"] if role=="D28" else groups["D28"]
    if set(target)&set(parents):
        raise ValueError("Oracle offset fitting overlaps scoring anatomies")
    if role!="D28":
        sealed(out/"development_freeze.json")
    folder = out/"oracle"/(f"fold-{index}" if role=="D28" else role)
    if (folder/"freeze.sha256").exists():
        sealed(folder/"freeze.json")
        return folder,target
    offsets = json_value(fit_offsets(root,out,parents))
    review = read_json(out/"visual_review.json")
    source = role_path(root,role,index)
    frozen = sealed(source/"actor_freeze.json")
    base,path,_ = directories(root,role,index)
    prior = sealed(path/"S2/configuration.json")["prior"]
    actors = {}
    for sid in target:
        original = frozen_actor(source,frozen,sid)
        card = sealed(out/"observability"/sid/"inventory.json")
        n = Numbering(measured(base,sid,ARM),prior,*config())
        pool = [{**h,"labels":{int(k):v for k,v in h["labels"].items()}} for h in original["pool"]]
        selected = original["arms"]["B0"]["selected"]
        matches = [None if selected is None or i==selected else compare(n,pool[selected],h,[])
                   for i,h in enumerate(pool)]
        eligible = [bool(v and v["shift"] and v["relative_agreement"]>=.75 and v["dominant_fraction"]>=.80
                     and v["shared_support"]>=.60 and v["groups"]>=2 and v["omitted_fraction"]<=.25)
                    for v in matches]
        approved = review["cases"].get(sid,{}).get("status")=="visually plausible"
        if approved and not card["counts"]["paired_model_a_hits"]:
            raise ValueError("Visual review does not have paired geometric echo support")
        selection, traces = {}, {}
        for arm, landmark in landmark_arms(card,approved).items():
            selection[arm],traces[arm] = select_replacement(pool,selected,eligible,n.by_id,offsets,landmark)
        dest=folder/"diagnostic"/f"{sid}.json"
        receipt(dest,{"chosen":selection,"details":traces,"comparability":matches,
                      "geometry_defined":card["reference_support"] is not None,
                      "observed":approved,"baseline_selected":selected,"source_sha256":frozen["actors"][sid]})
        actors[sid]=file_sha256(dest)
        n.clear()
    receipt(folder/"freeze.json",{"actors":actors,"fit":parents,"validation":target,"offsets":offsets,
            "source_sha256":file_sha256(source/"actor_freeze.json"),
            "review_sha256":file_sha256(out/"visual_review.json"),
            "fitting_inventory_sha256":{sid:file_sha256(out/"observability"/sid/"inventory.json") for sid in parents},
            "min_families":MIN_FAMILIES,"min_anatomies":MIN_ANATOMIES,"gain":GAIN,"max_cost":MAX_COST,
            "root_inventory_sha256":file_sha256(archive/"inventory.json")})
    return folder,target


def evaluate(root,out,role,index):
    folder,target = freeze_stage(root,out,role,index)
    if (folder/"evaluation.sha256").exists():
        sealed(folder/"evaluation.json")
        return
    archive,_,_ = cohorts(root)
    source = role_path(root,role,index)
    frozen = sealed(source/"actor_freeze.json")
    previous = sealed(source/"evaluation.json")["cases"]
    v141 = root/"stage1-model-b-v14-1-20261208"/folder.name
    freeze_anchor = sealed(v141/"actor_freeze.json")
    base,path,_ = directories(root,role,index)
    setup = sealed(path/"S2/configuration.json")
    stamp = sealed(folder/"freeze.json")
    rows = {}
    for sid,_,scene,_,args in items(root,archive,role,target):
        chosen = sealed(folder/"diagnostic"/f"{sid}.json")
        check(folder/"diagnostic"/f"{sid}.json",stamp["actors"][sid])
        archived = frozen_actor(source,frozen,sid)
        p = base/"graph"/sid/"prediction.npz"
        check(p,archived["prediction_sha256"])
        points = npz(p)
        np.testing.assert_array_equal(points["xyz_mm"],scene["xyz"])
        np.testing.assert_array_equal(points["vertex_index"],scene["vertex_index"])
        reference = reference_data(args)
        oracle = perfect_mask(points,reference)
        saved = npz(path/"S2/evaluator"/f"{sid}.npz")
        np.testing.assert_array_equal(oracle.indices,saved["vertex_index"])
        np.testing.assert_array_equal(oracle.target,saved["target"])
        np.testing.assert_array_equal(points["membership"],saved["membership"])
        anchor_ref = sealed(p.with_name("evaluation.json"))["fitting"]["reference_edge"]
        structure = cluster_score(points,reference)
        n = Numbering(measured(base,sid,ARM),setup["prior"],*config())
        pool = [{**h, **{field:{int(k):v for k,v in h[field].items()}
                         for field in ("labels","completed")}} for h in archived["pool"]]
        a0 = archived["arms"]["B0"]["numbering"]
        a1 = frozen_actor(v141,freeze_anchor,sid)
        anchors=[n.anchor,*a1["alternatives"]]
        history = previous[sid]["B0"]
        base_score=score(points,a0,reference,structure,anchor_ref,oracle)
        if json_value(base_score["domains"])!=history["score"]["domains"]:
            raise ValueError("Frozen A1 baseline scoring changed")
        base_levels=maps(points,a0)[0]
        baseline={k:oracle.target&(levels==reference["owner"]) for k,levels in [("A1",base_levels),("R2",saved["R2"])]}
        options = [{**h,"labels":h["completed"]} for h in pool]
        best = whole_case_oracle(points,options,reference,oracle)["best"]
        if (best["target_correct"] if best else 0)!=history["post_pool"]:
            raise ValueError("Archived completed Candidate-Pool Oracle changed")
        cache = {}
        def record(i):
            if i not in cache:
                if i is None:
                    result=a0
                else:
                    h=pool[i]
                    result=n.apply([h],[],0.,setup["policy"][1],anchor=anchors[h["anchor_index"]],
                                   anchors=[*n.anchors,*anchors[1:]])
                    if labels_of(result)!={int(k):v for k,v in h["completed"].items()}:
                        raise ValueError("Selected previously established completed map changed")
                levels=maps(points,result)[0]
                good=oracle.target&(levels==reference["owner"])
                measures=base_score if i is None else score(points,result,reference,structure,anchor_ref,oracle)
                cache[i]=({"score":measures,"accepted":i is not None,"index":i,
                           "transitions":{k:{"preserved":int((v&good).sum()),"damaged":int((v&~good).sum()),
                                             "gained":int((~v&good).sum())} for k,v in baseline.items()}},levels)
            return cache[i]
        predictions={"O0":None,**chosen["chosen"]}
        rows[sid]={"O3":best,"candidate_count":len(pool),"perfect":int(oracle.mask.sum()),
                   "arms":{a:record(i)[0] for a,i in predictions.items()}}
        if sid in REVIEW:
            emit(out/"numbering_review"/f"{sid}.npz",xyz_mm=points["xyz_mm"],vertex_index=oracle.indices,
                 membership=points["membership"],semantic=points["semantic"],A1=base_levels,
                 ideal=record(predictions["O1"])[1],observed=record(predictions["O1-observed"])[1],
                 best_available=record(best["candidate_index"])[1] if best else np.zeros_like(base_levels),
                 target=oracle.target,reference_level=np.where(oracle.target,reference["owner"],0))
        n.clear()
        print(role,sid,{a: record(predictions[a])[0]["score"]["domains"]["target_semantic"]["correct"]
                        for a in ("O0","O1","O1-observed")},history["post_pool"],flush=True)
    receipt(folder/"evaluation.json",{"cases":rows,"freeze_sha256":file_sha256(folder/"freeze.json")})


def aggregate(out):
    development = {sid:r for i in range(4) for sid,r in sealed(out/"oracle"/f"fold-{i}"/"evaluation.json")["cases"].items()}
    groups={"D28":development, **{role:sealed(out/"oracle"/role/"evaluation.json")["cases"]
                                 for role in ("calibration","retrospective")}}
    all_rows = {}
    for group, rows in groups.items():
        base = {s:r["arms"]["O0"]["score"] for s,r in rows.items()}
        totals = {}
        for arm in next(iter(rows.values()))["arms"]:
            cases={s:r["arms"][arm]["score"] for s,r in rows.items()}
            totals[arm]={"metrics":summary(cases),"paired":paired_targets(cases,base,seed=1500)["target_overall"],
                         "accepted":sum(r["arms"][arm]["accepted"] for r in rows.values()),
                         "retained":sum(not r["arms"][arm]["accepted"] for r in rows.values()),
                         "transitions":{b:{k:sum(r["arms"][arm]["transitions"][b][k] for r in rows.values())
                                           for k in ("preserved","gained","damaged")} for b in ("A1","R2")}}
        all_rows[group]={"arms":totals,"cases":rows,
                         "pool":sum(r["O3"]["target_correct"] if r["O3"] else 0 for r in rows.values()),
                         "perfect":sum(r["perfect"] for r in rows.values())}
    receipt(out/"oracle_results.json",all_rows)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("root",type=Path)
    a.add_argument("out",type=Path)
    a.add_argument("role",choices=("D28","calibration","retrospective","aggregate"))
    a.add_argument("fold",type=int,nargs="?")
    args=a.parse_args()
    if args.role=="aggregate":
        aggregate(args.out)
    else:
        evaluate(args.root,args.out,args.role,args.fold)
