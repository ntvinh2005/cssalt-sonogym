"""Isolate landmark uncertainty and omitted support on frozen numbering candidates."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, json_value, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v13_data import reference_data
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v131_run import cluster_score
from .stage1_landmark_v134a_evaluate import perfect_mask, score, whole_case_oracle
from .stage1_landmark_v134b_rules import Numbering
from .stage1_landmark_v138_graph import cohorts, items
from .stage1_landmark_v138_run import config, measured
from .stage1_landmark_v141 import ARM, directories
from .stage1_landmark_v142 import frozen_actor, labels_of
from .stage1_landmark_v143 import compare
from .stage1_landmark_v150_oracle import (
    AXES, GAIN, MAX_COST, MIN_FAMILIES, landmark_arms, l5_costs, role_path, select_replacement,
)

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v15_1/protocol.json")
STAGES = ("fold-0","fold-1","fold-2","fold-3","calibration","retrospective")
SOURCE = "stage1-model-b-v15-0-20261209"
EXPECTED = {"D28":(30353,34023,31937,33509), "calibration":(5928,6268,5930,6097),
            "retrospective":(11609,14083,12264,13428)}


def comparability(info, omit):
    if info is None:
        return ["baseline or no comparison"]
    failed = []
    for condition, reason in (
        (not info["shift"],"no nonzero shift"),
        (info["relative_agreement"]<.75,"relative agreement below 75%"),
        (info["dominant_fraction"]<.80,"dominant shift below 80%"),
        (info["shared_support"]<.60,"shared reliability below 60%"),
        (info["groups"]<2,"fewer than two shared groups"),
        (omit and info["omitted_fraction"]>.25,"omitted reliability above 25%"),
    ):
        if condition:
            failed.append(reason)
    return failed


def point_costs(pool, selected, observations, offsets, center, extent):
    families = [l5_costs(h,observations,center,extent,offsets)[0] for h in pool]
    return [tuple(sorted(families[selected].keys()&cost.keys())) for cost in families],families


def breakpoints(axis, pool, indices, obs, offsets, common):
    """All kinks of the existing absolute residual on one axis."""
    points = []
    for i in indices:
        for cid,level in pool[i]["labels"].items():
            r = obs[cid]
            family = str(r["part"])
            if level!=5 or family not in common or r["point_count"]<4 or r["reliability"]<.12:
                continue
            middle = r["median"][axis]
            offset = offsets[family]["median_mm"][axis]
            # The lateral input already uses unsigned distance to the center.
            points.extend([middle-offset,middle,middle+offset] if axis==1 else [middle-offset])
    return np.unique(points)


def extrema(pool, selected, i, obs, offsets, center, extent, radius, common, families):
    target = pool[i]
    candidate_cost = np.mean([families[i][p] for p in common])
    point_gain = np.mean([families[selected][p]-families[i][p] for p in common])
    gain, worst = point_gain, candidate_cost
    for axis,r in enumerate(radius):
        if not r:
            continue
        lo,hi = center[axis]-r, center[axis]+r
        kinks = breakpoints(axis,pool,(selected,i),obs,offsets,common)
        q = np.unique(np.r_[lo,hi,kinks[(lo<kinks)&(kinks<hi)]])
        values = []
        for x in q:
            point = center.copy()
            point[axis] = x
            base = l5_costs(pool[selected],obs,point,extent,offsets)[0]
            other = l5_costs(target,obs,point,extent,offsets)[0]
            values.append([np.mean([base[p]-other[p] for p in common]),np.mean([other[p] for p in common])])
        values = np.asarray(values)
        gain += values[:,0].min()-point_gain
        worst += values[:,1].max()-candidate_cost
    return float(gain),float(worst)


def study_settings():
    spec = read_json(PROTOCOL)["settings"]
    x = [0,2,-2,5,-5,10,-10,15,-15]
    assert x==spec["center_bias_mm"] and (GAIN,MAX_COST)==(spec["min_gain"],spec["max_candidate_cost"])
    centers = {"ideal":[0,0,0]}
    for i,axis in enumerate(AXES):
        for v in x[1:]:
            centers[f"{axis}/{v:+}"] = (np.eye(3,dtype=int)[i]*v).tolist()
    for i,d in enumerate(spec["combined_centers_mm"],1):
        centers[f"combined/{i}"] = d
    settings = {}
    for key,delta in centers.items():
        for arm in ("U0","U1"):
            settings[f"{arm}/{key}"] = (arm, key, delta, [0,0,0])
        for r in spec["radii_mm"]:
            for arm in ("U2","U3"):
                settings[f"{arm}/{key}/longitudinal/{r}"] = (arm,key,delta,[r,0,0])
        if key=="ideal" or key.startswith("combined/"):
            for r in spec["combined_box_radii_mm"]:
                for arm in ("U2","U3"):
                    settings[f"{arm}/{key}/box/{r}"] = (arm,key,delta,[r,r,r])
    return settings


def cohort(stage):
    return ("D28",int(stage[-1])) if stage.startswith("fold-") else (stage,None)


def load_stage(root, stage):
    role,index = cohort(stage)
    release = role_path(root,role,index)
    base,path,_ = directories(root,role,index)
    old = root/SOURCE/"oracle"/stage
    setup = sealed(path/"S2/configuration.json")
    ctx = sealed(old/"freeze.json")
    check(root/SOURCE/"visual_review.json",ctx["review_sha256"])
    freeze = sealed(release/"actor_freeze.json")
    check(release/"actor_freeze.json",ctx["source_sha256"])
    return role,base,path,old,setup,ctx,release,freeze


def load_actor(root,sid,state):
    _,base,_,old,setup,ctx,release,freeze = state
    diagnostic = old/"diagnostic"/f"{sid}.json"
    check(diagnostic,ctx["actors"][sid])
    past = sealed(diagnostic)
    card = frozen_actor(release,freeze,sid)
    check(release/"actor"/f"{sid}.json",past["source_sha256"])
    n = Numbering(measured(base,sid,ARM),setup["prior"],*config())
    pool = [{**h,**{k:{int(i):v for i,v in h[k].items()} for k in ("labels","completed")}} for h in card["pool"]]
    selected = card["arms"]["B0"]["selected"]
    region = sealed(root/SOURCE/"observability"/sid/"inventory.json")
    return n,pool,selected,region,past,card


def score_case(root, sid, state, loaded, args):
    role,base,path,old,setup,_,_,_ = state
    n,pool,_,_,_,card = loaded
    a1_all = root/"stage1-model-b-v14-1-20261208"/old.name
    anchors = [n.anchor,*frozen_actor(a1_all,sealed(a1_all/"actor_freeze.json"),sid)["alternatives"]]
    p = base/"graph"/sid/"prediction.npz"
    check(p,card["prediction_sha256"])
    actor = npz(p)
    ref = reference_data(args)
    oracle = perfect_mask(actor,ref)
    saved = npz(path/"S2/evaluator"/f"{sid}.npz")
    for lhs,rhs in ((oracle.indices,saved["vertex_index"]),(oracle.target,saved["target"]),
                    (oracle.membership,saved["membership"])):
        np.testing.assert_array_equal(lhs,rhs)
    structure = cluster_score(actor,ref)
    anchor_ref = sealed(p.with_name("evaluation.json"))["fitting"]["reference_edge"]
    initial = card["arms"]["B0"]["numbering"]
    old_levels = maps(actor,initial)[0]
    correct = {k:oracle.target&(levels==ref["owner"]) for k,levels in (("A1",old_levels),("R2",saved["R2"]))}
    cache = {}

    def record(index):
        if index not in cache:
            result = initial
            if index is not None:
                h = pool[index]
                result = n.apply([h],[],0.,setup["policy"][1],anchor=anchors[h["anchor_index"]],
                                 anchors=[*n.anchors,*anchors[1:]])
                if labels_of(result)!=h["completed"]:
                    raise ValueError("Frozen completed map changed")
            levels = maps(actor,result)[0]
            good = oracle.target & (levels==ref["owner"])
            cache[index] = ({"score":score(actor,result,ref,structure,anchor_ref,oracle),
                             "transitions":{k:{"preserved":int((v&good).sum()),"damaged":int((v&~good).sum()),
                                               "gained":int((~v&good).sum())} for k,v in correct.items()}},levels)
        return cache[index]
    return actor,ref,oracle,record


def reproduce(root,out,stage):
    state = load_stage(root,stage)
    role,_,_,old,_,ctx,_,_ = state
    archive,_,_ = cohorts(root)
    original = sealed(old/"evaluation.json")["cases"]
    rows = {}
    for sid,_,_,_,args in items(root,archive,role,ctx["validation"]):
        loaded = load_actor(root,sid,state)
        n,pool,selected,region,past,_ = loaded
        matches = [None if selected is None or i==selected else compare(n,pool[selected],h,[])
                   for i,h in enumerate(pool)]
        if json_value(matches)!=past["comparability"] or selected!=past["baseline_selected"]:
            raise ValueError(f"{sid}: archived comparability or selection changed")
        by_gate = [not comparability(z,True) for z in matches]
        for a,location in landmark_arms(region,past["observed"]).items():
            i,trace = select_replacement(pool,selected,by_gate,n.by_id,ctx["offsets"],location)
            if i!=past["chosen"][a] or json_value(trace)!=past["details"][a]:
                raise ValueError(f"{sid}: V15.0 point verification changed at {a}")
        actor,ref,oracle,record = score_case(root,sid,state,loaded,args)
        best = whole_case_oracle(actor,[{**h,"labels":h["completed"]} for h in pool],ref,oracle)["best"]
        if (int(oracle.mask.sum())!=original[sid]["perfect"] or json_value(best)!=original[sid]["O3"]):
            raise ValueError(f"{sid}: frozen ceiling changed")
        for a,i in {"O0":None,**past["chosen"]}.items():
            v,_ = record(i)
            saved = original[sid]["arms"][a]
            if any(json_value(v[key])!=saved[key] for key in ("score","transitions")):
                raise ValueError(f"{sid}: locked evaluator changed at {a}")
        if past["chosen"]["O1"] is not None:
            raise ValueError(f"{sid}: ideal O1 differs from A1")
        rows[sid] = {"qualified":int(oracle.target.sum()),"A1":original[sid]["arms"]["O0"]["score"]["domains"]["target_semantic"]["correct"],
                     "pool":best["target_correct"] if best else 0,"perfect":int(oracle.mask.sum()),
                     "archived_evaluation_sha256":file_sha256(old/"evaluation.json")}
        n.clear()
        print("reproduced",stage,sid,flush=True)
    receipt(out/"reproduction"/f"{stage}.json",rows)


def check_reproduction(out,root):
    total = {k:Counter() for k in EXPECTED}
    files = {}
    for stage in STAGES:
        p=out/"reproduction"/f"{stage}.json"
        for row in sealed(p).values():
            total[cohort(stage)[0]].update({k:row[k] for k in ("A1","qualified","pool","perfect")})
        files[stage]=file_sha256(p)
    for k,values in EXPECTED.items():
        if tuple(total[k][f] for f in ("A1","qualified","pool","perfect"))!=values:
            raise ValueError(f"{k}: V15.0 totals differ")
    old=sealed(root/SOURCE/"oracle_results.json")
    for displacement in (10,15):
        z=old["retrospective"]["cases"]["s0344"]["arms"][f"O2/cranial/+{displacement}"]["score"]
        if z["domains"]["target_semantic"]["correct"]!=3:
            raise ValueError("s0344 error arm differs")
    s1391 = sealed(root/SOURCE/"oracle/fold-1/diagnostic/s1391.json")
    if (abs(s1391["details"]["O1"]["scores"][14]["gain"]-1.730388517525422)>1e-12 or
            abs(s1391["comparability"][14]["omitted_fraction"]-.25092964715574023)>1e-12):
        raise ValueError("s1391 rejection differs")
    receipt(out/"reproduction.json",{"cohorts":total,"source_sha256":file_sha256(root/SOURCE/"oracle_results.json"),"receipts":files})


def choose(pool, values, failures):
    admitted = [(i, gain, cost) for i,(gain,cost) in values.items()
                if not failures[i] and gain>=GAIN and cost<=MAX_COST]
    return max(admitted,key=lambda t:(t[1],-t[2],pool[t[0]]["score"]))[0] if admitted else None


def maps_difference(original, candidate, key):
    a,b = original[key],candidate[key]
    return {"baseline_only":sorted(a.keys()-b.keys()),"alternative_only":sorted(b.keys()-a.keys()),
            "shared":sorted(a.keys()&b.keys()),"changed":{i:[a[i],b[i]] for i in a.keys()&b.keys() if a[i]!=b[i]}}


def support_details(n,pool,selected,indices,actor):
    if selected is None:
        return {}
    baseline=pool[selected]
    summaries={}
    observations={}
    for i in sorted(indices):
        h=pool[i]
        raw=maps_difference(baseline,h,"labels")
        completed=maps_difference(baseline,h,"completed")
        for field in ("baseline_only","alternative_only","shared"):
            observations.update({k:n.by_id[k] for k in raw[field]+completed[field]})
        groups={}
        for level in range(1,6):
            ids=[k for k in raw["baseline_only"] if baseline["labels"][k]==level]
            if ids:
                z=[n.by_id[k] for k in ids]
                groups[level]={"clusters":ids,"families":sorted({r["part"] for r in z}),
                               "tracks":sorted({r["track"] for r in z if r["track"]}),
                               "center_span_mm":float(np.ptp([r["s_common"] for r in z])),
                               "reliability":sum(r["reliability"] for r in z)}
        summaries[i]={"raw":raw,"completed":completed,"omitted_groups":groups,
                      "anchor_index":[baseline["anchor_index"],h["anchor_index"]]}
    details={k:{**{f:r[f] for f in ("median","extent","s_common","point_count","part","track","reliability","confidence","lanes","frames")},
                "mean_semantic_probabilities":actor["probability"][actor["membership"]==k].mean(0)}
             for k,r in observations.items()}
    return {"candidates":summaries,"clusters":details}


def select(root,out,stage):
    reproduction=sealed(out/"reproduction.json")
    check(out/"reproduction"/f"{stage}.json",reproduction["receipts"][stage])
    check(PROTOCOL,file_sha256(out/"protocol.json"))
    state = load_stage(root,stage)
    _,base,_,_,_,ctx,_,_ = state
    settings=study_settings()
    folder=out/"selection"/stage
    hashes={}
    for sid in ctx["validation"]:
        n,pool,selected,region,past,card = load_actor(root,sid,state)
        score_cache, common_cache, selected_indices = {},{},set()
        checks = {gate:[comparability(info,gate) for info in past["comparability"]] for gate in (True,False)}
        ideal = landmark_arms(region,True)["O1"]
        decisions, traces = {},{}
        for key,(arm,center,delta,radius) in settings.items():
            score_key=f"{center}/{','.join(map(str,radius))}"
            if ideal is not None and selected is not None and score_key not in score_cache:
                origin = ideal[0]+delta
                extent = ideal[1]
                if center not in common_cache:
                    common_cache[center] = point_costs(pool,selected,n.by_id,ctx["offsets"],origin,extent)
                common,terms = common_cache[center]
                values = {}
                for i in range(len(pool)):
                    if len(common[i])>=MIN_FAMILIES and not checks[False][i]:
                        values[i]=extrema(pool,selected,i,n.by_id,ctx["offsets"],origin,extent,radius,common[i],terms)
                score_cache[score_key]=values
                traces[score_key] = {i:{"gain":g,"cost":c,"families":common[i]}
                                     for i,(g,c) in values.items()}
            values=score_cache.get(score_key,{})
            gated = arm in ("U0","U2")
            index=choose(pool,values,checks[gated])
            if index is not None:
                selected_indices.add(index)
            if arm=="U1":
                selected_indices.update(i for i,(g,c) in values.items() if g>=GAIN and c<=MAX_COST)
            decisions[key] = index
        # Radius zero preserves the point-estimate tie break under either support rule.
        for center in {q[1] for q in settings.values()}:
            for arm,robust in (("U0","U2"),("U1","U3")):
                if decisions[f"{arm}/{center}"]!=decisions[f"{robust}/{center}/longitudinal/0"]:
                    raise ValueError("Zero radius changed the point result")
            archive_key = "O1" if center=="ideal" else f"O2/{center}"
            if archive_key in past["chosen"] and decisions[f"U0/{center}"]!=past["chosen"][archive_key]:
                raise ValueError("U0 differs from locked V15.0")
        data=base/"graph"/sid/"prediction.npz"
        check(data,card["prediction_sha256"])
        # Fixed exclusions and the two numerical thresholds explain every rejection.
        families=(point_costs(pool,selected,n.by_id,ctx["offsets"],*ideal)[0]
                  if ideal is not None and selected is not None else [() for h in pool])
        groups = support_details(n,pool,selected,selected_indices,npz(data)) if selected_indices else {}
        target=folder/f"{sid}.json"
        receipt(target,{"decisions":decisions,"scores":traces,"comparability":past["comparability"],
                        "eligible_by_family":[list(f) for f in families],"support":groups,
                        "observed":past["observed"],"baseline":selected,"candidate_scores":[h["score"] for h in pool],
                        "reference_region":region["reference_support"],"source_sha256":past["source_sha256"]})
        hashes[sid]=file_sha256(target)
        n.clear()
        print("sealed selection",stage,sid,len(selected_indices),flush=True)
    receipt(folder/"freeze.json",{"cases":hashes,"protocol_sha256":file_sha256(PROTOCOL),
                                  "v150_freeze_sha256":file_sha256(state[3]/"freeze.json")})


def seal_selections(out):
    expected=file_sha256(out/"protocol.json")
    files={}
    for stage in STAGES:
        p=out/"selection"/stage/"freeze.json"
        if sealed(p)["protocol_sha256"]!=expected:
            raise ValueError("Selection protocol differs from preregistration")
        files[stage]=file_sha256(p)
    receipt(out/"selection_freeze.json",{"stages":files,"protocol_sha256":expected})


def evaluate(root,out,stage):
    state = load_stage(root,stage)
    role,_,_,old,_,ctx,_,_ = state
    root_stamp=sealed(out/"selection_freeze.json")
    stage_path=out/"selection"/stage/"freeze.json"
    check(stage_path,root_stamp["stages"][stage])
    stamp=sealed(stage_path)
    previous=sealed(old/"evaluation.json")["cases"]
    archive,_,_ = cohorts(root)
    rows={}
    for sid,_,_,_,args in items(root,archive,role,ctx["validation"]):
        selection_path=stage_path.parent/f"{sid}.json"
        check(selection_path,stamp["cases"][sid])
        chosen=sealed(selection_path)
        loaded=load_actor(root,sid,state)
        n,pool,selected,_,_,_=loaded
        actor,ref,oracle,record=score_case(root,sid,state,loaded,args)
        indices=sorted({i for i in chosen["decisions"].values() if i is not None})
        old_case=previous[sid]
        indices_to_score=set(indices)|{int(i) for i in chosen["support"].get("candidates",{})}
        if sid in ("s1391","s0344","s1123","s1372","s1233"):
            indices_to_score.add(old_case["O3"]["candidate_index"])
        result={"A1":record(None)[0],**{str(i):record(i)[0] for i in sorted(indices_to_score)}}
        reference_support={}
        for cid in chosen["support"].get("clusters",{}):
            at = actor["membership"] == int(cid)
            support=at & oracle.target
            case_correct={}
            for i in indices:
                case_correct[i]=int(np.sum(support&(record(i)[1]==ref["owner"])))
            reference_support[cid]={"qualified":int(support.sum()),
                   "qualified_level_counts":dict(Counter(ref["owner"][support].tolist())),
                   "all_reference_level_counts":dict(Counter(ref["owner"][at].tolist())),
                   "A1_correct":int(np.sum(support&(record(None)[1]==ref["owner"]))),
                   "selected_correct":case_correct}
        for v in result.values():
            if v["score"]["domains"]["target_semantic"]["correct"]>old_case["O3"]["target_correct"]:
                raise ValueError("Replacement exceeds the frozen candidate ceiling")
        rows[sid]={"evaluated_maps":result,"candidate_ceiling":old_case["O3"]["target_correct"],
                   "perfect":old_case["perfect"],"cluster_reference":reference_support}
        if indices:
            emit(out/"review"/"measured"/f"{sid}.npz",xyz_mm=actor["xyz_mm"],vertex_index=actor["vertex_index"],
                 membership=actor["membership"],A1=record(None)[1],target=oracle.target,
                 reference_level=np.where(oracle.target,ref["owner"],0),
                 **{f"candidate_{i+1}":record(i)[1] for i in indices})
        n.clear()
        print("scored",stage,sid,indices,flush=True)
    receipt(out/"evaluator"/f"{stage}.json",rows)
