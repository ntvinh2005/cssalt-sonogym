"""Estimate anatomical pair relationships from frozen fitting memberships."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import rankdata

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v13_data import reference_data, scenes, source
from .stage1_landmark_v131_evaluate import reference_domains
from .stage1_landmark_v131_run import case_context, original_case
from .stage1_landmark_v132_rules import correction, descriptors
from .stage1_landmark_v132_run import parameters

NAMES = ("TP", "SAP", "SP")
FEATURES = ("longitudinal_mm", "lateral_mm", "posterior_mm", "log_mean_longitudinal_extent")
MODES = {"longitudinal": 1, "lateral": 2, "3d": 3, "extent": 4}
SCALE_FLOORS = np.array([2.8, 3.2, 2.6, .18])


def _side(row):
    track = row.get("track")
    if track in ("TP-A", "TP-B", "SAP-A", "SAP-B"):
        return track[-1]
    return row.get("geometric_side")


def _ordered(first, second):
    def key(r):
        return (r["part"], _side(r) or "", r["s_common"], r["median"][1], r["median"][2])

    return (first, second) if key(first) <= key(second) else (second, first)


def _relation(first, second):
    a, b = (NAMES[row["part"]] for row in (first, second))
    sa, sb = _side(first), _side(second)
    if a == b:
        if a == "SP" or (sa and sa == sb):
            return f"within_{a}", "within_track"
        if sa and sb:
            return f"bilateral_{a}", "bilateral"
        return f"side_uncertain_{a}", "same_family"
    if b == "SP":
        return f"{a}_SP", "lateral_midline"
    relation = "uncertain_side" if not (sa and sb) else "same_side" if sa == sb else "opposite_side"
    return f"TP_SAP_{relation}", "TP_SAP"


def pair_features(first, second):
    """Represent displacement in the measured frame and reflect homologous sides."""
    first, second = _ordered(first, second)
    relation, pool = _relation(first, second)
    side = _side(first)
    s0, y0, z0 = np.asarray(first["median"], dtype=float)
    s1, y1, z1 = np.asarray(second["median"], dtype=float)
    d0 = y0 - first["local_midline_mm"]
    d1 = y1 - second["local_midline_mm"]
    reflect = -1. if side == "B" else 1.
    longitudinal = float(s1-s0)
    lateral = reflect*float(d1-d0)
    posterior = float(z1-z0)
    e0 = max(1., float(first["spread_mm"]))
    e1 = max(1., float(second["spread_mm"]))
    return {
        "ids": [first["id"], second["id"]],
        "relation": relation,
        "pool": pool,
        "vector": [longitudinal,lateral,posterior,float(np.log1p((e0+e1)/16.))],
        "distance_mm": float(np.linalg.norm([longitudinal,lateral,posterior])),
        "common_gap_mm": float(abs(second["s_common"]-first["s_common"])),
        "extent_ratio": max(e0,e1)/min(e0,e1),
        "longitudinal_overlap_mm": max(0., min(s1+e1/2,s0+e0/2)-max(s1-e1/2,s0-e0/2)),
        "min_measured_points": min(first["point_count"],second["point_count"]),
    }


def weighted_median(values, weights):
    """Compute a column-wise weighted median with deterministic ties."""
    order = np.argsort(values,axis=0,kind="stable")
    sorted_values = np.take_along_axis(values,order,axis=0)
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights,axis=0)
    total = cumulative[-1]
    at_midpoint = np.isclose(cumulative,total/2,rtol=1e-12,atol=1e-12)
    index = np.argmax((cumulative>=total/2)|at_midpoint,axis=0)
    midpoint = at_midpoint[index,np.arange(values.shape[1])] & (index+1 < len(values))
    step = np.minimum(index+1,len(values)-1)
    found = sorted_values[index,np.arange(values.shape[1])]
    return np.where(midpoint,(found+sorted_values[step,np.arange(values.shape[1])])/2,found)


def _profile(records):
    counts = Counter(r["anatomy"] for r in records)
    weights = np.array([1./counts[r["anatomy"]] for r in records])
    values = np.array([r["vector"] for r in records])
    center = weighted_median(values,weights)
    scale = np.maximum(SCALE_FLOORS,1.4826*weighted_median(abs(values-center),weights))
    shape = np.array([[r[k] for k in ("distance_mm","extent_ratio","longitudinal_overlap_mm","min_measured_points")]
                     for r in records])
    return {"center":center.tolist(), "scale":scale.tolist(), "pairs":len(records), "anatomies":len(counts),
            "shape_median":weighted_median(shape,weights).tolist()}


def _scope(record):
    group = record["category"]
    if group == "same":
        return group
    return group + ("_cranial" if record["vector"][0]>=0 else "_caudal")


def fit_records(records):
    """Estimate diagonal robust densities with equal weight per fitting anatomy."""
    relations, pools, global_groups = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in records:
        scope = _scope(r)
        relations[r["relation"],scope].append(r)
        pools[r["pool"],scope].append(r)
        global_groups[scope].append(r)
    tables = {}
    pool_tables = {}
    for (pool,scope), group in pools.items():
        pool_tables.setdefault(pool,{})[scope] = _profile(group)
    global_tabs = {scope:_profile(group) for scope,group in global_groups.items()}
    for (relation,scope),group in relations.items():
        profile = _profile(group)
        pool = pool_tables[group[0]["pool"]][scope]
        mixed = min(.50,max(0.,(6-profile["anatomies"])/10))
        profile["scale"] = (np.asarray(profile["scale"])*(1-mixed)+np.asarray(pool["scale"])*mixed).tolist()
        profile["scale_pool_weight"] = mixed
        tables.setdefault(relation,{})[scope] = profile
    return {"relations":tables,"pool":pool_tables,"global":global_tabs}


def _components(relation, pool, priors, category):
    modes = ("same",) if category=="same" else (category+"_cranial",category+"_caudal")
    return [cohort[scope] for scope in modes
            if (cohort := next((table for table in (priors["relations"].get(relation,{}),
                  priors["pool"].get(pool,{}),priors["global"]) if scope in table),None)) is not None]


def _density(values, components):
    if not components:
        return np.full(len(values),-np.inf)
    dim = values.shape[1]
    centers = np.array([m["center"][:dim] for m in components])
    scales = np.array([m["scale"][:dim] for m in components])
    standardized = (values[:,None,:]-centers[None,:,:])/scales
    log_density = -(np.log1p(standardized**2)+np.log(scales)).sum(axis=2)
    return (logsumexp(log_density,axis=1)-np.log(len(components)))/dim


def score_vectors(vectors, relation, pool, priors, feature_mode="3d"):
    """Return comparable same-level and adjacent-level robust costs."""
    values = np.asarray(vectors,dtype=float)[:,:MODES[feature_mode]]
    same = _components(relation,pool,priors,"same")
    adjacent = _components(relation,pool,priors,"adjacent")
    if not same or not adjacent:
        raise ValueError(f"Missing same-level or adjacent-level fitting evidence for {relation}")
    return -_density(values,same), -_density(values,adjacent), same[0]


def pair_evidence(first, second, priors, feature_mode="3d"):
    """Describe an actor-visible pair without using anatomy identity or reference metadata."""
    obs = pair_features(first,second)
    same, adjacent, expected = score_vectors([obs["vector"]],obs["relation"],obs["pool"],priors,feature_mode)
    values = np.asarray([obs["vector"]],dtype=float)[:,:MODES[feature_mode]]
    nearest = max(_components(obs["relation"],obs["pool"],priors,"adjacent"),
                  key=lambda item:float(_density(values,[item])[0]))
    return {"relation":obs["relation"], "displacement_mm":obs["vector"][:3],
            "expected_mm":expected["center"][:3], "expected_scale_mm":expected["scale"][:3],
            "expected_adjacent_mm":nearest["center"][:3],
            "same_cost":float(same[0]), "adjacent_cost":float(adjacent[0]),
            "score":float(adjacent[0]-same[0]), "same_track":obs["pool"]=="within_track",
            "extent_ratio":obs["extent_ratio"], "fitting_anatomies":expected["anatomies"],
            "ordered_ids":obs["ids"]}


def collect(rows, actor, ref, sid, anchor):
    """Use qualified owner and part consensus only to construct fitting targets."""
    membership = actor["membership"]
    qualified = reference_domains(ref)["target_semantic"]
    owners = {}
    eligible = []
    for row in rows:
        at = qualified & (membership == row["id"])
        observations = ref["owner"][at]
        count = np.bincount(observations,minlength=6)
        owner = int(count.argmax())
        same_part = np.count_nonzero(ref["part"][at]==row["part"])
        if owner and len(observations)>=3 and count[owner]>=.85*len(observations) and same_part>=.85*len(observations):
            owners[row["id"]] = owner
            eligible.append(row)
    result = []
    for first, second in combinations(eligible,2):
        features=pair_features(first,second)
        delta=abs(owners[first["id"]]-owners[second["id"]])
        category = "same" if delta==0 else "adjacent" if delta==1 else "distant"
        result.append({**features,"category":category,"anatomy":sid})
    start = {}
    if anchor["valid"]:
        for level in range(1,6):
            owned = [r for r in eligible if owners[r["id"]]==level]
            parts = {}
            for part,name in enumerate(NAMES):
                family = [r for r in owned if r["part"]==part]
                if not family:
                    continue
                by_track = defaultdict(list)
                for row in family:
                    by_track[row["track"]].append(row)
                best = [max(track,key=lambda r:r["reliability"]) for track in by_track.values()]
                parts[name] = float(np.median([r["s_common"] for r in best])-anchor["s"])
            if parts:
                start[str(level)] = {**parts,"consensus":float(np.median(list(parts.values())))}
    return result,start,len(eligible)


def _classification(positive, scores):
    positive=np.asarray(positive,dtype=bool)
    scores=np.asarray(scores,dtype=float)
    predict=scores>0.
    tp=int(np.count_nonzero(predict&positive))
    fp=int(np.count_nonzero(predict&~positive))
    fn=int(np.count_nonzero(~predict&positive))
    tn=int(np.count_nonzero(~predict&~positive))
    p, n = tp+fn, tn+fp
    auc = float((rankdata(scores)[positive].sum()-p*(p+1)/2)/(p*n)) if p and n else None
    return {"same_pairs":p,"adjacent_pairs":n,"tp":tp,"fp":fp,"tn":tn,"fn":fn,
            "accuracy":(tp+tn)/(p+n) if p+n else None,"precision":tp/(tp+fp) if tp+fp else None,
            "recall":tp/p if p else None,
            "balanced_accuracy":.5*(tp/p+tn/n) if p and n else None, "auc":auc}


def discrimination(records, spacing, bootstrap=10000):
    """Hold out complete fitting anatomies and compare each geometric feature set."""
    roster = sorted({r["anatomy"] for r in records})
    modes = ("V13.2 longitudinal radius",*MODES)
    stores = {name:defaultdict(dict) for name in modes}
    for sid in roster:
        train = [r for r in records if r["anatomy"]!=sid]
        held = [r for r in records if r["anatomy"]==sid and r["category"]!="distant" and
                not r["relation"].startswith("within_")]
        model = fit_records(train)
        by_group=defaultdict(list)
        for row in held:
            by_group[row["relation"],row["pool"]].append(row)
        for (relation,pool),grp in by_group.items():
            for mode in modes:
                if mode==modes[0]:
                    margin = [.33*spacing-r["common_gap_mm"] for r in grp]
                else:
                    same,adjacent,_=score_vectors([r["vector"] for r in grp],relation,pool,model,mode)
                    margin = adjacent-same
                for row, score in zip(grp,margin,strict=True):
                    stores[mode][sid][tuple(row["ids"])] = (row["category"]=="same",float(score),row)
    results={}
    rng=np.random.default_rng(133)
    for mode in modes:
        results[mode] = {}
        for label,radius in (("all_adjacent",np.inf),("local_1p35_spacing",1.35*spacing)):
            by_case={}
            per_relation=defaultdict(list)
            pooled=[]
            for sid,rows in stores[mode].items():
                take=[p for p in rows.values() if p[2]["common_gap_mm"]<=radius]
                if take:
                    by_case[sid]=_classification([p[0] for p in take],[p[1] for p in take])
                    pooled.extend(take)
                    for tup in take:
                        per_relation[tup[2]["relation"]].append(tup)
            auc=np.asarray([r["auc"] for r in by_case.values() if r["auc"] is not None])
            bootstrap_auc=auc[rng.integers(0,len(auc),(bootstrap,len(auc)))].mean(axis=1) if len(auc) else []
            results[mode][label] = {"case":by_case,
                "pooled":_classification([p[0] for p in pooled],[p[1] for p in pooled]),
                "anatomy_mean_auc":float(np.mean(auc)) if len(auc) else None,
                "anatomy_auc_interval":np.quantile(bootstrap_auc,[.025,.975]).tolist() if len(auc) else None,
                "anatomies_with_both_classes":len(auc),
                "relation_pooled":{k:_classification([p[0] for p in v],[p[1] for p in v])
                                   for k,v in per_relation.items()}}
    paired={}
    for label in ("all_adjacent","local_1p35_spacing"):
        baseline=results[modes[0]][label]["case"]
        for mode in MODES:
            with_feature=results[mode][label]["case"]
            d=np.array([with_feature[k]["auc"]-baseline[k]["auc"] for k in roster
                        if k in with_feature and k in baseline and baseline[k]["auc"] is not None])
            boot=d[rng.integers(0,len(d),(bootstrap,len(d)))].mean(axis=1) if len(d) else []
            paired[f"{label}/{mode}"]={"anatomies":len(d),"macro_auc_difference":float(d.mean()) if len(d) else None,
                                     "paired_interval":np.quantile(boot,[.025,.975]).tolist() if len(d) else None}
    return {"modes":results,"paired_auc_differences_vs_v132":paired,"bootstrap_seed":133,"bootstrap_draws":bootstrap,
            "role":"fitting only","held_groups":roster,"includes_within_track_duplicates":False}


def _start_profiles(samples):
    result={}
    for level in map(str,range(1,6)):
        result[level]={}
        for name in (*NAMES,"consensus"):
            data=np.array([levels[level][name] for levels in samples.values()
                           if level in levels and name in levels[level]])
            if len(data):
                center=float(np.median(data))
                result[level][name]={"median_mm":center,
                                     "scale_mm":max(5.,float(1.4826*np.median(abs(data-center)))),
                                     "anatomies":len(data)}
    return result


def fit(root,out):
    cfg,original,fit,_=parameters(root)
    prior=fit["prior"]
    records=[]
    starts={}
    counts={}
    refs={}
    for item in scenes(root,"fitting"):
        sid, _, _, actors, args = item
        x, visits = case_context(item,original)
        _, old, rows, _ = original_case(x,visits,actors["J0"],original,prior,fit["old_margin"])
        rows=descriptors(rows,prior,cfg)
        ref=reference_data(args)
        anchor=correction(old,fit["bias"]["J0"],cfg)
        pairs,levels,eligible=collect(rows,actors["J0"],ref,sid,anchor)
        records.extend(pairs)
        starts[sid]=levels
        counts[sid]={"frozen_clusters":len(rows),"qualified_clusters":eligible,"pairs":len(pairs)}
        refs[sid]={ref["reference_path"]:ref["reference_sha256"]}
        print("Fitting anatomical relationships",sid,len(pairs),flush=True)
    if len(counts)!=16 or not records:
        raise RuntimeError("Expected complete frozen D16 fitting evidence")
    data,previous,production=source(root)
    paths=(data/"partitions.json",previous/"training_predictions.json",production/"roles.json",
           root/"stage1-model-b-v13-1-20261207"/"fitting_statistics.json")
    for path in paths:
        sealed(path)
    sources={str(p):file_sha256(p) for p in paths}
    prior_file={"feature_names":FEATURES, "feature_modes":MODES, "scale_floors":SCALE_FLOORS,
                "same_level_score_cutoff":0.,"start":_start_profiles(starts),"sources":sources,
                "fitting_anatomies":sorted(counts),"fitting_actor":"J0","R2_transfer":"J0 geometry",
                **fit_records(records)}
    receipt(out/"priors.json",prior_file)
    receipt(out/"fitting_relation_evidence.json",{"counts":counts,"references":refs,"start_samples":starts,
            "pair_counts":dict(Counter(r["category"] for r in records)),
            "pairs":records, "sources":sources})
    receipt(out/"relation_discrimination.json",discrimination(records,prior["spacing"]))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    fit(args.root,args.out)
