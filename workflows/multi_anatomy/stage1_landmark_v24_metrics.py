"""Exact measured-domain decomposition and frozen-representation diagnostics."""

from collections import Counter
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from .stage1_landmark_v8_evaluation import references
from .stage1_landmark_v9_evaluate import score_prediction
from .stage1_landmark_v24_decoder import spatial_components


def oracle(membership,owner,qualified):
    """One evaluator-assigned lumbar level per cluster. Ties favor L1."""
    levels = np.zeros(len(owner),dtype=np.int8)
    for i in np.unique(membership[qualified&(membership>=0)]):
        inside = membership==i
        levels[inside] = np.bincount(owner[qualified&inside],minlength=6).argmax()
    return levels,qualified&(levels==owner)


def decomposition(pred,ref,trace,cfg):
    membership = pred["membership"]
    owner,part,qualified = (ref[k] for k in ("owner","part","qualified"))
    levels,correct = oracle(membership,owner,qualified)
    unassigned = qualified&(membership<0)
    mixed = qualified&(membership>=0)&~correct
    n = int(qualified.sum())
    if n-int(correct.sum())!=unassigned.sum()+mixed.sum():
        raise ValueError("Native oracle partition does not reconcile")
    rows = []
    for i in np.unique(membership[membership>=0]):
        ids = np.flatnonzero(membership==i)
        q = qualified[ids]
        own = owner[ids]
        counts = np.bincount(own[q],minlength=6)[1:]
        vertices = pred["xyz_mm"][ids]
        component = spatial_components(vertices,cfg["spatial_connectivity_mm"])
        basin = trace["basin_id"][ids]
        def split_capacity(members):
            c = np.bincount(members)
            keep = np.flatnonzero(c>=cfg["diagnostic_minimum_component"])
            if len(keep)<2:
                return int(counts.max())
            groups = np.where(np.isin(members,keep),members,keep[np.argmax(c[keep])])
            return sum(int(np.bincount(own[q&(groups==k)],minlength=6).max()) for k in keep)
        hands = ref["side"][ids][q&(part[ids]<2)]
        distinct = [ix+1 for ix,k in enumerate(counts) if k]
        rows.append({"cluster":int(i),"part":int(pred["semantic"][ids[0]]),"measured":len(ids),
            "qualified":int(q.sum()),"dominant":int(levels[ids[0]]),"histogram":counts,
            "loss":int(q.sum())-int(counts.max()),"distant_levels":bool(distinct and distinct[-1]-distinct[0]>1),
            "cross_side":bool(np.any(hands==0) and np.any(hands==1)),
            "components":int(component.max())+1,"large_components":int(np.sum(np.bincount(component)>=cfg["diagnostic_minimum_component"])),
            "spatial_opportunity":split_capacity(component)-int(counts.max()),
            "basin_opportunity":split_capacity(basin-basin.min())-int(counts.max()),
            "center_mm":np.median(vertices,axis=0),"extent_mm":np.percentile(vertices,90,axis=0)-np.percentile(vertices,10,axis=0)})
    if sum(r["loss"] for r in rows)!=mixed.sum():
        raise ValueError("Per-cluster oracle error does not reconcile")
    wrong = pred["semantic"]!=part
    events = {"unclustered":unassigned,"cross_level":mixed,"oracle_correct":correct}
    conf = np.max(pred["probability"],axis=1)
    attributes = {}
    for k,v in events.items():
        indexes = np.flatnonzero(v)
        attributes[k] = {"wrong_part":int((wrong&v).sum()),"sacrum_route":int((v&(pred["semantic"]==3)).sum()),
                         "qualified":len(indexes),"confidence_median":float(np.median(conf[indexes])) if len(indexes) else None,
                         "by_level_part":dict(Counter(f"L{owner[i]}/part{part[i]}" for i in indexes)),
                         "routes":dict(Counter(trace["routing"][indexes])),
                         "initial_basins":dict(Counter(trace["basin_fate"][indexes]))}
    return {"qualified":n,"oracle":int(correct.sum()),"unclustered":int(unassigned.sum()),"mixed":int(mixed.sum()),
            "clusters":rows,"attributes":attributes,
            "spatial_opportunity":sum(r["spatial_opportunity"] for r in rows),
            "basin_opportunity":sum(r["basin_opportunity"] for r in rows)},levels,correct


def instance_reference(pred,ref,raw,cfg):
    owned = ref["owner"]
    part = ref["part"]
    record = {"xyz":pred["xyz_mm"],"owner_level":np.where(owned>0,32-owned,0),"semantic":part,
              "side":ref["side"],"instance":np.where(owned>0,owned-1,np.where(part==3,-2,-1))}
    return references(record,{"map":pred["raw_to_fused"],"frame":raw["frame"],"lane":raw["lane"]},cfg)[:2]


def quality(pred,membership,ref,truth,refs,cfg,v8):
    result = score_prediction(membership,pred["semantic"],truth,refs,v8)
    groups = [result["groups"][p] for p in ("TP","SAP","SP")]
    geometry = []
    for r,match in zip(refs,result["references"],strict=True):
        k = match["matched_cluster"]
        if k is None:
            continue
        actual = pred["xyz_mm"][r["vertices"]]
        idx = result["clusters"][k]["instance_id"]
        measured = pred["xyz_mm"][membership==idx]
        center = np.linalg.norm(np.median(actual,axis=0)-np.median(measured,axis=0))
        bounds = lambda x:np.percentile(x,90,axis=0)-np.percentile(x,10,axis=0)
        geometry.append({"center_mm":float(center),"extent_error_mm":abs(bounds(actual)-bounds(measured)),
                         "coverage":match["best_cluster_points"]/len(actual),"purity":result["clusters"][k]["purity"]})
    _,count = np.unique(membership[membership>=0],return_counts=True)
    parts = {p:sum(q[p] for q in groups) for p in ("reference","matched_50","matched_75","fragmented","merged",
             "excess_fragments","covered_points","reference_points")}
    # Count same-instance near-duplicate fragments independently of cross-instance merging.
    duplicate = sum(max(0,len(r["fragments"])-1) for r in result["references"] if r["eligible"])
    return {**parts,"clusters":len(count),"tiny":int((count<cfg["tiny_cluster_points"]).sum()),
            "singletons":int((count==1).sum()),"unassigned_measured_lumbar_route":int(((membership<0)&(pred["semantic"]<3)).sum()),
            "duplicate_excess_substantial":duplicate,"size_quantiles":np.quantile(count,[.1,.5,.9]) if len(count) else [],
            "purities":[c["purity"] for c in result["clusters"] if c["purity"] is not None],
            "geometry":geometry}


def semantics(pred,ref):
    p = pred["probability"]
    q = ref["part"]
    selected = pred["semantic"]
    known = q>=0
    conf = np.zeros((5,5),int)
    np.add.at(conf,(q[known], selected[known]),1)
    groups = []
    for part in range(4):
        true = q==part
        mask = p[true]
        n = len(mask)
        tp,fp,fn = conf[part,part],conf[:,part].sum()-conf[part,part],conf[part].sum()-conf[part,part]
        groups.append({"part":part,"qualified":n,"tp":int(tp),"fp":int(fp),"fn":int(fn),
                      "confidence_sum":float(mask.max(1).sum()) if n else 0.,
                      "entropy_sum":-float(np.sum(mask*np.log(np.clip(mask,1e-12,1)))),
                      "precision":float(tp/max(1,tp+fp)),"recall":float(tp/max(1,tp+fn)),
                      "f1":float(2*tp/max(1,2*tp+fp+fn)),"iou":float(tp/max(1,tp+fp+fn))})
    by_family = Counter(f"L{lev}/p{part}/s{hand}/pred{res}" for lev,part,hand,res in zip(
        ref["owner"][ref["qualified"]],q[ref["qualified"]],ref["side"][ref["qualified"]],
        selected[ref["qualified"]],strict=True))
    return {"confusion":conf,"parts":groups,"by_level_family":dict(by_family)}


def pairs_for(xyz,ref,refs,cfg):
    """Pairs shared across R1/R2, selected within reference identities, with a per-pair cap."""
    rng = np.random.default_rng(cfg["seed"])
    names = ("same_instance","same_part_level","same_part_adjacent","different_part","nearby_hard")
    pairs = {k:[] for k in names}
    eligible = [r for r in refs if r["eligible"]]
    for r in eligible:
        points = r["vertices"]
        left,right = rng.choice(points,(2,cfg["pairs_per_instance"]),replace=True)
        pairs["same_instance"].extend(zip(left[left!=right],right[left!=right],strict=True))
    for a,b in combinations(eligible,2):
        u,v = a["vertices"],b["vertices"]
        d, nearest = cKDTree(xyz[v]).query(xyz[u])
        count = cfg["pairs_per_instance_pair"]
        chosen = np.argsort(d,kind="stable")[:count]
        same_part = a["part"]==b["part"]
        level_gap = abs(int(ref["owner"][u[0]])-int(ref["owner"][v[0]]))
        if not same_part:
            kind = "different_part"
        elif level_gap==1:
            kind = "same_part_adjacent"
        elif level_gap==0:
            kind = "same_part_level"
        else:
            kind = None
        if kind:
            pairs[kind].extend(zip(u[chosen],v[nearest[chosen]],strict=True))
        if same_part:
            close = chosen[d[chosen]<=cfg["hard_negative_mm"]]
            pairs["nearby_hard"].extend(zip(u[close],v[nearest[close]],strict=True))
    return {k:np.asarray(v,dtype=int).reshape(-1,2) for k,v in pairs.items()}


def auc(pos,neg):
    if not len(pos) or not len(neg):
        return None
    rank = rankdata(np.r_[pos,neg])
    n = len(pos)
    return (float(rank[n:].sum())-len(neg)*(len(neg)+1)/2)/(n*len(neg))


def embedding_quality(pred,refs,truth,pairs,cfg,membership=None):
    e = pred["embedding"]
    xyz = pred["xyz_mm"]
    details = {}
    distance = {}
    for k,ids in pairs.items():
        a,b = ids.T
        z = np.linalg.norm(e[a]-e[b],axis=1)
        x = np.linalg.norm(xyz[a]-xyz[b],axis=1)
        joint = np.hypot(z,x/cfg["hard_negative_mm"])
        distance[k] = (z,x,joint)
        details[k] = {"pairs":len(a)}
        for name,values in zip(("embedding","xyz_mm","joint"),distance[k],strict=True):
            details[k][name] = np.quantile(values,[.1,.5,.9]) if len(values) else []
    for k in pairs:
        if k!="same_instance":
            details[k]["AUC"] = {key:auc(a,b) for key,a,b in
                                  zip(("embedding","xyz","joint"),distance["same_instance"],distance[k],strict=True)}
    # Within each reference part, select the nearest other measured vertex.
    knn = {"embedding":0,"xyz":0,"joint":0,"qualified":0}
    for part in range(3):
        at = np.concatenate([r["vertices"] for r in refs if r["part"]==part],dtype=int) if any(
            r["part"]==part for r in refs) else np.empty(0,dtype=int)
        if len(at)<2:
            continue
        knn["qualified"]+=len(at)
        for key,v in (("embedding",e),("xyz",xyz),("joint",np.c_[e,xyz/cfg["hard_negative_mm"]])):
            _,ids = cKDTree(v[at]).query(v[at],k=2)
            other = np.where(ids[:,0]==np.arange(len(at)),ids[:,1],ids[:,0])
            knn[key]+=int((truth[at]==truth[at[other]]).sum())
    return {"pairs":details,"knn":knn}


def projected(mask,index):
    return (index>=0)&mask[np.maximum(index,0)]


def fixed_oracles(pred,ref,archive,index,membership,native_levels):
    owner,part,side = ref["owner"],ref["part"],ref["side"]
    valid = ref["qualified"]
    xy = archive["xyz"]
    floor_part = archive["part"]
    floor_level = archive["owner"]
    floor_side = archive["side"]
    lumbar = floor_part<3
    seen = index>=0
    at = np.maximum(index,0)
    measured_part = pred["semantic"]
    measured_side = np.where(measured_part==2,2,pred["side"])
    side_truth = np.where(part==2,2,side)
    target_joint=valid & (side_truth>=0)
    known_side=seen & ((measured_side[at]==floor_side)|(floor_part==3))
    semantics = seen & (measured_part[at]==floor_part)
    true_measured = seen & (part[at]==floor_part) & (~lumbar | (owner[at]==floor_level))
    true_all = true_measured & (~lumbar | (side_truth[at]==floor_side))
    ids = np.where(seen,membership[at],-1)
    fixed_capacity = seen & semantics & known_side
    # Optimize one label per fixed-domain cluster using identical bins and native cluster IDs.
    _,best_fixed = oracle(ids,floor_level,fixed_capacity&lumbar)
    fixed_native = fixed_capacity & ((native_levels[at]==floor_level)|~lumbar)
    def both(value):
        return {"full":int(value.sum()),"lumbar":int((value&lumbar).sum())}
    return {"fixed_den":len(xy),"fixed_lumbar_den":int(lumbar.sum()),
            "measured_seen":both(seen),"semantic":both(semantics),"semantic_and_side":both(fixed_capacity),
            "native_oracle_projected":both(fixed_native),"fixed_optimal_level":both(best_fixed|(fixed_capacity&~lumbar)),
            "true_measured_part_level":both(true_measured),"true_measured_joint":both(true_all),
            "native_part":int((valid&(measured_part==part)).sum()),
            "native_joint_qualified":int(target_joint.sum()),
            "native_joint_cluster":int((target_joint&(measured_part==part)&(measured_side==side_truth)&(native_levels==owner)).sum()),
            "native_joint_optimal":int(oracle(membership,owner,target_joint&(measured_part==part)&(measured_side==side_truth))[1].sum()),
            "native_joint_true":int(target_joint.sum())}
