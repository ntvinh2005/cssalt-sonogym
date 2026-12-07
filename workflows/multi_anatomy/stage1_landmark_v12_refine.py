"""Learn node corrections and preserve measured clusters with supported graph edits."""

from collections import Counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from .stage1_landmark_v10_partition import initial_partition, log_odds, members, split_proposal
from .stage1_landmark_v112_graph import FEATURES, fit, predict

CLASSES = np.array([0, 1, 2, 4])


def correction_features(graph, affinity):
    a, b = graph["edge"].T
    y, initial = graph["node_part"], graph["node_g0"]
    n = len(y)
    count = np.bincount(graph["edge"].ravel(), minlength=n)
    result = [graph["node_probability"], np.log1p(graph["node_size"])[:, None]]
    xyz = graph["node_xyz"]
    result.append(xyz - xyz.mean(0) if n else xyz)
    for name in ("normal_reliability", "curvature_mean", "density_log_mean", "embedding_distance"):
        edge_value = graph["features"][:, FEATURES.index(name)]
        values = np.bincount(np.r_[a,b], weights=np.tile(edge_value,2), minlength=n)
        result.append((values / np.maximum(1,count))[:,None])
    for p in range(3):
        reaches = np.zeros(n)
        positive = np.zeros(n)
        degree = np.zeros(n)
        weights = np.r_[affinity, affinity]
        u, v = np.r_[a,b], np.r_[b,a]
        mask = (y[v] == p) & (initial[v] >= 0)
        np.maximum.at(reaches, u[mask], weights[mask])
        np.add.at(positive, u[mask], weights[mask])
        np.add.at(degree, u[mask], 1)
        result.extend((reaches[:,None], (positive / np.maximum(1,degree))[:,None]))
    return np.column_stack(result)


def multinomial(x, y, weight, l2):
    x = np.column_stack((x, np.ones(len(x))))
    target = np.eye(len(CLASSES))[y]

    def loss(p):
        w = p.reshape(x.shape[1], len(CLASSES))
        z = x @ w
        ll = logsumexp(z, axis=1) - (target * z).sum(1)
        gradient = x.T @ ((softmax(z,axis=1)-target) * weight[:,None])
        gradient[:-1] += l2 * w[:-1]
        return float(weight @ ll + .5*l2*(w[:-1]**2).sum()), gradient.ravel()
    solution = minimize(loss, np.zeros(x.shape[1]*len(CLASSES)), jac=True, method="L-BFGS-B",
                        options={"maxiter":350, "gtol":1e-7})
    if not solution.success or not np.isfinite(solution.x).all():
        raise ValueError(f"Correction head failed: {solution.message}")
    return solution.x.reshape(x.shape[1], len(CLASSES)), float(solution.fun)


def fit_correction(cases, affinity):
    x, y, weight = [], [], []
    for data in cases:
        good = np.isin(data["node_sem"], CLASSES)
        if not good.any():
            continue
        x.append(correction_features(data, predict(data, affinity))[good])
        labels = data["node_sem"][good]
        y.append(np.searchsorted(CLASSES, labels))
        size = np.maximum(1., np.sqrt(data["node_size"][good]))
        wrong = labels != data["node_part"][good]
        weight.append(np.where(wrong, 2., 1.) * size / size.sum())
    x, y, weight = map(np.concatenate, (x,y,weight))
    for k in range(len(CLASSES)):
        class_weight = weight[y == k].sum()
        if class_weight > 0:
            weight[y == k] /= class_weight
    weight /= weight.sum()
    mean, scale = x.mean(0), np.maximum(x.std(0), .001)
    coefficient, loss = multinomial((x-mean)/scale, y, weight, .015)
    return {"mean":mean,"scale":scale,"coefficient":coefficient},loss


def correction_logits(graph, affinity, model):
    x = (correction_features(graph, affinity)-model["mean"])/model["scale"]
    return np.column_stack((x,np.ones(len(x)))) @ model["coefficient"]


def train_correction(cases, settings, affinity):
    x, y, weight = [], [], []
    ids = sorted({r["anatomy"] for r in cases})
    for fold in range(2):
        train_ids = set(ids[fold::2])
        fitting = [r for r in cases if r["anatomy"] in train_ids]
        edge_model, _ = fit(fitting, settings)
        edge_model["feature_names"] = np.array(FEATURES)
        edge_model["calibration"] = np.array([1., 0.])
        head, _ = fit_correction(fitting, edge_model)
        for row in cases:
            if row["anatomy"] in train_ids:
                continue
            keep = np.isin(row["node_sem"], CLASSES)
            if not keep.any():
                continue
            x.append(correction_logits(row, predict(row, edge_model), head)[keep])
            y.append(np.searchsorted(CLASSES,row["node_sem"][keep]))
            weight.append(np.full(keep.sum(),1/keep.sum()))
    x,y,weight = map(np.concatenate,(x,y,weight))
    weight /= weight.sum()
    truth = np.eye(len(CLASSES))[y]

    def calibration_loss(p):
        scale, bias = p[0], p[1:]
        z = x*scale+bias
        cost = weight @ (logsumexp(z,axis=1)-(z*truth).sum(1))
        return cost+.005*((scale-1)**2+(bias*bias).sum())

    result = minimize(calibration_loss,np.r_[1.,np.zeros(len(CLASSES))],method="L-BFGS-B",
                      bounds=[(.1,5.)]+[(-4.,4.)]*len(CLASSES))
    if not result.success:
        raise ValueError("Could not calibrate the semantic head")
    model,loss = fit_correction(cases,affinity)
    model["calibration"] = result.x
    scores = softmax(x*result.x[0]+result.x[1:],axis=1)
    matrix = np.bincount(y*4+scores.argmax(1),minlength=16).reshape(4,4)
    return model, {"fitting_loss":loss,"held_fitting_nodes":len(y),"class_order":CLASSES.tolist(),
                   "anatomy_disjoint_confusion":matrix.tolist(),"calibration":result.x.tolist(),
                   "weighted_brier":float(np.average(((scores-truth)**2).sum(1),weights=weight))}


def semantic_probability(graph, affinity, model):
    logits = correction_logits(graph,affinity,model)
    p = model["calibration"]
    result = np.zeros((len(logits),5))
    result[:,CLASSES] = softmax(logits*p[0]+p[1:],axis=1)
    return result


def disjoint_edges(edge, ordered):
    used = set()
    count = 0
    for i in ordered:
        u,v = edge[i]
        if u not in used and v not in used:
            used.update((u,v))
            count += 1
    return count


def conservative(graph, affinity, settings, *, correction=None, other=False):
    node = graph["vertex_node"]
    initial, part, size = (graph[k] for k in ("node_g0","node_part","node_size"))
    edge, local = graph["edge"], graph["edge_local"]
    a,b = edge.T
    labels = initial_partition(part,initial)
    classes = part.copy()
    groups = members(labels)
    initial_groups = {k:set(v) for k,v in groups.items()}
    assigned = {int(labels[i]) for i in np.flatnonzero(initial >= 0)}
    positive = np.minimum(1.,12/np.sqrt(
        np.bincount(edge.ravel(),minlength=len(part))[a] * np.bincount(edge.ravel(),minlength=len(part))[b]))
    values = positive*(log_odds(affinity)+np.where(labels[a]==labels[b],.40,-.40))
    incident = [[] for _ in part]
    for i,(u,v) in enumerate(edge):
        incident[u].append((int(v),i))
        incident[v].append((int(u),i))
    q = graph["node_probability"] if correction is None else correction
    actions, audit = [], Counter()
    proposals = []
    audit["eligible_nodes"] = len(part)
    created = 0
    next_label = len(groups)

    def apply(kind, moved, destination, label, edges, gain):
        nonlocal next_label,created
        moved = sorted(moved)
        source_groups = set(map(int,labels[moved]))
        changed = sorted(source_groups | {destination})
        before = [sorted(groups[g]) for g in changed if g in groups]
        old, oldclass = labels[moved].tolist(), classes[moved].tolist()
        if destination not in groups:
            groups[destination] = set()
            next_label += 1
        for j in moved:
            groups[int(labels[j])].remove(j)
        groups[destination].update(moved)
        labels[moved] = destination
        classes[moved] = label
        for g in source_groups:
            if not groups[g]:
                assigned.discard(g)
                del groups[g]
        if label != 4:
            assigned.add(destination)
        if kind in ("split","discover"):
            created += 1
        edges = sorted(set(edges), key=lambda i: (-abs(affinity[i]-.5), i))[:10]
        actions.append({"kind":kind,"nodes":moved,"points":int(size[moved].sum()),"before":before,
            "after":[sorted(groups[g]) for g in changed if g in groups and g in assigned],
            "original_class":oldclass,"final_class":int(label),"original_assignment":old,
            "final_assignment":int(destination),"gain":float(gain),
            "evidence":{"weighted_part_probability":q[moved].mean(0).tolist()},
            "edges":[{"nodes":edge[i].tolist(),"affinity":float(affinity[i]),
                      "distance_mm":float(graph["edge_distance"][i])} for i in edges]})

    limit = settings["operation_cap"]
    if correction is not None:
        alternative = q.argmax(1)
        order = np.argsort(-q.max(1),kind="stable")
        for i in order:
            target = int(alternative[i])
            original_class = int(part[i])
            if target == original_class:
                continue
            audit["alternative_nodes"] += 1
            candidate = {"node": int(i), "initial": original_class, "proposed": target,
                         "probability": float(q[i,target]), "status": "accepted"}
            proposals.append(candidate)
            if len(actions) >= limit:
                candidate["status"] = "operation_cap"
                audit["operation_cap"] += 1
                continue
            threshold = settings["other_threshold"] if target == 4 else settings["correction_threshold"]
            margin = q[i,target]-q[i,original_class]
            if target == 4 and not other:
                candidate["status"] = "Other_disabled"
                audit["Other_disabled"] += 1
                continue
            if (q[i,target] < threshold or margin < settings["correction_margin"] or size[i] < 3):
                candidate["status"] = "correction_reliability_or_patch_support"
                audit["correction_reliability_or_patch_support"] += 1
                continue
            original_group = int(labels[i])
            others = groups[original_group] - {int(i)}
            if original_group in assigned and (not others or size[sorted(others)].sum() < settings["patch_points"]):
                candidate["status"] = "preserve_source"
                audit["preserve_source"] += 1
                continue
            source = [e for v,e in incident[i] if labels[v] == original_group]
            semantic_gain = np.log(max(1e-5,q[i,target])/max(1e-5,q[i,original_class]))-.45
            if target == 4:
                gain = semantic_gain-values[source].sum()-1.0
                if gain > 1.30 and len(source) >= 2 and np.mean(affinity[source]) < .50:
                    apply("other_reassignment",[i],next_label,target,source,gain)
                else:
                    candidate["status"] = "Other_retained_membership_evidence"
                    audit["Other_retained_membership_evidence"] += 1
                continue
            destinations = {}
            for v,e in incident[i]:
                g = int(labels[v])
                if g in assigned and classes[v] == target:
                    destinations.setdefault(g,[]).append(e)
            strong = [(g,es) for g,es in destinations.items() if np.sum(local[es] & (affinity[es]>=.70)) >= 2
                      and affinity[es].min() > .10]
            if not strong:
                candidate["status"] = "missing_compatible_destination"
                audit["missing_compatible_destination"] += 1
                continue
            g,es = max(strong,key=lambda row:values[row[1]].sum())
            gain = semantic_gain + values[es].sum()-values[source].sum()
            if gain > 1.30:
                apply("semantic_reassignment",[i],g,target,[*es,*source],gain)
            else:
                candidate["status"] = "semantic_objective"
                audit["semantic_objective"] += 1

    for g in sorted(assigned):
        if len(actions) >= limit or created >= settings["max_new_clusters"]:
            break
        nodes = np.array(sorted(groups[g]))
        if size[nodes].sum() < 2*settings["split_child_points"]:
            continue
        es = np.flatnonzero((labels[a]==g)&(labels[b]==g))
        negatives = es[affinity[es] <= settings["split_negative_probability"]]
        if not len(negatives):
            continue
        audit["split_candidates"] += 1
        proposal = split_proposal(nodes,edge[es],values[es],local[es],3,.65)
        if proposal is None:
            audit["split_no_cut"] += 1
            continue
        left,right,gain = proposal
        selected = np.isin(np.arange(len(part)),right)
        cut = es[selected[a[es]] != selected[b[es]]]
        strong = cut[affinity[cut] <= settings["split_negative_probability"]]
        child_edges = [es[(selected[a[es]] == side)&(selected[b[es]] == side)&local[es]]
                       for side in (False,True)]
        coherent = all(len(c) >= 2 and np.mean(affinity[c]) >= settings["split_child_probability"]
                       for c in child_edges)
        if (min(size[left].sum(),size[right].sum()) < settings["split_child_points"] or not coherent or
                disjoint_edges(edge,strong) < settings["split_min_disjoint_edges"] or gain <= 2.):
            audit["split_preservation_guard"] += 1
            continue
        apply("split",right,next_label,classes[right[0]],cut,gain-2.)

    connections = {}
    for i in np.flatnonzero((labels[a]!=labels[b]) & (classes[a]==classes[b]) & (classes[a]<3)):
        pair = tuple(sorted((int(labels[a[i]]),int(labels[b[i]]))))
        connections.setdefault(pair,[]).append(i)
    for (g,h),_ in sorted(connections.items(),key=lambda row: -values[row[1]].sum()):
        if len(actions) >= limit:
            break
        if g not in groups or h not in groups:
            continue
        left,right = groups[g],groups[h]
        es = [i for u in left for v,i in incident[u] if v in right]
        if not es or affinity[es].min() <= .10:
            continue
        gain = values[es].sum()
        strong = [i for i in es if affinity[i]>=.85]
        kind = "merge" if g in assigned or h in assigned else "discover"
        if kind == "discover":
            if (created >= settings["max_new_clusters"] or size[sorted(left|right)].sum() < 18 or
                    max(affinity[es]) < .94 or not np.any(local[es])):
                continue
        elif disjoint_edges(edge,strong)<2 or min(size[sorted(left)].sum(),size[sorted(right)].sum()) < 3:
            continue
        if gain > 1.0:
            apply(kind,right,g,classes[min(left)],es,gain-1.)

    for i in range(len(part)):
        if len(actions) >= limit:
            break
        if classes[i] == 4:
            continue
        g = int(labels[i])
        old_edges = [e for v,e in incident[i] if labels[v] == g]
        remain = groups[g]-{i}
        if g in assigned and (not remain or size[sorted(remain)].sum() < settings["patch_points"]):
            continue
        options = {}
        for v,e in incident[i]:
            h = int(labels[v])
            if h != g and h in assigned and classes[v] == classes[i]:
                options.setdefault(h,[]).append(e)
        valid = [(h,es) for h,es in options.items() if np.sum(local[es] & (affinity[es]>=.75)) >= 2
                 and affinity[es].min() > .10]
        if not valid:
            continue
        h,es = max(valid,key=lambda row:values[row[1]].sum())
        gain = values[es].sum()-values[old_edges].sum()
        if gain > 1.:
            apply("reassign",[i],h,classes[i],[*es,*old_edges],gain-1.)

    membership = np.full(len(part),-1,np.int32)
    next_id = int(initial.max(initial=-1)) + 1
    for k in sorted(assigned):
        at = sorted(groups[k])
        if len(np.unique(classes[at])) != 1:
            raise ValueError("An instance contains two output semantic classes")
        if k in initial_groups and groups[k] == initial_groups[k] and initial[at[0]] >= 0:
            membership[at] = initial[at[0]]
        else:
            membership[at] = next_id
            next_id += 1
    available = node >= 0
    result = np.full(len(node),-1,np.int32)
    result[available] = membership[node[available]]
    if np.any((initial >= 0) & (membership < 0) & (classes != 4)):
        raise ValueError("Conservative refinement discarded assigned measurements")
    return result,classes,actions,{**audit, "semantic_proposals": proposals}
