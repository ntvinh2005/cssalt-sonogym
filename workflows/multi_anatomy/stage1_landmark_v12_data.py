"""Assemble anatomy-disjoint hard-error scenes and qualify new measured views."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import fcntl

import numpy as np
import torch
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v10_partition import log_odds
from .stage1_landmark_v10_supervise import _components, load_owner
from .stage1_landmark_v9_model import supervision
from .stage1_landmark_v11_data import V9, actor, sources
from .stage1_landmark_v111_run import score_other, score_targets
from .stage1_landmark_v112_graph import build_graph, predict, supervise
from .stage1_landmark_v112_run import PROTOCOL as V112, BASELINES, inputs
from .stage1_landmark_v12_train import PROTOCOL, load_joint, prediction


def fold_lookup(work):
    lookup = {}
    for i, pair in enumerate(sealed(work / "roles.json")["folds"]):
        folder = work / "joint" / f"fold-{i}"
        record = sealed(folder / "prediction.json")
        if record["excluded"] != pair or set(pair) & set(record["fit"]):
            raise ValueError("The out-of-fold predictions use an overlapping checkpoint")
        check(Path(record["checkpoint"]), record["checkpoint_sha256"])
        for sid in pair:
            path = folder / "predictions" / f"{sid}.npz"
            check(path, record["predictions"][sid]["prediction_sha256"])
            lookup[sid] = (path, record)
    return lookup


def target_scene(data, work, previous, sid):
    bundle, split = sources(data), sealed(previous / "split.json")
    root = work / "target"
    row, scene = actor(root, bundle, sid)
    ref = score_targets(root, bundle, scene, split, "training")
    other = score_other(root, bundle, scene, "training")
    return row, scene, ref, other


def qualify(data, previous, work):
    cfg = read_json(V9)
    designated = sealed(work / "roles.json")
    target = work / "target_inputs"
    for folder in ("actor/fitting", "privileged/training", "receipts"):
        (target / folder).mkdir(parents=True, exist_ok=True)
    views, cases = {}, {}
    for sid in designated["roles"]["D16-Core"][8:]:
        study = work / "target" / "privileged/fitting/studies" / f"{sid}.json"
        if not study.is_file():
            continue
        row, scene, ref, other = target_scene(data, work, previous, sid)
        instance, semantic = ref["instance_target"], ref["semantic_target"]
        if (instance >= 0).sum() < 32 or len({r["part"] for r in ref["references"] if r["eligible"]}) < 2:
            cases[sid] = {"admitted": False, "reason": "insufficient qualified measurements across parts"}
            continue
        label_rows = supervision(scene["xyz"], instance, semantic, cfg["hard_negative_distance_mm"], cfg["seed"])
        key = f"{sid}-target"
        fields = {f"{name}_{i}": val for i, group in enumerate(label_rows)
                  for name, val in zip(("points","groups","n","positive","negative"), group)}
        # Joint training recomputes R2 features from each measured view.
        sx = emit(target / "actor/fitting" / f"{key}.npz", xyz_mm=scene["xyz"], vertex_index=scene["vertex_index"],
                  features=np.zeros((0, 56), dtype=np.float32), probability=scene["probability"])
        sy = emit(target / "privileged/training" / f"{key}.npz", vertex_index=scene["vertex_index"],
                  semantic_target=semantic, instance_target=instance, classes_with_instance_targets=len(label_rows), **fields)
        item = {"actor_sha256": sx, "training_target_sha256": sy, "source_cloud_sha256": row["cloud_sha256"],
                "reference_sha256": ref["reference_sha256"], "study_sha256": file_sha256(study),
                "admitted": True, "measured": len(instance), "qualified": int((instance >= 0).sum()),
                "qualified_other": int((other["expanded_target"] == 4).sum())}
        receipt(target / "receipts" / f"{key}.json", item)
        cases[sid], views[sid] = item, key
    receipt(work / "D16-Hard.json", {"original": designated["roles"]["D16-Core"],
                                     "target_views": views, "qualification": cases})
    print("Qualified target views", views, flush=True)


def diagnosis(base, graph, labels, ref, other, probability, settings):
    a, b = graph["edge"].T
    vertex, part, initial = (graph[k] for k in ("vertex_node", "node_part", "node_g0"))
    degree = np.bincount(graph["edge"].ravel(), minlength=len(part))
    weights = np.minimum(1., settings["degree_scale"] / np.sqrt(degree[a] * degree[b])) * (
        log_odds(probability) + np.where((initial[a] >= 0) & (initial[a] == initial[b]), .2, -.2))
    edge_list = [[] for _ in part]
    for i, (u, v) in enumerate(graph["edge"]):
        edge_list[u].append((v, i))
        edge_list[v].append((u, i))
    q = graph["node_probability"]
    truth = np.where(ref["semantic_target"] >= 0, ref["semantic_target"], other["expanded_target"])
    errors = (truth >= 0) & (truth != base["semantic"])
    result = []
    for idx in np.flatnonzero(errors):
        n = vertex[idx]
        target = truth[idx]
        issues = []
        blockers = (
            (n < 0, "missing_target_eligibility"),
            (target == 4, "no_Other_destination"),
            (target == 3, "protected_Sacrum"),
        )
        issues.extend(issue for bad, issue in blockers if bad)
        if not issues:
            if labels["node_sem"][n] != target:
                issues.append("mixed_or_insufficient_reference")
            neighbors = [(v,e) for v,e in edge_list[n] if part[v] == target]
            if not neighbors:
                issues.append("missing_cross_class_edge")
            candidates = {}
            for v,e in neighbors:
                if initial[v] >= 0:
                    candidates.setdefault(int(initial[v]), []).append(e)
            if not any(len(es) >= settings["semantic_support_nodes"] for es in candidates.values()):
                issues.append("insufficient_destination_support")
            if q[n, target] < settings["alternative_probability"]:
                issues.append("original_alternative_probability")
            strong = [es for es in candidates.values()
                      if sum(probability[es] >= settings["semantic_affinity"]) >= settings["semantic_support_nodes"]
                      and probability[es].min() > settings["veto"]]
            if not strong:
                issues.append("affinity_or_veto")
            else:
                current = sum(weights[e] for v,e in edge_list[n] if initial[n] >= 0 and initial[v] == initial[n])
                alternative = max(weights[es].sum() - current for es in strong) + np.log(q[n,target] / q[n,part[n]])
                if alternative <= settings["semantic_gain"]:
                    issues.append("objective_without_semantic_edit_penalty")
                elif alternative - settings["semantic_edit"] <= settings["semantic_gain"]:
                    issues.append("semantic_edit_penalty")
        result.append({"vertex": int(idx), "node": int(n), "original_class": int(base["semantic"][idx]),
            "qualified_class": int(target), "all_blockers": issues,
            "candidate_under_original_rules": not issues})
    return result


def relationships(graph, labels, ref):
    """Use source anatomy plus the named qualified identities to deduplicate boundaries."""
    ids = ref["references"]
    count = len(ids)
    if count == 0:
        return {}
    encoded = labels["group"]
    complete = labels["evidence"] == 1
    a,b = graph["edge"].T
    node = graph["vertex_node"]
    qualified = np.flatnonzero((ref["truth"] >= 0) & (node >= 0))
    node_identity = np.full(len(graph["node_part"]), -1, dtype=int)
    for u in np.unique(node[qualified]):
        labels_here = np.unique(ref["truth"][qualified[node[qualified] == u]])
        if len(labels_here) == 1:
            node_identity[u] = labels_here[0]
    positions = graph["xyz_mm"]
    physical = {}
    for i, from_ref in enumerate(ids):
        at = np.asarray(from_ref["vertices"])
        _, c = _components(len(at), cKDTree(positions[at]).query_pairs(4, output_type="ndarray"))
        for u, k in zip(node[at], c):
            if u >= 0 and node_identity[u] == i:
                physical.setdefault(int(u), set()).add(int(k))
    first = np.where(complete, encoded // count, 0)
    second = np.where(complete, encoded % count, 0)
    part = np.array([r["part"] for r in ids])
    orig = graph["node_g0"]
    y = graph["node_part"]
    same_initial = (orig[a] >= 0) & (orig[a] == orig[b])
    same = complete & (labels["target"] == 1)
    different = complete & ~same
    nearby = graph["edge_distance"] <= 8
    disconnected = np.zeros(len(a), dtype=bool)
    for e in np.flatnonzero(same):
        left, right = physical.get(int(a[e])), physical.get(int(b[e]))
        disconnected[e] = bool(left and right and left.isdisjoint(right))
    pairs = {
       "SAP–SP contamination": different & same_initial & (((part[first] == 1) & (part[second] == 2)) |
                                                            ((part[first] == 2) & (part[second] == 1))),
       "same instance across predicted classes": same & (y[a] != y[b]),
       "nearby distinct SAP": different & nearby & (part[first] == 1) & (part[second] == 1),
       "nearby distinct SP": different & nearby & (part[first] == 2) & (part[second] == 2),
       "disconnected SAP": disconnected & (part[first] == 1),
       "disconnected SP": disconnected & (part[first] == 2),
       "SAP–Other contamination": (labels["evidence"] == 3) & same_initial & (y[a] == 1),
    }
    names = [r["identity"] for r in ids]
    return {k: sorted({
        tuple(sorted((names[first[i]], names[second[i]]))) if complete[i] else
        (names[max(node_identity[a[i]], node_identity[b[i]])], "Other")
        for i in np.flatnonzero(mask)
        if complete[i] or max(node_identity[a[i]], node_identity[b[i]]) >= 0
    }) for k, mask in pairs.items()}


def graph_record(base, ref, other, scene, settings):
    graph = build_graph(base, settings["graph"])
    owner = load_owner({**scene, **ref})
    label = supervise(graph, ref, owner, other["expanded_target"])
    return graph, label


def records(data, previous, work, kind):
    settings = read_json(V112)
    if kind == "target":
        lookup = fold_lookup(work)
        split = sealed(previous / "split.json")
        for sid in sealed(work / "D16-Hard.json")["target_views"]:
            row, scene, ref, other = target_scene(data, work, previous, sid)
            _, fold = lookup[sid]
            model = load_joint(Path(fold["checkpoint"]), torch.device("cpu"))
            base = prediction(scene, split, model, torch.device("cpu"))
            yield sid, row, scene, base, ref, other
        return
    role = "historical" if kind == "graph" else "training"
    lookup = fold_lookup(work) if kind == "fold" else {}
    roles = sealed(work / "roles.json")["roles"]
    for item in inputs(data, previous, role):
        sid, row, scene, original, root, bundle, split, freeze = item
        if kind == "fold" and sid not in lookup:
            continue
        if kind == "graph" and sid not in roles["D12-Graph"]:
            raise PermissionError("This anatomy is not graph development data")
        ref = score_targets(root, bundle, scene, split, role)
        other = score_other(root, bundle, scene, role)
        base = npz(lookup[sid][0]) if kind == "fold" else original["J0"]
        np.testing.assert_array_equal(base["vertex_index"], scene["vertex_index"])
        np.testing.assert_array_equal(base["xyz_mm"], scene["xyz"])
        yield sid, row, scene, base, ref, other


def build(data, previous, old_graph, work, kind):
    torch.set_num_threads(2)
    settings = read_json(V112)
    stamp = sealed(old_graph / "selection.json")
    check(old_graph / "J0/affinity.npz", stamp["models"]["J0"])
    prior = npz(old_graph / "J0/affinity.npz")
    dest = work / "graph_data" / kind
    dest.mkdir(parents=True, exist_ok=True)
    cases = {}
    for sid, row, scene, base, ref, other in records(data, previous, work, kind):
        graph, label = graph_record(base, ref, other, scene, settings)
        arrays = {k:v for k,v in label.items() if k != "audit"}
        graph_sha = emit(dest / f"{sid}.npz", **arrays, **graph, **{"initial_" + k: base[k] for k in
             ("membership","semantic","probability","decoder_eligible","embedding")})
        audit = {"audit": label["audit"], "relationships": relationships(graph, label, ref),
                  "graph_sha256": graph_sha, "ref_sha256": ref["reference_sha256"], "cloud_sha256": row["cloud_sha256"]}
        if kind == "core":
            blocked = diagnosis(base, graph, label, ref, other, predict(graph, prior), settings["partition"])
            audit["diagnosis"] = {"qualified_wrong_vertices": len(blocked),
                "proposed_under_archived_constraints": sum(r["candidate_under_original_rules"] for r in blocked),
                "blockers": dict(Counter(k for r in blocked for k in r["all_blockers"])), "vertices": blocked}
        receipt(dest / f"{sid}.json", audit)
        cases[sid] = {"graph_sha256":graph_sha,"audit_sha256":file_sha256(dest / f"{sid}.json")}
        print(kind, sid, len(graph["edge"]), label["audit"]["qualified_points"], flush=True)
    receipt(dest / "manifest.json", {"role": kind, "cases": cases,
        "roles_sha256": file_sha256(work / "roles.json"), "out_of_fold_upstream": kind in ("fold", "target")})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("qualify","core","fold","graph","target"))
    for field in ("data","previous","refinement","out"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    if args.kind == "qualify":
        qualify(args.data,args.previous,args.out)
    else:
        dest = args.out / "graph_data" / args.kind
        dest.mkdir(parents=True, exist_ok=True)
        with (dest / ".build.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            manifest = dest / "manifest.json"
            if manifest.is_file():
                archived = sealed(manifest)
                check(args.out / "roles.json", archived["roles_sha256"])
            else:
                build(args.data,args.previous,args.refinement,args.out,args.kind)
