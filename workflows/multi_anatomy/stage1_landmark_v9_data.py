"""Read V8.2 measured scenes and construct supervised part instances."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v5_evaluate import clusters
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v7_study import reference
from .stage1_landmark_v8_audit import PROTOCOL as V8
from .stage1_landmark_v8_evaluation import PARTS, references
from .stage1_landmark_v81_data import emit, receipt
from .stage1_multilane_clouds import read_cloud

FIT = ("s0010", "s0878", "s0461", "s1361", "s0058", "s1391", "s0014", "s0015")
CALIBRATION = ("s1365",)
VALIDATION = ("s0629", "s1371")
RETROSPECTIVE = ("s1336", "s1082", "s1082_recovery")
COHORTS = {"fitting": FIT, "calibration": CALIBRATION, "validation": VALIDATION,
           "retrospective": RETROSPECTIVE}


def _actor_row(release, case):
    if not any(case in scenes for scenes in COHORTS.values()):
        raise ValueError(f"Session is outside the V9 protocol: {case}")
    return sealed(Path(release)/"actor_manifest.json")["sessions"][case]


def load_scene(release, case, *, targets=False, include_provisional=True):
    """Load public measured inputs. Open reference arrays only on explicit request."""
    row = _actor_row(release, case)
    cloud = Path(row["actor"])/"A_fused.npz"
    check(cloud, row["cloud_sha256"])
    fused = read_cloud(cloud)
    frozen = Path(row["frozen_clusters"])
    check(frozen, row["frozen_clusters_sha256"])
    with np.load(frozen, allow_pickle=False) as data:
        xyz = fused["xyz_mm"]
        index = data["vertex_index"]
        probability = data["probability"]
        prediction = data["semantic"]
        np.testing.assert_array_equal(xyz, data["xyz_mm"])
        np.testing.assert_array_equal(index, np.arange(row["measured_vertices"]))
    if xyz.shape != (len(index), 3) or probability.shape != (len(index), 4):
        raise ValueError(f"Invalid shape for frozen input: {case}")
    scene = {"case": case, "role": row["role"], "anatomy": row["anatomy"], "xyz": xyz,
             "vertex_index": index, "probability": probability, "semantic": prediction,
             "lane": fused["lane"], "frame": fused["frame"], "cloud_sha256": row["cloud_sha256"]}
    if targets:
        scene.update(load_targets(release, scene, include_provisional=include_provisional))
    return scene


def load_targets(release, scene, *, include_provisional=True):
    """Use the same reference identity grouping and qualification as V8 evaluation."""
    case = scene["case"]
    actor = _actor_row(release, case)
    row = sealed(Path(release)/"dataset.json")["sessions"][case]
    prefix = "expanded_reference" if "expanded_reference" in row else "historical_reference"
    if not include_provisional and "v81_reference" in row:
        prefix = "v81_reference"
    path = Path(row[prefix])
    check(path, row[prefix+"_sha256"])
    record = read_cloud(path)
    np.testing.assert_array_equal(scene["vertex_index"], record["measured_index"])
    actor_root = Path(actor["actor"])
    raw_path = actor_root/"A_raw.npz"
    check(raw_path, sealed(actor_root/"actor.json")["files"]["A_raw.npz"])
    raw = read_cloud(raw_path)
    mapping = record["raw_to_fused"]
    if "raw_to_fused_path" in actor:
        membership = Path(actor["raw_to_fused_path"])
        check(membership, actor["raw_to_fused_sha256"])
        with np.load(membership, allow_pickle=False) as source:
            np.testing.assert_array_equal(scene["vertex_index"], source["vertex_index"])
            np.testing.assert_array_equal(mapping, source["raw_to_fused"])
    if (mapping.shape != raw["frame"].shape or np.min(mapping, initial=0) < 0
            or np.max(mapping, initial=0) >= len(scene["xyz"])):
        raise ValueError(f"Invalid measured membership: {case}")
    provenance = {"map": mapping, "frame": raw["frame"], "lane": raw["lane"]}
    record["xyz"] = scene["xyz"]
    truth, members, unknown = references(record, provenance, read_json(V8))
    part = reference(record)[1]
    semantic_target = np.where(np.isin(part, (0, 1, 2, 3)), part, -1).astype(np.int64)
    instance_target = np.where(truth >= 0, truth, -1).astype(np.int64)
    uncertain = record.get("instance_identity_uncertain", truth == -1)
    if np.any(uncertain & (instance_target >= 0)):
        raise ValueError(f"An uncertain identity reached V8 instance targets: {case}")
    return {"truth": truth, "references": members, "unknown": unknown,
            "semantic_target": semantic_target, "semantic_valid": semantic_target >= 0,
            "instance_target": instance_target, "instance_valid": instance_target >= 0,
            "annotation_status": record.get("annotation_status", (part >= 0).astype(np.uint8)),
            "instance_identity_uncertain": uncertain,
            "v82_added": record.get("v82_added", np.zeros(len(truth), dtype=bool)),
            "reference_sha256": row[prefix+"_sha256"], "reference_path": str(path)}


def baseline_clusters(release, case, arm, *, return_arrays=False):
    """Replay existing V8 component membership from sealed predictions."""
    if arm not in ("C0", "C1"):
        raise ValueError(f"Unknown frozen clustering arm: {arm}")
    row = _actor_row(release, case)
    path = Path(row["frozen_clusters"])
    check(path, row["frozen_clusters_sha256"])
    with np.load(path, allow_pickle=False) as data:
        membership = data[arm+"__membership"]
        side = data[arm+"__side"]
        semantic = data["semantic"]
    if return_arrays:
        return membership, side
    groups = []
    for ident in np.unique(membership[membership >= 0]):
        at = np.flatnonzero(membership == ident)
        groups.append({"vertices": at, "part": int(semantic[at[0]]), "side": int(side[at[0]])})
    return groups


def difficult_relationships(xyz, membership, members, part, radius_mm=4.0):
    """Count disconnected positive evidence and nearby same-part negatives directly."""
    reference_ids = [i for i, item in enumerate(members) if item["part"] == part]
    disconnected = []
    for ident in reference_ids:
        at = members[ident]["vertices"]
        fragments = clusters(xyz, at, radius_mm, 1)
        if len(fragments) > 1:
            sizes = sorted(map(len, fragments), reverse=True)
            disconnected.append({"instance": ident, "qualified_component_sizes": sizes,
                                 "cross_component_point_pairs": (len(at)**2-sum(n*n for n in sizes))//2})
    at = np.flatnonzero(np.isin(membership, reference_ids))
    pairs = cKDTree(xyz[at]).query_pairs(radius_mm, output_type="ndarray")
    if not len(pairs):
        return {"disconnected": disconnected, "nearby_different_identity_pairs": [],
                "nearby_different_point_pairs": 0}
    labels = membership[at[pairs]]
    negatives = labels[labels[:, 0] != labels[:, 1]]
    owners, counts = np.unique(np.sort(negatives, axis=1), axis=0, return_counts=True)
    return {"disconnected": disconnected, "nearby_different_point_pairs": len(negatives),
            "nearby_different_identity_pairs": [{"instances": pair, "point_pairs": n}
                                               for pair, n in zip(owners, counts)]}


def scene_audit(scene):
    members = scene["references"]
    audit = {"case": scene["case"], "anatomy": scene["anatomy"], "role": scene["role"],
             "measured_vertices": len(scene["xyz"]),
             "semantic_points": int(scene["semantic_valid"].sum()),
             "instance_points": int(scene["instance_valid"].sum()),
             "unresolved_semantic_vertices": int((~scene["semantic_valid"]).sum()),
             "unresolved_instance_vertices": int((~scene["instance_valid"]).sum()),
             "reference_path": scene["reference_path"], "reference_sha256": scene["reference_sha256"],
             "cloud_sha256": scene["cloud_sha256"],
             "v82_additions": int(scene["v82_added"].sum()), "by_part": {}}
    for part, name in enumerate(PARTS):
        instances = [item for item in members if item["part"] == part]
        audit["by_part"][name] = {
            "qualified_points": sum(len(item["vertices"]) for item in instances),
            "all_instances": len(instances),
            "eligible_instances": sum(item["eligible"] for item in instances),
            "sparse_instances": sum(not item["eligible"] for item in instances),
            "singleton_instances": sum(len(item["vertices"]) == 1 for item in instances),
            "scenes_with_multiple_same_class_instances": int(len(instances) >= 2),
            **difficult_relationships(scene["xyz"], scene["instance_target"], members, part),
        }
    audit["reference_instances"] = [
        {"local_id": i, "offline_identity": row["identity"], "part": PARTS[row["part"]],
         "qualified_vertices": len(row["vertices"]), "evaluation_eligible": row["eligible"]}
        for i, row in enumerate(members)
    ]
    return audit


def plot_training_sample(scene, path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex

    xyz = scene["xyz"]
    color_table = plt.get_cmap("tab20").colors
    fig, axes = plt.subplots(2, 3, figsize=(11, 8), layout="constrained")
    for j, (part_name, identities) in enumerate(zip(PARTS, (
            [(i, q) for i, q in enumerate(scene["references"]) if q["part"] == part]
            for part in range(len(PARTS))))):
        for ax, u, xlabel in ((axes[0, j], xyz[:, 1], "Lateral (mm)"),
                              (axes[1, j], 0.6*xyz[:, 1]+0.8*xyz[:, 2], "Oblique (mm)")):
            ax.scatter(u, xyz[:, 0], s=1.5, color="#8393a1", alpha=.32, linewidths=0, rasterized=True)
            for k, (ident, row) in enumerate(identities):
                at = row["vertices"]
                color = to_hex(color_table[k % len(color_table)])
                ax.scatter(u[at], xyz[at, 0], s=6, color=color, linewidths=0, rasterized=True)
                ax.text(np.median(u[at]), np.median(xyz[at, 0]), str(ident), color=color, weight="bold",
                        fontsize=8, bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85})
            ax.set_aspect("equal")
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Longitudinal (mm)")
        axes[0, j].set_title(f"{part_name} · {len(identities)} local IDs")
    fig.suptitle(f"{scene['case']} fitting sample  |  qualified instance targets on measured XYZ")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def audit_fitting(release, output):
    manifest = sealed(release/"dataset.json")
    fit = sealed(release/"privileged/fitting_manifest.json")
    if set(fit["D8"]) != set(FIT) or set(fit["D6"]) != set(FIT[:6]):
        raise ValueError("The sealed fitting split differs from V9")
    expected_roles = {"fitting": {"training", "new_training"}, "calibration": {"calibration"},
                      "validation": {"historical_validation"}, "retrospective": {"evaluation"}}
    anatomy_by_cohort = {}
    for cohort, cases in COHORTS.items():
        anatomy_by_cohort[cohort] = {manifest["sessions"][case]["anatomy"] for case in cases}
        if {manifest["sessions"][case]["role"] for case in cases} - expected_roles[cohort]:
            raise ValueError(f"Unexpected V9 session role in {cohort}")
    if sum(map(len, anatomy_by_cohort.values())) != len(set.union(*anatomy_by_cohort.values())):
        raise ValueError("An anatomy appears in multiple V9 cohorts")
    rows = {}
    for case in FIT:
        scene = load_scene(release, case, targets=True)
        if scene["reference_sha256"] != fit["reference_sha256"][case]:
            raise ValueError(f"Fitting reference differs from its sealed manifest: {case}")
        row = scene_audit(scene)
        columns = ("vertex_index", "semantic_target", "instance_target", "semantic_valid", "instance_valid",
                   "annotation_status", "instance_identity_uncertain", "v82_added")
        path = output/"privileged"/"fitting_targets"/f"{case}.npz"
        row["target_file_sha256"] = emit(path, **{key: scene[key] for key in columns})
        row["target_file"] = str(path.relative_to(output))
        if case in ("s0010", "s0461", "s0015"):
            image_dir = output/"training_samples"
            image_dir.mkdir(parents=True, exist_ok=True)
            plot_training_sample(scene, image_dir/f"{case}.png")
        rows[case] = row
    n_points = sum(row["measured_vertices"] for row in rows.values())
    totals = {}
    for name in PARTS:
        parts = [row["by_part"][name] for row in rows.values()]
        totals[name] = {k: sum(part[k] for part in parts) for k in
                        ("qualified_points", "all_instances", "eligible_instances", "sparse_instances",
                         "singleton_instances", "scenes_with_multiple_same_class_instances",
                         "nearby_different_point_pairs")}
        totals[name].update(
            disconnected_instances=sum(len(p["disconnected"]) for p in parts),
            anatomies_with_disconnected_instances=sum(bool(p["disconnected"]) for p in parts),
            disconnected_point_pairs=sum(sum(r["cross_component_point_pairs"] for r in p["disconnected"])
                                         for p in parts),
            nearby_different_identity_pairs=sum(len(p["nearby_different_identity_pairs"]) for p in parts),
            nearby_different_anatomies=sum(bool(p["nearby_different_identity_pairs"]) for p in parts),
            nearby_different_instances=sum(len(set(i for q in p["nearby_different_identity_pairs"]
                                                    for i in q["instances"])) for p in parts),
        )
    print(n_points, totals, flush=True)
    expected = {"TP": (4374, 60), "SAP": (1278, 47), "SP": (3775, 38)}
    if n_points != 92690 or any((row["qualified_points"], row["eligible_instances"]) != expected[name]
                               for name, row in totals.items()):
        raise ValueError("V8.2 qualification failed to reproduce the published D8 denominator")
    receipt(output/"training_data_manifest.json", {
        "release": str(release), "release_sha256": file_sha256(release/"dataset.json"),
        "actor_manifest_sha256": file_sha256(release/"actor_manifest.json"),
        "cohorts": COHORTS, "xyz_and_index_preserved": True, "training_sample_definition": "one full scene",
        "disconnected_and_neighbor_radius_mm": 4.0, "fit_scenes": rows, "fitting_totals": totals,
        "fitting_measured_vertices": n_points,
        "fitting_semantic_points": sum(row["semantic_points"] for row in rows.values()),
        "fitting_instance_points": sum(row["instance_points"] for row in rows.values()),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit_fitting(args.release, args.output)
