"""Prepare prediction-blinded reference receipts for the TotalSegmentator benchmark."""

import argparse
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v5_data import anatomy_geometry, sample_semantic, side_labels
from .stage1_landmark_v5_evaluate import clusters
from .stage1_landmark_v6_data import LUMBAR, V5CFG, check, fusion_membership, sealed
from .stage1_landmark_v7_study import reference
from .stage1_landmark_v8_audit import PROTOCOL as V8_PROTOCOL
from .stage1_landmark_v8_evaluation import PARTS, references
from .stage1_landmark_v81_data import emit, new_reference, receipt
from .stage1_landmark_v81_dataset import counts
from .stage1_landmark_v92_data import POLICY as OTHER_POLICY, make_reference
from .stage1_multilane_clouds import read_cloud
from .stage1_multilane_evaluate import SPACING

ROLE = {"fitting": "new_training", "calibration": "prospective_calibration", "held": "independent_evaluation"}
SOURCE_NAMES = {0: "unknown", 1: "Body", 2: "Pedicle", 3: "Lamina", 4: "SP", 5: "TP", 6: "SAP", 7: "IAP"}
REFERENCE_OUTCOMES = {"supports", "equivocal", "contradiction"}


def case_role(partitions, case):
    assigned = [role for role in ROLE if case in partitions[role]]
    if (len(assigned) != 1 or case in partitions["reserved_metadata_only"]
            or case in partitions.get("D8", ()) or case in partitions.get("historical", ())):
        raise ValueError(f"{case}: absent, conflicting, historical or reserved partition membership")
    return assigned[0]


def actor_receipt(output, case):
    """Build an actor-only case row without reading any reference arrays."""
    partitions_path = output / "partitions.json"
    role = case_role(sealed(partitions_path), case)
    root = output / "cases" / case
    actor = root / "actor" / case
    flow = sealed(actor / "actor.json")
    timing = sealed(actor / "timing.json")
    check(actor / "actor.json", timing["actor_sha256"])
    for name in ("A_raw.npz", "A_fused.npz"):
        check(actor / name, flow["files"][name])
    raw, fused = (read_cloud(actor / f"A_{kind}.npz") for kind in ("raw", "fused"))
    index = np.arange(len(fused["xyz_mm"]))
    if not len(index):
        raise ValueError(f"{case}: frozen Model A produced an empty measured cloud")
    frozen = actor / "clusters.npz"
    check(frozen, timing["clusters_sha256"])
    with np.load(frozen, allow_pickle=False) as pred:
        np.testing.assert_array_equal(pred["xyz_mm"], fused["xyz_mm"])
        np.testing.assert_array_equal(pred["vertex_index"], index)
    public = root / "acquisitions" / f"{case}_raster" / "public"
    for name, key in (("frames.jsonl", "public_frames_sha256"), ("ultrasound.npz", "public_ultrasound_sha256")):
        check(public / name, flow[key])
    mapping = fusion_membership(raw, fused, V5CFG["voxel_mm"])
    mapping_path = actor / "raw_to_fused.npz"
    mapping_sha = emit(mapping_path, raw_to_fused=mapping, vertex_index=index)
    row = {
        "anatomy": case, "role": ROLE[role], "partition": role, "actor": str(actor),
        "frozen_clusters": str(frozen), "frozen_clusters_sha256": timing["clusters_sha256"],
        "public_acquisition": str(public),
        "acquisition_receipt": {k: flow[k] for k in ("public_frames_sha256", "public_ultrasound_sha256")},
        "Model_A": {"checkpoint_sha256": flow["checkpoint_sha256"], "actor_sha256": timing["actor_sha256"]},
        "cloud_sha256": flow["files"]["A_fused.npz"], "measured_vertices": len(index), "raw_vertices": len(mapping),
        "raw_to_fused_path": str(mapping_path), "raw_to_fused_sha256": mapping_sha,
        "native_to_actor_transform_input": False, "partitions_sha256": file_sha256(partitions_path),
    }
    receipt(root / "actor_release.json", row)
    return row


def current_policy():
    stages = ("v5_data", "v6_data", "v81_data", "v92_data", "v7_study", "v8_evaluation", "v101_reference")
    return {
        "reference_code_sha256": {name: file_sha256(Path(__file__).with_name(f"stage1_landmark_{name}.py"))
                                  for name in stages},
        "v8_protocol_sha256": file_sha256(V8_PROTOCOL), "target_transfer": V5CFG,
        "other_transfer": {**OTHER_POLICY, "native": {str(k): v for k, v in OTHER_POLICY["native"].items()}},
        "competing_owner_radius_mm": 1.5,
        "clinical_validation": "NOT_ESTABLISHED",
        "source_review": "prediction-blinded structural QC without point relabeling",
    }


def freeze_policy(output, decisions_path):
    """Verify the two fitting source panels before opening production transfer."""
    partitions_path = output / "partitions.json"
    pilot = tuple(sealed(partitions_path)["fitting"][:2])
    if len(pilot) != 2:
        raise ValueError("The reference policy requires two authorized fitting pilot anatomies")
    decisions = read_json(decisions_path)
    if set(decisions) != set(pilot):
        raise ValueError("Each fitting pilot requires an independent source-only review")
    policy = current_policy()
    reviewed = {}
    for case in pilot:
        folder = output / "privileged" / "fitting"
        panel = folder / "quality" / f"{case}.json"
        study = folder / "studies" / f"{case}.json"
        evidence, summary = sealed(panel), sealed(study)
        check(Path(evidence["panel_path"]), evidence["panel_sha256"])
        if evidence["study_sha256"] != file_sha256(study) or summary["policy"] != policy:
            raise ValueError(f"{case}: the reviewed transfer differs from production")
        patches = evidence["patches"]
        outcomes = decisions[case]
        if set(patches) != set(outcomes):
            raise ValueError(f"{case}: review outcomes must cover every sampled patch")
        for outcome in outcomes.values():
            if outcome["outcome"] not in REFERENCE_OUTCOMES or not outcome.get("reviewer") or not outcome.get("basis"):
                raise ValueError(f"{case}: each review requires an attributed decision and basis")
        wells = [key for key, patch in patches.items() if patch["stratum"].startswith("interior")]
        if not any(outcomes[key]["outcome"] == "supports" for key in wells):
            raise ValueError(f"{case}: no sampled automatic reference was source-corroborated")
        if any(value["outcome"] == "contradiction" for value in outcomes.values()):
            raise ValueError(f"{case}: the blinded review found a reference inconsistency")
        reviewed[case] = {"study_sha256": file_sha256(study), "panel_manifest_sha256": file_sha256(panel),
                          "source_only_decisions": outcomes}
    receipt(output / "privileged" / "reference_policy.json", {
        "policy": policy, "partitions_sha256": file_sha256(partitions_path),
        "decision_sha256": file_sha256(decisions_path), "pilot_reviews": reviewed,
    })


def audit_measured(raw, fused, observed, expected_mapping):
    """Check measured identity and archived transfer accounting on the complete point set."""
    n = len(fused["xyz_mm"])
    np.testing.assert_array_equal(observed["measured_index"], np.arange(n))
    np.testing.assert_array_equal(observed["raw_to_fused"], expected_mapping)
    if len(expected_mapping) != len(raw["xyz_mm"]):
        raise ValueError("Reference transfer changed the measured fusion association")
    good = np.isin(observed["owner_level"], (25, 26, *LUMBAR))
    np.testing.assert_array_equal(np.asarray(observed["owner_level"]) > 0, good)
    veto = observed["conflict"] | observed["near_other_owner"]
    if np.any(good & veto):
        raise ValueError("Reference transfer admitted conflicting vertebral ownership")
    if np.any((observed["semantic"] >= 0) & ~good):
        raise ValueError("Reference transfer admitted a part without a qualified owner")


def source_summary(raw, fused, target, other, transfer, echo_metrics):
    base = {**target, "xyz": fused["xyz_mm"]}
    provenance = {"map": target["raw_to_fused"], "frame": raw["frame"], "lane": raw["lane"]}
    assignment, identities, unknown = references(base, provenance, read_json(V8_PROTOCOL))
    level, part, side, lumbar, sacrum, joint = reference(base)
    by_part = {}
    for code, name in enumerate(PARTS):
        rows = [row for row in identities if row["part"] == code]
        by_part[name] = {"qualified_points": int((lumbar & (part == code)).sum()),
                         "eligible_instances": sum(row["eligible"] for row in rows),
                         "sparse_instances": sum(not row["eligible"] for row in rows),
                         "qualified_instance_points": int((lumbar & joint & (part == code)).sum())}
    # Native anatomical availability and beam visibility are separate from the measured references.
    parsed = {str(k): k for k in (25, 26, *LUMBAR)}
    qualified_owner = {name: int((target["owner_level"] == code).sum()) for name, code in parsed.items()}
    complete_lumbar_identity = int((assignment >= 0).sum())
    return {
        "counts": {**counts(target), "raw_points": len(raw["xyz_mm"]), "frames": len(np.unique(fused["frame"])),
                   "lanes": len(np.unique(fused["lane"])), "qualified_other": int((other["expanded_target"] == 4).sum()),
                   "complete_lumbar_identity": complete_lumbar_identity,
                   "unresolved_measured": int((other["expanded_target"] < 0).sum()),
                   "complete_identity_density": complete_lumbar_identity / len(assignment)},
        "parts": by_part, "unresolved": unknown,
        "native_present_processed_voxels": transfer["processed_owner_counts"],
        "per_level_ray_observability": echo_metrics["observable_rays"],
        "archived_valid_acquisition": {"raster_frames": len(echo_metrics["frames"]),
                                       "raster_lanes": len({row["lane"] for row in echo_metrics["frames"]})},
        "qualified_owners_by_processed_code": qualified_owner,
        "sacral_points": int(sacrum.sum()),
        "identities": [{**{k: v for k, v in row.items() if k != "vertices"}, "points": len(row["vertices"])}
                       for row in identities],
        "per_level_part_points": {str(i): {name: int(np.sum((level == i) & (part == k)))
                                         for k, name in enumerate(PARTS)} for i in range(1, 6)},
        "lateral_joint_points": int(np.sum(lumbar & np.isin(side, (0, 1)) & joint)),
    }


def anatomy_presence(sim_path, seg_path, echo, echo_metrics, target, summary):
    """Account for native part evidence and observed support without changing reference masks."""
    sim, seg = nib.load(sim_path), nib.load(seg_path)
    volume, native = (np.asarray(image.dataobj, dtype=np.uint8) for image in (sim, seg))
    _, midline = anatomy_geometry(volume, sim.affine)
    subtype_to_part = np.full(8, -1, dtype=np.int8)
    subtype_to_part[[4, 5, 6]] = [2, 0, 1]
    native_index = np.argwhere(np.isin(native, [4, 5, 6]))
    projected = np.rint(nib.affines.apply_affine(np.linalg.solve(sim.affine, seg.affine), native_index)).astype(int)
    inside = ((projected >= 0) & (projected < volume.shape)).all(axis=1)
    positions = projected[inside]

    def count_parts(labels, owner, voxel):
        part = subtype_to_part[labels]
        roles = {"label": part, "level": owner, "owner_ijk": voxel}
        side_labels(roles, sim.affine, midline, V5CFG["boundary_side_deadband_mm"])
        mask = (part >= 0) & np.isin(owner, LUMBAR) & (roles["side"] >= 0)
        count = {}
        for row, n in zip(*np.unique(np.column_stack([owner, part, roles["side"]])[mask],
                                    axis=0, return_counts=True)):
            code, kind, hand = (int(k) for k in row)
            key = f"L{32-code}_{PARTS[kind]}" + (f"_{'LR'[hand]}" if kind < 2 else "")
            count[key] = int(n)
        return count

    stage_counts = {"native_subregion_voxels_in_processed_owner": count_parts(
        native[tuple(native_index[inside].T)], volume[tuple(positions.T)], positions)}
    available = np.asarray(sim.shape) - 1
    origin = np.asarray(echo_metrics["native_to_base_translation_mm"])
    rotation = np.asarray(echo_metrics["native_to_base_rotation"])
    for name, field in (("R1", "first_visible_rays_with_source_part"),
                        ("R2", "qualified_echo_rays_with_source_part")):
        raw = read_cloud(echo / f"{name}_raw.npz")
        voxel = np.floor((raw["xyz_mm"] - origin) @ rotation / SPACING).astype(int)
        known = ((voxel >= 0) & (voxel <= available)).all(axis=1)
        known &= volume[tuple(voxel.clip(0, available).T)] == raw["level"]
        label = sample_semantic(voxel, sim.affine, native, np.linalg.inv(seg.affine))
        stage_counts[field] = count_parts(label[known], raw["level"][known], voxel[known])
        if name == "R2":
            ix = target["r2_index"]
            mapped = (ix >= 0) & known[ix.clip(0)] if len(known) else np.zeros(len(ix), dtype=bool)
            at = ix[mapped]
            stage_counts["measured_fused_vertices_on_qualified_source_part_rays"] = count_parts(
                label[at], raw["level"][at], voxel[at])
    stage_counts["qualified_transferred_instance_vertices"] = {row["identity"]: row["points"]
                                                                  for row in summary["identities"]}
    native_present = stage_counts["native_subregion_voxels_in_processed_owner"]
    visible = stage_counts["first_visible_rays_with_source_part"]
    supported = stage_counts["qualified_transferred_instance_vertices"]
    stage_counts["source_identity_without_first_visible_part_return"] = sorted(set(native_present) - set(visible))
    stage_counts["source_identity_without_qualified_measured_instance"] = sorted(set(native_present) - set(supported))
    return stage_counts


def source_patches(target, other, xyz, references_by_id):
    """Select source-defined interiors and difficult strata with a fixed sample budget."""
    from scipy.spatial import cKDTree

    patches = []
    near_echo = (target["r2_index"] >= 0) & np.all(target["owner_ijk"] >= 0, axis=1)
    native = other["source_native"]
    qualified_other = other["other_tier"] == 2

    def insert(stratum, at):
        at = np.asarray(at, dtype=int)
        if not len(at):
            return
        reference = other["expanded_target"][at] >= 0
        patches.append({"id": f"P{len(patches) + 1:02d}", "stratum": stratum, "vertices": at.tolist(),
                        "qualified": int(reference.sum()), "subregion_codes": np.unique(native[at]).tolist(),
                        "owner_codes": np.unique(target["owner_level"][at]).tolist()})

    for code, name in enumerate((*PARTS, "Sacrum")):
        points = np.flatnonzero(near_echo & (target["semantic"] == code))
        if len(points):
            center = points[np.argmax(cKDTree(xyz[points]).query_ball_point(xyz[points], 4., return_length=True))]
            d = np.linalg.norm(xyz[points] - xyz[center], axis=1)
            insert(f"interior {name}", points[np.argsort(d, kind="stable")[:10]])
    points = np.flatnonzero(near_echo & qualified_other)
    if len(points):
        groups, counts_ = np.unique(native[points], return_counts=True)
        points = points[native[points] == groups[counts_.argmax()]]
        center = points[np.argmax(cKDTree(xyz[points]).query_ball_point(xyz[points], 4., return_length=True))]
        d = np.linalg.norm(xyz[points] - xyz[center], axis=1)
        insert("interior Other", points[np.argsort(d, kind="stable")[:10]])
    for a, b in ((6, 7), (4, 3)):
        first = np.flatnonzero(near_echo & other["source_boundary"] & (native == a))
        second = np.flatnonzero(near_echo & (native == b))
        if len(first) and len(second):
            d, match = cKDTree(xyz[second]).query(xyz[first])
            at = np.argmin(d)
            if d[at] <= 8.:
                insert(f"{SOURCE_NAMES[a]}–{SOURCE_NAMES[b]} measured interface", [first[at], second[match[at]]])
    eligible = [row for row in references_by_id if row["eligible"] and row["part"] in (1, 2)]
    neighbors = []
    for j, first in enumerate(eligible):
        for second in eligible[j + 1:]:
            if (first["part"], first["side"]) != (second["part"], second["side"]):
                continue
            if abs(int(first["identity"][1]) - int(second["identity"][1])) != 1:
                continue
            one, two = first["vertices"], second["vertices"]
            if not len(one) or not len(two):
                continue
            d, match = cKDTree(xyz[two]).query(xyz[one])
            i = np.argmin(d)
            neighbors.append((float(d[i]), int(one[i]), int(two[match[i]])))
    if neighbors:
        _, left, right = min(neighbors)
        insert("adjacent qualified owners", [left, right])
    for row in sorted(eligible, key=lambda row: -len(row["vertices"])):
        pieces = sorted(clusters(xyz, row["vertices"], 4., 1), key=len, reverse=True)
        if len(pieces) >= 2 and len(pieces[1]) >= 2:
            insert("disconnected qualified fragments", np.concatenate([piece[:5] for piece in pieces[:2]]))
            break
    return patches


def render_panel(folder, case, study_path, target, other, raw, fused, sources):
    import matplotlib.pyplot as plt
    from .stage1_landmark_v82_panels import plot_patch

    _, ct_path, sim_path, seg_path, public, echo, _ = sources
    ct = nib.load(ct_path)
    sim, seg = nib.load(sim_path), nib.load(seg_path)
    grids = (np.asarray(ct.dataobj), np.asarray(seg.dataobj, dtype=np.uint8))
    r2 = read_cloud(echo / "R2_raw.npz")
    provenance = {"map": target["raw_to_fused"], "frame": raw["frame"], "lane": raw["lane"]}
    _, identity_rows, _ = references({**target, "xyz": fused["xyz_mm"]}, provenance, read_json(V8_PROTOCOL))
    selected = source_patches(target, other, fused["xyz_mm"], identity_rows)
    if not selected:
        raise ValueError(f"{case}: no source-supported echo patch for visual review")
    with np.load(public / "ultrasound.npz", allow_pickle=False) as data:
        images = data["ultrasound"]
    rendered = {**other, "source_voxel": target["owner_ijk"],
                "tier": np.where(other["expanded_target"] >= 0, 2, 1)}
    fig, axes = plt.subplots(len(selected), 8, figsize=(17, 2.5 * len(selected)), squeeze=False)
    fig.subplots_adjust(left=.02, right=.98, bottom=.05, top=.94, hspace=.50)
    fig.suptitle(f"{case} · Native subregions, archived B-mode echoes and measured surfaces")
    evidence = {}
    for patch, row in zip(selected, axes):
        caption = f"{patch['id']} · {patch['stratum']} · {patch['qualified']} qualified"
        evidence[patch["id"]] = {**patch, **plot_patch(row, patch, ct, seg, sim, fused, r2, images,
                                                     rendered, grids, caption=caption)}
    quality_dir = folder / "quality"
    quality_dir.mkdir(parents=True, exist_ok=True)
    panel_path = quality_dir / f"{case}.png"
    fig.savefig(panel_path, dpi=110)
    plt.close(fig)
    receipt(panel_path.with_suffix(".json"), {"case": case, "prediction_blinded": True,
            "study_sha256": file_sha256(study_path), "panel_path": str(panel_path),
            "panel_sha256": file_sha256(panel_path), "patches": evidence})


def build(output, case, panels=False):
    started = perf_counter()
    partitions_path = output / "partitions.json"
    partitions = sealed(partitions_path)
    role = case_role(partitions, case)
    pilot = case in partitions["fitting"][:2]
    policy = current_policy()
    if not pilot:
        authorization = sealed(output / "privileged" / "reference_policy.json")
        check(partitions_path, authorization["partitions_sha256"])
        if authorization["policy"] != policy:
            raise ValueError("Reference procedure changed after the fitting pilot")
    root = output / "cases" / case
    row = actor_receipt(output, case)
    inventory = sealed(root / "anatomy_inventory.json")["anatomies"][case]
    if inventory["role"] != ROLE[role]:
        raise ValueError(f"{case}: conversion and experiment roles differ")
    folder = output / "privileged" / role
    reference_path = folder / "references" / f"{case}.npz"
    study_path = folder / "studies" / f"{case}.json"
    actor = Path(row["actor"])
    public = Path(row["public_acquisition"])
    ct_path = Path(inventory["crop"]["native_ct"])
    sim_path = Path(inventory["processed_labels"])
    seg_path = root / "privileged" / "ct_semantic" / f"{case}.nii.gz"
    echo = root / "privileged" / "echo" / case
    check(ct_path, inventory["crop"]["native_ct_sha256"])
    check(sim_path, inventory["processed_labels_sha256"])
    spine = sealed(seg_path.with_name(f"{case}.json"))
    check(seg_path, spine["subregion_sha256"])
    if spine["anatomy"] != case or spine["crop_sha256"] != inventory["crop"]["crop_sha256"]:
        raise ValueError(f"{case}: the Spine Subregions receipt does not match the sealed crop")
    # A successful case receipt seals a complete transfer. Never replace it on retry.
    if study_path.exists():
        existing = sealed(study_path)
        check(reference_path, existing["references_sha256"])
        check(Path(existing["other_reference"]["path"]), existing["other_reference"]["sha256"])
        if (existing["policy"] != policy or existing["cloud_sha256"] != row["cloud_sha256"]
                or existing["partitions_sha256"] != row["partitions_sha256"]):
            raise ValueError(f"{case}: completed transfer disagrees with current inputs")
        if pilot or panels:
            panel_path = folder / "quality" / f"{case}.json"
            if panel_path.is_file():
                panel = sealed(panel_path)
                check(study_path, panel["study_sha256"])
                check(Path(panel["panel_path"]), panel["panel_sha256"])
            else:
                actor_rows = (read_cloud(actor / f"A_{kind}.npz") for kind in ("raw", "fused"))
                with np.load(reference_path, allow_pickle=False) as target, np.load(
                        existing["other_reference"]["path"], allow_pickle=False) as other:
                    render_panel(folder, case, study_path, dict(target), dict(other), *actor_rows,
                                 (row, ct_path, sim_path, seg_path, public, echo, None))
        return existing
    reference_path.parent.mkdir(parents=True, exist_ok=True)
    if reference_path.exists() and reference_path.with_suffix(".json").exists():
        new_reference(root, case, verify=True, allowed_roles=(ROLE[role],), destination=reference_path)
    else:
        new_reference(root, case, allowed_roles=(ROLE[role],), destination=reference_path,
                      reuse_echo=(echo / "metrics.json").exists())
    transfer = sealed(reference_path.with_suffix(".json"))
    check(reference_path, transfer["references_sha256"])
    check(seg_path, transfer["subregion_sha256"])
    check(echo / "R2_raw.npz", transfer["echo_r2_sha256"])
    src = {**row, "expanded_reference": str(reference_path), "expanded_reference_sha256": transfer["references_sha256"]}
    sources = (src, ct_path, sim_path, seg_path, public, echo, None)
    additional = make_reference(None, folder / "other", case, sources=sources)
    raw, fused = (read_cloud(actor / f"A_{which}.npz") for which in ("raw", "fused"))
    with np.load(reference_path, allow_pickle=False) as z:
        target = dict(z)
    with np.load(additional["path"], allow_pickle=False) as z:
        other = dict(z)
    with np.load(row["raw_to_fused_path"], allow_pickle=False) as z:
        mapping = z["raw_to_fused"]
    audit_measured(raw, fused, target, mapping)
    np.testing.assert_array_equal(other["vertex_index"], target["measured_index"])
    np.testing.assert_array_equal(other["xyz_mm"], fused["xyz_mm"])
    echo_metrics = read_json(echo / "metrics.json")
    if echo_metrics["reference_asset_sha256"] != inventory["processed_labels_sha256"]:
        raise ValueError(f"{case}: echo interpretation used a different source anatomy")
    echo_input = actor / "ultrasound_only" / "seal.json"
    check(echo_input, echo_metrics["actor_seal_sha256"])
    echo_acquisition = sealed(echo_input)
    if any(echo_acquisition[key] != digest for key, digest in row["acquisition_receipt"].items()):
        raise ValueError(f"{case}: echo interpretation used a different public acquisition")
    summary = source_summary(raw, fused, target, other, transfer, echo_metrics)
    summary["identity_observability_diagnostic"] = anatomy_presence(sim_path, seg_path, echo, echo_metrics, target, summary)
    summary.update(
        case=case, role=role, policy=policy, references_path=str(reference_path),
        references_sha256=transfer["references_sha256"], cloud_sha256=row["cloud_sha256"],
        partitions_sha256=row["partitions_sha256"], other_reference=additional, registration=transfer["registration"],
        echo_seconds=transfer["echo_seconds"], target_transfer_seconds=transfer["transfer_seconds"],
        seconds_before_panel=perf_counter() - started, native_source_sha256=inventory["crop"]["native_ct_sha256"],
        echo_metrics_sha256=file_sha256(echo / "metrics.json"),
        subregion_checkpoint_receipt_sha256=file_sha256(seg_path.with_name(f"{case}.json")),
        source_status="automatic simulator-derived transfer of frozen anatomical subregions",
    )
    receipt(study_path, summary)
    if pilot or panels:
        render_panel(folder, case, study_path, target, other, raw, fused, sources)
    print(case, summary["counts"], {"seconds": round(perf_counter() - started, 2)}, flush=True)
    return summary


def release_actors(output, historical):
    """Index measured case releases and immutable V8.2 history without touching reference arrays."""
    manifest = output / "partitions.json"
    partitions = sealed(manifest)
    previous = historical / "actor_manifest.json"
    archived = sealed(previous)
    sealed(historical / "dataset.json")
    expected = set(partitions["D8"]) | set(partitions["historical"])
    if {row["anatomy"] for row in archived["sessions"].values()} != expected:
        raise ValueError("The requested V8.2 history differs from the frozen benchmark history")
    sessions = dict(archived["sessions"])
    stages = {}
    for sid, row in sessions.items():
        actor = Path(row["actor"])
        check(actor / "A_fused.npz", row["cloud_sha256"])
        check(Path(row["frozen_clusters"]), row["frozen_clusters_sha256"])
        with np.load(row["frozen_clusters"], allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays["xyz_mm"], read_cloud(actor / "A_fused.npz")["xyz_mm"])
            np.testing.assert_array_equal(arrays["vertex_index"], np.arange(row["measured_vertices"]))
    for role in ROLE:
        for case in partitions[role]:
            case_role(partitions, case)
            root = output / "cases" / case
            next_stage = "awaits_preparation"
            completed = ["source_staged"] if (output / "native" / case / "provenance.json").is_file() else []
            for stem, stage in (("preparation", "awaits_capture"), ("capture", "awaits_reconstruction"),
                                ("reconstruction", "awaits_actor_release")):
                path = root / f"{stem}.json"
                if path.is_file():
                    prior = sealed(path)
                    if prior["anatomy"] != case:
                        raise ValueError(f"{case}: {stem} receipt names another anatomy")
                    completed.append(stem)
                    next_stage = stage
            row_path = root / "actor_release.json"
            if row_path.is_file():
                row = sealed(row_path)
                if row["partitions_sha256"] != file_sha256(manifest) or row["role"] != ROLE[role]:
                    raise ValueError(f"{case}: actor release does not match current partition")
                check(Path(row["actor"]) / "A_fused.npz", row["cloud_sha256"])
                check(Path(row["frozen_clusters"]), row["frozen_clusters_sha256"])
                check(Path(row["raw_to_fused_path"]), row["raw_to_fused_sha256"])
                sessions[case] = row
                completed.append("actor_release")
                next_stage = "measured_actor_available"
            stages[case] = {"role": role, "completed": completed, "status": next_stage}
    available = set(sessions)
    result = {
        "partitions_sha256": file_sha256(manifest),
        "historical_actor_manifest": str(previous), "historical_actor_manifest_sha256": file_sha256(previous),
        "historical_reference_release": str(historical / "dataset.json"),
        "historical_reference_release_sha256": file_sha256(historical / "dataset.json"),
        "actor_available_fitting_subsets": {name: partitions[name] for name in ("D8", "D12", "D16")
                                      if set(partitions[name]) <= available},
        "sessions": sessions, "new_case_status": stages,
    }
    receipt(output / "release" / "actor_manifest.json", result)
    return result


def release_references(output, role, actor_freeze=None):
    """Seal one reference-only cohort manifest after its case-level verification."""
    manifest = output / "partitions.json"
    partitions = sealed(manifest)
    if role == "held":
        if actor_freeze is None:
            raise ValueError("Held reference accounting requires the frozen predictions receipt")
        prediction = sealed(actor_freeze)
        check(manifest, prediction["partition_sha256"])
        held = set(partitions["held"])
        if (set(prediction["authorized_held_anatomies"]) != held or not prediction["arms"]
                or any(set(prediction["predictions"][arm]) != held for arm in prediction["arms"])):
            raise ValueError("The frozen prediction manifest does not cover every held anatomy")
    folder = output / "privileged" / role
    rows, pending = {}, []
    for case in partitions[role]:
        case_role(partitions, case)
        path = folder / "studies" / f"{case}.json"
        if not path.is_file():
            pending.append(case)
            continue
        row = sealed(path)
        if row["role"] != role or row["partitions_sha256"] != file_sha256(manifest):
            raise ValueError(f"{case}: reference study does not match the frozen partition")
        check(Path(row["references_path"]), row["references_sha256"])
        check(Path(row["other_reference"]["path"]), row["other_reference"]["sha256"])
        rows[case] = row
    total = {key: sum(row["counts"][key] for row in rows.values()) for key in
             ("measured", "raw_points", "lumbar_owner", "fine", "qualified_other", "complete_lumbar_identity",
              "sacrum_owner", "s1", "unknown_owner", "unresolved_measured")}
    total["complete_identity_density"] = total["complete_lumbar_identity"] / total["measured"] if total["measured"] else None
    total["anatomy_macro_identity_density"] = float(np.mean([q["counts"]["complete_identity_density"]
                                                             for q in rows.values()])) if rows else None
    parts = {}
    for part in PARTS:
        parts[part] = {key: sum(row["parts"][part][key] for row in rows.values()) for key in
                       ("eligible_instances", "sparse_instances", "qualified_points", "qualified_instance_points")}
        parts[part]["anatomies_with_eligible_structure"] = sum(row["parts"][part]["eligible_instances"] > 0
                                                               for row in rows.values())
    result = {"role": role, "partitions_sha256": file_sha256(manifest), "target_anatomies": len(partitions[role]),
              "processed_anatomies": len(rows), "not_released": pending, "sessions": rows,
              "reference_counts": total, "parts": parts,
              "actor_prediction_freeze_sha256": file_sha256(actor_freeze) if actor_freeze is not None else None,
              "reference_policy_sha256": file_sha256(output / "privileged" / "reference_policy.json")
              if (output / "privileged" / "reference_policy.json").is_file() else None}
    if role == "fitting":
        ready = set(partitions["D8"]) | set(rows)
        result["reference_available_fitting_subsets"] = {
            name: partitions[name] for name in ("D8", "D12", "D16") if set(partitions[name]) <= ready
        }
    receipt(folder / "manifest.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("actor", "build"):
        p = actions.add_parser(name)
        p.add_argument("output", type=Path)
        p.add_argument("case")
        if name == "build":
            p.add_argument("--panels", action="store_true")
    freeze = actions.add_parser("freeze")
    freeze.add_argument("output", type=Path)
    freeze.add_argument("decisions", type=Path)
    actors = actions.add_parser("release-actors")
    actors.add_argument("output", type=Path)
    actors.add_argument("historical", type=Path)
    cohort = actions.add_parser("release-references")
    cohort.add_argument("output", type=Path)
    cohort.add_argument("role", choices=tuple(ROLE))
    cohort.add_argument("--actor-freeze", type=Path)
    command = parser.parse_args()
    if command.action == "build":
        build(command.output.resolve(), command.case, panels=command.panels)
    elif command.action == "actor":
        actor_receipt(command.output.resolve(), command.case)
    elif command.action == "freeze":
        freeze_policy(command.output.resolve(), command.decisions)
    elif command.action == "release-actors":
        release_actors(command.output.resolve(), command.historical.resolve())
    else:
        release_references(command.output.resolve(), command.role, command.actor_freeze)


if __name__ == "__main__":
    main()
