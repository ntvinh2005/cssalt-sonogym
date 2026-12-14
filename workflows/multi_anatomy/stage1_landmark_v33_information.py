"""Measure registered echo information on fixed anatomy and matched scan budgets."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v5_data import BONE_CODES, owner_labels, side_labels, anatomy_geometry
from .stage1_landmark_v6_data import V5CFG, check, sealed
from .stage1_landmark_v17_data import measured, V3
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v29_evaluate import reference
from .stage1_landmark_v33_capture import jsonl
from .stage1_landmark_v33_nested import V17
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v150 import chart_sources
from .stage1_multilane_clouds import cortical_peaks, voxel_indices


RASTER = Path("experiments/multi_anatomy/stage1_multilane/protocol.json")
ANGLE_TOLERANCE_DEG = 10.
MATCH_MM = 2.
DEPTH_TOLERANCE_PX = 3
FORMS = ("geometry", "original", "same-plane", "complementary", "shuffled")


def angle(a, b):
    a, b = np.asarray(a)[:, 1], np.asarray(b)[:, 1]
    return float(np.degrees(np.arccos(np.clip(abs(np.dot(a, b)), 0, 1))))


def acquisition_summary(out, cases):
    rot, direct = [], []
    for sid in cases:
        path = out / "full" / sid
        d = jsonl(path / "direct/public/direct_poses.jsonl")
        images = npz(path / "direct/public/direct_ultrasound.npz")["ultrasound"]
        rows = jsonl(path / "rotation/raster_commands.jsonl")
        frames = {r["frame_sequence"]: r for r in jsonl(path / "rotation/public/frames.jsonl")}
        matched = {(r["pair"], r["arm"]): r for r in d}
        for r in d:
            peer = matched[(r["pair"], "same-plane")]
            angle_deg = angle(peer["image_rotation"], r["image_rotation"]) if r["valid"] and peer["valid"] else None
            direct.append({"case": sid, "pair": r["pair"], "arm": r["arm"], "view": r["view"],
                           "valid": r["valid"], "angle_deg": angle_deg,
                           "registration_error_mm": r.get("registration_error_mm"),
                           "same_pixels": bool(np.array_equal(images[peer["frame"]], images[r["frame"]]))
                           if r["valid"] and peer["valid"] else None})
        for r in rows:
            comparison = angle_deg = None
            if r["valid"]:
                first = next((x for x in rows if x["lane"] == r["lane"] and x["valid"]
                              and x["relative_yaw_deg"] == 0), None)
                if first is not None:
                    comparison = first["id"]
                    angle_deg = angle(frames[first["frame_sequence"]]["actor_base_to_ee_rotation_columns"],
                                      frames[r["frame_sequence"]]["actor_base_to_ee_rotation_columns"])
            rot.append({"case": sid, "waypoint": r["id"], "nominal_deg": r["relative_yaw_deg"],
                        "angle_deg": angle_deg, "comparison": comparison, "valid": r["valid"],
                        "passing_transverse": r["rotation_sample"] and angle_deg is not None and
                        angle_deg >= 90.-ANGLE_TOLERANCE_DEG,
                        "position_mm": r.get("tracking_position_error_mm"),
                        "yaw_error_deg": r.get("tracking_orientation_error_deg"), "failure": r.get("failure"),
                        "actions": r.get("end_action_index", 0)-r.get("dispatch_action_index", 0)})
    write_csv(out / "direct_orientation.csv", direct)
    write_csv(out / "rotation_orientation.csv", rot)
    t = [x for x in rot if x["nominal_deg"] == 90]
    virtual = [x for x in direct if x["arm"] == "complementary" and x["view"] == "transverse"]
    receipt(out / "engineering.json", {
        "virtual_render_control_equal": sum(r["same_pixels"] for r in direct
                                           if r["arm"] == "complementary" and r["view"] == "transition"
                                           and r["same_pixels"] is not None),
        "virtual_transverse_same_pixels": sum(r["same_pixels"] for r in virtual if r["same_pixels"] is not None),
        "direct_transverse": {"planned": len(virtual), "valid": sum(r["valid"] for r in virtual),
                              "valid_within_tolerance": sum(r["angle_deg"] is not None and r["angle_deg"] >= 80
                                                            for r in virtual)},
        "rotation_transverse": {"planned": len(t), "valid": sum(r["valid"] for r in t),
                                "valid_within_tolerance": sum(r["passing_transverse"] for r in t)},
        "rotation_all": {"valid": sum(r["valid"] for r in rot), "planned": len(rot)},
        "direct_all": {"valid": sum(r["valid"] for r in direct), "planned": len(direct)},
        "plane_tolerance_deg": ANGLE_TOLERANCE_DEG})


def patch_features(image, row, col):
    """A 24 mm wide context centered on the measured echo, 6×6 pooled bins."""
    low, high = np.quantile(image, [.05, .95])
    z = np.clip((image-low)/max(high-low, 1e-6), 0., 1.)
    dr = np.arange(-20, 28)
    dc = np.arange(-24, 24)
    patch = z[(row[:, None, None]+dr[None, :, None]).clip(0, z.shape[0]-1),
              (col[:, None, None]+dc[None, None, :]).clip(0, z.shape[1]-1)]
    context = patch.reshape(len(row), 6, 8, 6, 8).mean(axis=(2, 4))
    return context.reshape(len(row), 36).astype(np.float32)


def hits(images, frames, rules, predictions=None, threshold=None):
    xyz, ids, cols, rows, score, context = [], [], [], [], [], []
    for r in frames:
        f = r["frame"]
        image = images[f]
        if predictions is None:
            depth, signal, qualified = cortical_peaks(image, rules)
            keep = np.flatnonzero(qualified.any(axis=0))
            if not len(keep):
                continue
            # No reference depth is used. The first qualified measured return
            # is a fixed public detector for both view families.
            at = qualified[:, keep].argmax(axis=0)
            row, strength = depth[at], signal[at, keep]
        else:
            depth, signal, none = (a[f] for a in predictions)
            keep = np.flatnonzero((signal >= threshold) & (signal > none))
            if not len(keep):
                continue
            row, strength = depth[keep], signal[keep]
        rot, origin = np.asarray(r["image_rotation"]), np.asarray(r["image_origin_mm"])
        xyz.append(origin + ((keep - image.shape[1]//2)*.5)[:, None]*rot[:, 0] + (row*.5)[:, None]*rot[:, 2])
        ids.append(np.full(len(row), f))
        rows.append(row)
        cols.append(keep)
        score.append(strength)
        context.append(patch_features(image, row, keep))
    if not xyz:
        return {"xyz": np.empty((0, 3)), "frame": np.empty(0, int), "row": np.empty(0, int),
                "col": np.empty(0, int), "score": np.empty(0), "patch": np.empty((0, 36))}
    return {k: np.concatenate(v) for k, v in zip(("xyz", "frame", "row", "col", "score", "patch"),
                                                  (xyz, ids, rows, cols, score, context), strict=True)}


def verify_new_echo(source, table, images, cloud, data_root, rules):
    raster = Path(source["public"]).parent
    label, seg, _, metadata, _ = chart_sources(data_root, source["anatomy"], SimpleNamespace(public=raster/"public"))
    sim = nib.load(label)
    sem = nib.load(seg)
    volume = np.asarray(sim.dataobj, dtype=np.uint8)
    raw_path = table / "privileged/direct_raw_labels.npz"
    hidden = npz(raw_path)["raw_labels"]
    inside = np.isin(hidden, BONE_CODES)
    viewer = jsonl(table / "privileged/direct_geometry.jsonl")
    visible = cloud["frame"]
    columns = cloud["col"]
    interface = inside.argmax(axis=1)
    physical = inside.any(axis=1)[visible, columns]
    frow = interface[visible, columns]
    close = np.abs(frow-cloud["row"]) <= DEPTH_TOLERANCE_PX
    unique = np.zeros(len(visible), bool)
    calibrated = np.zeros(len(visible), bool)
    xyz = np.zeros_like(cloud["xyz"])
    rot = np.asarray(metadata["native_to_base_rotation"])
    offset = np.asarray(metadata["native_to_base_translation_mm"])
    plane_rows = {x["frame"]: x for x in jsonl(table / "public/direct_poses.jsonl") if x["valid"]}
    for j, frame in enumerate(viewer):
        mask = visible == j
        public = plane_rows[j]
        origin = np.asarray(public["image_origin_mm"])
        basis = np.asarray(public["image_rotation"])
        private_origin = np.asarray(frame["human_image_origin_mm"])
        private_basis = np.asarray(frame["human_basis"])
        if not (np.allclose(origin, private_origin@rot.T+offset, atol=.005, rtol=0)
                and np.allclose(basis, rot@private_basis, atol=2e-5, rtol=0)):
            continue
        at = columns[mask]
        depth, _, qualified = cortical_peaks(images[j], rules)
        band = abs(depth[:, None] - frow[mask]) <= DEPTH_TOLERANCE_PX
        unique[mask] = (band & qualified[:, at]).sum(0) == 1
        calibrated[mask] = True
        xyz[mask] = origin + ((at - images.shape[2]//2)*.5)[:, None]*basis[:, 0] + (frow[mask]*.5)[:, None]*basis[:, 2]
    candidate = physical & close & unique & calibrated
    ray = {"xyz_mm": xyz[candidate], "frame": visible[candidate],
           "pixel_row": frow[candidate], "pixel_col": columns[candidate],
           "level": hidden[visible[candidate], frow[candidate], columns[candidate]]}
    label, safe, boundary, owners = owner_labels(ray, sim, volume, sem, metadata, table, V5CFG,
                                                 raw_label_path=raw_path)
    annotation = {"level": ray["level"], "label": label, "owner_ijk": owners}
    _, center = anatomy_geometry(volume, sim.affine)
    side_labels(annotation, sim.affine, center, V5CFG["boundary_side_deadband_mm"])
    axial = annotation["side"]
    q = dict(candidate_returns=len(visible), no_first_bone=int((~physical).sum()),
             depth_mismatch=int((physical & ~close).sum()), multiple_or_missing_echo=int((physical & close & ~unique).sum()),
             transform_mismatch=int((~calibrated).sum()), accepted_before_ownership=int(candidate.sum()),
             boundary=int((safe & boundary).sum()), unowned=int((~safe | (label < 0)).sum()))
    qualified = safe & ~boundary & (label >= 0) & ((axial >= 0) | (label == 3))
    return np.flatnonzero(candidate)[qualified], {k: annotation[k][qualified] for k in annotation}, q


def source_context(archive_path, select):
    """Patch from the strongest original accepted A2 return per measured bin."""
    raw, fused, mapping = measured(archive_path)
    result = np.empty((len(select), 36), dtype=np.float32)
    if not len(select):
        return result, raw, fused, mapping
    order = np.lexsort((np.arange(len(mapping)), -raw["score"], mapping))
    best = order[np.searchsorted(mapping[order], select)]
    return best, raw, fused, mapping


def baseline_context(source, raw, samples):
    path = Path(source["public"]) / "ultrasound.npz"
    images = npz(path)["ultrasound"]
    result = np.empty((len(samples), 36), dtype=np.float32)
    for fid in np.unique(raw["frame"][samples]):
        hit = raw["frame"][samples] == fid
        j = samples[hit]
        result[hit] = patch_features(images[fid], raw["pixel_row"][j].astype(int), raw["pixel_col"][j].astype(int))
    return result


def case_data(root, out, plan, case, role, rules, net=None, source_capture=None):
    table = (source_capture or out) / "full" / case / "direct"
    manifest = table / "public/direct_poses.jsonl"
    rows = jsonl(manifest)
    poses = {(r["pair"], r["arm"]): r for r in rows}
    good = [j for j, arm in poses if arm == "same-plane"
            and poses[j, arm]["valid"] and poses[j, "complementary"]["valid"]]
    images = npz(table / "public/direct_ultrasound.npz")["ultrasound"]
    public = [r for r in rows if r["pair"] in good]
    source = {**plan["cases"][case], "anatomy": case}
    if net:
        from .stage1_learned_surface import normalize
        from .stage1_model_a_v2 import columns
        from .stage1_model_a_v3 import configuration

        normalized = normalize(images).numpy().astype(np.float16).astype(np.float32)
        class VirtualImages:
            def batch(self, ix):
                import torch
                return torch.from_numpy(normalized[ix]), None

        model, seal, actor_root = net
        prediction = columns(model, VirtualImages(), np.arange(len(images)), configuration())
        minimum = seal["threshold"]
    else:
        prediction = minimum = None
    raw = {arm: hits(images, [r for r in public if r["arm"] == arm], rules, prediction, minimum)
           for arm in FORMS[2:4]}
    pub_sha = emit(out / "actor_observations" / f"{case}.npz",
                   **{f"{arm}_{key}": values for arm, a in raw.items() for key, values in a.items()})
    receipt(out / "actor_observations" / f"{case}.json", {"arrays": pub_sha, "role": role,
               "images": file_sha256(table/"public/direct_ultrasound.npz"), "poses": file_sha256(manifest),
               "matched_budget": len(good),
               "measurement": "split-local scratch MA3" if net else "first qualified public echo per image ray",
               "checkpoint": seal["checkpoint"] if net else None})
    truth, ref_sha = reference(root / V17, case)
    a2 = (actor_root if net else root / V3) / "reconstruction/A2" / case
    _, fused, _ = measured(a2)
    distance, matched = cKDTree(fused["xyz_mm"]).query(truth["xyz"])
    truth_seen = distance <= MATCH_MM
    arm_records, data = {}, {}
    for arm, cloud in raw.items():
        valid, annotations, funnel = verify_new_echo(source, table, images, cloud, root, rules)
        data[arm] = (valid, annotations)
        if len(valid):
            near, index = cKDTree(cloud["xyz"][valid]).query(truth["xyz"])
            n_take = near <= MATCH_MM
            labels = annotations["label"][index]
            match = n_take & (labels == truth["part"])
        else:
            n_take = match = np.zeros(len(truth["part"]), bool)
        d, nearest = cKDTree(cloud["xyz"]).query(truth["xyz"])
        arm_records[arm] = (d <= MATCH_MM, nearest)
        owned_frames = cloud["frame"][valid]
        frames_midline, frames_bilateral, sacral_frames = 0, 0, 0
        for fid in np.unique(owned_frames):
            at = owned_frames == fid
            label, side = annotations["label"][at], annotations["side"][at]
            frames_midline += np.any(label == 2)
            frames_bilateral += (np.any((label < 2) & (side == 0)) and np.any((label < 2) & (side == 1)))
            sacral_frames += np.any(label == 3)
        receipt(out / "evaluator_observations" / case / f"{arm}.json",
               {"funnel": funnel, "midline_frames": frames_midline, "bilateral_frames": frames_bilateral,
                "sacrum_supported_frames": sacral_frames, "verified_return_rays": len(valid), "physical_first_echo_bin": int(n_take.sum()),
                "newly_seen_fixed_bins": int((~truth_seen & n_take).sum()),
                "reobserved_fixed_bins": int((truth_seen & n_take).sum()),
                "observed_correct_part_bins": int(match.sum()), "reference": ref_sha, "actor": pub_sha,
                "ownership_sha256": emit(out/"evaluator_observations"/case/f"{arm}.npz",
                    ray_index=valid, voxel=annotations["owner_ijk"], part=annotations["label"],
                    level=annotations["level"], side=annotations["side"])})
    i = np.flatnonzero(truth_seen & arm_records["same-plane"][0] & arm_records["complementary"][0])
    if not len(i):
        return
    # All variants use identical bins and exactly the same label/readout targets.
    samples, old, _, _ = source_context(a2, matched[i])
    baseline = baseline_context(source, old, samples)
    xyz = fused["xyz_mm"][matched[i]]
    geometry = xyz - np.median(fused["xyz_mm"], axis=0)
    geo = np.column_stack((geometry/30., abs(geometry[:, 1])/30.))
    same = raw["same-plane"]["patch"][arm_records["same-plane"][1][i]]
    complementary = raw["complementary"]["patch"][arm_records["complementary"][1][i]]
    rng = np.random.default_rng(330033)
    emit(out / "matched_support" / f"{case}.npz", i=i, xyz=xyz, geometry=geo, original=baseline,
         **{"same-plane": same, "complementary": complementary, "shuffled": complementary[rng.permutation(len(i))]},
         part=truth["part"][i], level=truth["owner"][i], side=truth["side"][i])


def fitted_values(train, test, task, feature, out=None):
    def get(row, task_type):
        x = row["geometry"]
        if feature != "geometry":
            x = np.column_stack((x, row["original"]))
        if feature in FORMS[2:]:
            x = np.column_stack((x, row[feature]))
        if task_type == "TP-SAP":
            keep = np.isin(row["part"], [0, 1])
            return x[keep], row["part"][keep]
        if task_type == "lumbar-Sacrum":
            return x, (row["part"] == 3).astype(int)
        xyz = row["xyz"]
        i, j = np.triu_indices(len(x), k=1)
        offset = row["level"]
        pair = (np.linalg.norm(xyz[i]-xyz[j], axis=1) <= 28) & (offset[i] > 0) & (offset[j] > 0)
        i, j = i[pair], j[pair]
        y = (offset[i] == offset[j]).astype(int)
        keep = np.concatenate([np.flatnonzero(y == k)[::max(1, 1 + int((y == k).sum())//320)] for k in (0, 1)])
        return abs(x[i[keep]]-x[j[keep]]), y[keep]

    inputs = [get(x, task) for x in train.values()]
    if not inputs:
        return [], "Missing fitting anatomy"
    x, y = (np.concatenate(k) for k in zip(*inputs, strict=True))
    if len(np.unique(y)) != 2:
        return [], "Missing one fitted class"
    w = np.concatenate([np.full(len(yy), 1./max(1, len(yy))) for _, yy in inputs])
    w *= len(w)/w.sum()
    model = LogisticRegression(C=.2, max_iter=1000).fit(x, y, sample_weight=w)
    scores = []
    for sid, row in test.items():
        xt, yt = get(row, task)
        if len(np.unique(yt)) != 2:
            continue
        p = model.predict_proba(xt)[:, 1]
        scores.append({"case": sid, "task": task, "features": feature, "examples": len(yt),
                       "balanced_accuracy": balanced_accuracy_score(yt, p >= .5), "auc": roc_auc_score(yt, p)})
    if out and scores:
        receipt(out, {"coef": model.coef_, "intercept": model.intercept_, "fitting": list(train),
                      "held": [s["case"] for s in scores], "fitting_rows": len(y)})
    return scores, None if scores else "No validation anatomy had both classes on matched support"


def model_a(net_root):
    import torch
    from .stage1_model_a_v2 import model_for

    torch.set_num_threads(2)
    route = net_root / "outer"
    checkpoint = route/"fits/outer/A2/checkpoint.pt"
    seal = sealed(checkpoint.with_name("seal.json"))
    check(checkpoint, seal["checkpoint"])
    model = model_for("MA3").eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model, seal, route


def run(root, out, detector=None):
    entries = sealed(out / "capture_plan.json")["entries"]
    roles = {r["case"]: r["role"] for r in entries if r["arm"] == "direct"}
    acquisition_summary(out, roles)
    plan = sealed(root / V17 / "plan.json")
    rules = read_json(Path(read_json(RASTER)["echo_rule_source"]))
    source = out
    net = model_a(detector) if detector else None
    if net:
        fit = set(net[1]["split"]["fit"])
        if any((role == "fit") != (sid in fit) for sid, role in roles.items()):
            raise ValueError("Pilot evaluation role overlaps scratch MA3 training")
        out = source / "learned_readout"
    for sid, role in roles.items():
        case_data(root, out, plan, sid, role, rules, net, source)
        print("Qualified registered pilot", sid, role, flush=True)
    matched = {sid: npz(out/"matched_support"/f"{sid}.npz") for sid in roles
               if (out/"matched_support"/f"{sid}.npz").exists()}
    tr = {sid: a for sid, a in matched.items() if roles[sid] == "fit"}
    va = {sid: a for sid, a in matched.items() if roles[sid] == "inner"}
    scores, groups = [], []
    for task in ("TP-SAP", "lumbar-Sacrum", "same-vertebra"):
        for feature in FORMS:
            rows, limitation = fitted_values(tr, va, task, feature, out/"probes"/f"{task}-{feature}.json")
            scores.extend(rows)
            groups.append({"task": task, "features": feature, "validation_anatomies": len(rows),
                           "mean_auc": float(np.mean([r["auc"] for r in rows])) if rows else None,
                           "mean_balanced_accuracy": float(np.mean([r["balanced_accuracy"] for r in rows])) if rows else None,
                           "limitation": limitation})
    if scores:
        write_csv(out / "information-case.csv", scores)
    write_csv(out / "information-summary.csv", groups)
    receipt(out/"information.json", {"measured_joint_benchmark_changed": False,
                "fitting_anatomies": list(tr), "validation_anatomies": list(va),
                "matched_bins": {s: len(z["i"]) for s, z in matched.items()},
                "methods": FORMS, "independent_samples": "anatomies", "summary": groups})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--learned-readout", type=Path)
    args = p.parse_args()
    run(args.root, args.out, args.learned_readout)
