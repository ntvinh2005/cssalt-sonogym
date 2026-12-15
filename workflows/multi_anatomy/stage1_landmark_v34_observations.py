"""Score achieved transverse sweeps and qualify calibrated visible events."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v33_capture import jsonl
from .stage1_landmark_v5_data import BONE_CODES
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v34_counting import BONE, GAP, SACRUM, UNKNOWN, observed_oracles

AMBIGUOUS = -2
CLASS_NAMES = {UNKNOWN:"unknown", AMBIGUOUS:"ambiguous", SACRUM:"sacrum", GAP:"gap", BONE:"bone"}
PIXEL_MM = .5


def rotation_angles(normal, original):
    normalized = normal / np.linalg.norm(normal, axis=-1, keepdims=True)
    original = original / np.linalg.norm(original, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip(abs(np.sum(normalized * original, axis=-1)), 0, 1)))


def read_acquisition(out, cfg):
    """Keep attempted robot slots and pair controls even if acquisition failed."""
    rows, tables = [], {}
    for role in ("fit", "inner"):
        for case in cfg[role]:
            phase = "preflight" if case in cfg["preflight"] else "full"
            path = out / phase / case
            if not (path/"direct/public/direct_poses.jsonl").exists():
                continue
            direct = jsonl(path/"direct/public/direct_poses.jsonl")
            same = {d["pair"]:d for d in direct if d["arm"] == "same-plane" and d["valid"]}
            if not same:
                continue
            normal_bank = {k:np.asarray(krow["image_rotation"])[:, 1] for k, krow in same.items()}
            baseline = np.median(list(normal_bank.values()), axis=0)
            for d in direct:
                position = d.get("image_origin_mm")
                angle = None
                if d["valid"]:
                    angle = float(rotation_angles(np.asarray(d["image_rotation"])[:, 1],
                                                  normal_bank.get(d["pair"], baseline)))
                rows.append(dict(case=case, role=role, arm=d["arm"], lane=d["sweep"], waypoint=d["pair"],
                                 image=d.get("frame"), valid=d["valid"], plane_deg=angle,
                                 calibrated=d.get("registration_error_mm") is not None and d["registration_error_mm"] <= .02,
                                 cranial_mm=None if position is None else -position[0], failure=d.get("reason")))
            direct_checked = [
                {**d,"valid":d["valid"] and (d["arm"]=="same-plane" or
                 float(rotation_angles(np.asarray(d["image_rotation"])[:,1],
                                       normal_bank.get(d["pair"],baseline))) >= cfg["min_plane_rotation_deg"])}
                for d in direct]
            tables[(case, "direct")] = (path/"direct", direct_checked)
            if not (path/"sweep/raster_commands.jsonl").exists():
                continue
            ledger = jsonl(path/"sweep/raster_commands.jsonl")
            if not (path/"sweep/public/frames.jsonl").exists():
                public = {}
            else:
                public = {f["frame_sequence"]:f for f in jsonl(path/"sweep/public/frames.jsonl")}
            physical = []
            for d in ledger:
                status = public.get(d.get("frame_sequence"))
                qualified = bool(d["valid"] and status and status["image_valid"] and status["workspace_ok"] and status["contact_ok"])
                angle = None
                position = None
                calibrated = False
                if qualified:
                    rotation = np.asarray(status["actor_base_to_ee_rotation_columns"])
                    position = status["calibrated_image_origin_robot_base_mm"]
                    angle = float(rotation_angles(rotation[:, 1], normal_bank.get(d["id"], baseline)))
                    calibrated = bool(np.isfinite(position).all() and np.allclose(rotation.T@rotation,np.eye(3),atol=1e-5)
                                      and status["pixel_resolution_mm"] == PIXEL_MM)
                    physical.append(dict(frame=status["image_archive_index"], sweep=d["lane"], pair=d["id"],
                                         arm="robot-transverse", image_rotation=rotation, image_origin_mm=position,
                                         contact_mm=status["calibrated_contact_robot_base_mm"],
                                         valid=calibrated and angle >= cfg["min_plane_rotation_deg"]))
                rows.append(dict(case=case, role=role, arm="robot-transverse", lane=d["lane"], waypoint=d["id"],
                                 image=None if not status else status["image_archive_index"], valid=qualified,
                                 plane_deg=angle, calibrated=calibrated,
                                 cranial_mm=None if position is None else -position[0], failure=d.get("failure")))
            if physical:
                tables[(case, "sweep")] = (path/"sweep", physical)
    return rows, tables


def summarize(rows, cfg):
    output = []
    for scene in sorted({(r["case"], r["role"], r["arm"], r["lane"]) for r in rows}):
        case, role, arm, lane = scene
        all_rows = [r for r in rows if (r["case"], r["role"], r["arm"], r["lane"]) == scene]
        accepted = [r for r in all_rows if r["valid"] and r["calibrated"] and r["plane_deg"] is not None and
                    (arm == "same-plane" or r["plane_deg"] >= cfg["min_plane_rotation_deg"])]
        stations = np.array([r["cranial_mm"] for r in accepted])
        delta = np.diff(stations)
        angles = [r["plane_deg"] for r in accepted]
        output.append(dict(case=case, role=role, arm=arm, lane=lane, attempts=len(all_rows), accepted=len(accepted),
                           arc_mm=float(np.ptp(stations)) if len(stations) else 0,
                           max_step_mm=float(np.max(abs(delta))) if len(delta) else None,
                           coverage_interruptions=int(np.sum(abs(delta)>cfg["max_sweep_discontinuity_mm"])),
                           direction_errors=int(np.sum(delta < -1)) if lane == 0 else int(np.sum(delta > 1)) if lane == 1 else None,
                           min_angle_deg=float(min(angles)) if angles else None,
                           median_angle_deg=float(np.median(angles)) if angles else None,
                           max_angle_deg=float(max(angles)) if angles else None,
                           passed=bool(lane == 0 and arm == "robot-transverse" and len(delta) and
                                       len(accepted) >= cfg["min_valid_forward_fraction"]*len(all_rows))))
    return output


def detector(images, v33):
    """Reuse the split-local frozen Model A as a measured cortical return detector."""
    import torch
    from .stage1_landmark_v33_information import model_a
    from .stage1_learned_surface import normalize
    from .stage1_model_a_v2 import columns
    from .stage1_model_a_v3 import configuration

    model, seal, _ = model_a(v33/"nested")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    values = normalize(images).numpy().astype(np.float16).astype(np.float32)

    class Frames:
        def batch(self, idx):
            return torch.from_numpy(values[idx]).to(device), None

    depth, prob, none = columns(model, Frames(), np.arange(len(images)), configuration())
    return depth, (prob >= seal["threshold"]) & (prob > none), seal["checkpoint"], seal["split"]["fit"]


def first_returns(raw, depth, accepted, valid):
    """Qualification against native first interfaces, within three 0.5 mm pixels."""
    bone = np.isin(raw, BONE_CODES)
    first = bone.argmax(axis=1)
    usable = accepted & bone.any(axis=1) & (abs(first - depth) <= 3) & valid[:, None]
    labels = np.take_along_axis(raw, first[:, None, :], axis=1).squeeze(1)
    return np.where(usable, labels, 0), first, bone.any(axis=1), usable


def echo_cloud(pose, basis, first, usable, labels):
    f, c = np.nonzero(usable)
    row = first[f, c]
    xyz = pose[f] + (c-first.shape[1]//2)[:,None]*PIXEL_MM*basis[f,:,0] + row[:,None]*PIXEL_MM*basis[f,:,2]
    return xyz, labels[f,c], f


def visible_window(chords, origin, basis, first, any_bone, accepted, observed, columns):
    """Require a calibrated open posterior window and supported adjoining cortices."""
    local = (chords-origin) @ basis
    cross = local[:,0,1] * local[:,1,1] < 0
    near_side = (abs(local[:,:,0]).max(1) < 27) & (local[:,:,2].min(1) > 3) & (local[:,:,2].max(1) < 75)
    ids = np.flatnonzero(cross & near_side)
    hits, points = [], []
    for j in ids:
        a, b = local[j]
        u = -a[1]/(b[1]-a[1])
        if not .18 <= u <= .82:
            continue
        pos = a + u*(b-a)
        c = int(round(pos[0]/PIXEL_MM + columns//2))
        band = slice(max(0,c-2),min(columns,c+3))
        # No observed bone between the probe and this registered posterior
        # window. Retain a deeper accepted return as measured image evidence.
        clear = (~any_bone[band]) | (first[band]*PIXEL_MM > pos[2] + 1.5)
        echo_behind_window = accepted[band] & any_bone[band] & observed[band] & clear
        if clear.mean() >= .8 and echo_behind_window.sum() >= 2:
            hits.append(j)
            points.append([pos[2]/PIXEL_MM, c])
    return np.array(hits, dtype=int), points


def event_labels(raw, assumed, valid, positions, rotations, geometry, *, min_echo_columns=8):
    depth, accepted = assumed
    labelled, first, any_bone, usable = first_returns(raw, depth, accepted, valid)
    xyz, level, source = echo_cloud(positions, rotations, first, usable, labelled)
    trees = {}
    for code in range(25, 32):
        selected = level == code
        if selected.any():
            trees[code] = cKDTree(xyz[selected]), source[selected]
    events = np.full(len(valid), UNKNOWN)
    ordinal = np.zeros(len(valid), dtype=np.int8)
    visibility = []
    for i in range(len(valid)):
        trace = dict(gap_candidates=[], windows=[], upper_lower_support=[], first_hit_columns=0,
                     bone_code=0, verified_anchor=False)
        visibility.append(trace)
        if not valid[i]:
            continue
        middle = slice(raw.shape[2]//2 - 24, raw.shape[2]//2 + 24)
        ids = labelled[i,middle]
        counts = Counter(int(x) for x in ids if 25 <= x <= 31)
        trace["first_hit_columns"] = sum(counts.values())
        qualified_gap = []
        for upper, chords in geometry.items():
            lower = upper-1
            if upper not in trees or lower not in trees:
                continue
            candidates, points = visible_window(chords, positions[i], rotations[i], first[i], any_bone[i],
                                                accepted[i], usable[i], raw.shape[2])
            if not len(candidates):
                continue
            trace["gap_candidates"].append(upper)
            support = []
            for end, group in enumerate((upper, lower)):
                tree, frame_index = trees[group]
                distances, index = tree.query(chords[candidates, end], k=min(4, tree.n))
                distances = distances.reshape(len(candidates), -1)
                view = frame_index[index].reshape(len(candidates), -1)
                close_pose = np.linalg.norm(positions[view] - positions[i], axis=-1) <= 20
                support.append(np.sum((distances <= 5) & close_pose, axis=1))
            both = (support[0] >= 2) & (support[1] >= 2)
            if both.any():
                qualified_gap.append(upper)
                trace["windows"].extend(points[j] for j in np.flatnonzero(both))
                trace["upper_lower_support"].append([upper, int(both.sum())])
        dominant, count = counts.most_common(1)[0] if counts else (0,0)
        sacral_support = counts[25]+counts[26]
        total = sum(counts.values())
        if len(qualified_gap) == 1:
            events[i] = GAP
            ordinal[i] = qualified_gap[0] - 26
        elif len(qualified_gap) > 1:
            events[i] = AMBIGUOUS
        elif trace["gap_candidates"]:
            events[i] = AMBIGUOUS
        elif sacral_support >= min_echo_columns and sacral_support >= .8 * total:
            events[i] = SACRUM
            # A confidently measured sacral surface establishes presence.
            # The counting oracle still needs the observed anatomic chain.
            trace["verified_anchor"] = True
        elif dominant >= 27 and count >= min_echo_columns and count >= .8 * total:
            events[i] = BONE
            trace["bone_code"] = dominant
            ordinal[i] = dominant - 26
        elif total >= min_echo_columns:
            events[i] = AMBIGUOUS
    return events, ordinal, visibility, xyz, level, source


def capture_files(path, mode):
    prefix = "direct_" if mode == "direct" else ""
    manifest = "direct_poses.jsonl" if mode == "direct" else "frames.jsonl"
    geometry = "direct_geometry.jsonl" if mode == "direct" else "annotations.jsonl"
    return (path/f"public/{prefix}ultrasound.npz", path/f"privileged/{prefix}raw_labels.npz",
            path/f"public/{manifest}", path/f"privileged/{geometry}")


def qualify(case, role, mode, path, poses, root, v33, out, cfg):
    image_path, raw_path, manifest, geom_path = capture_files(path, mode)
    private = jsonl(geom_path)
    images = npz(image_path)["ultrasound"]
    raw = npz(raw_path)["raw_labels"]
    assert images.shape == raw.shape
    label_path = root/"stage1-model-b-v15-4-20261210/annotations"/f"{case}.npz"
    label_card = sealed(label_path.with_suffix(".json"))
    check(label_path, label_card["arrays_sha256"])
    original = npz(label_path)
    geometry = {code:original[f"geometry_{code}"] for code in range(27,32)}
    valid = np.zeros(len(images), dtype=bool)
    position = np.zeros((len(images),3))
    rotation = np.zeros((len(images),3,3))
    lane = np.full(len(images), -1, dtype=np.int8)
    kind = np.full(len(images), "INVALID", dtype="<U17")
    pair = np.full(len(images), -1, dtype=np.int32)
    for frame in poses:
        i = frame.get("frame")
        if frame["valid"] and i is not None:
            position[i] = frame["image_origin_mm"]
            rotation[i] = frame["image_rotation"]
            lane[i], kind[i], pair[i] = frame["sweep"], frame["arm"], frame["pair"]
            valid[i] = np.std(images[i]) > 1e-8
    public_valid = valid.copy()
    if mode == "sweep":
        for row in private:
            i = row["raw_label_archive_index"]
            valid[i] &= row.get("raw_to_acoustic_bone_mismatch_pixels", 1) == 0
            valid[i] &= row.get("public_plane_lattice_error_mm", 1) <= .02
    else:
        for frame in poses:
            if frame["valid"]:
                valid[frame["frame"]] &= frame["registration_error_mm"] <= .02
        public_valid = valid.copy()
    depth, accept, checkpoint, detector_fit = detector(images, v33)
    if role == "inner" and case in detector_fit:
        raise ValueError("Detection qualification model was fitted on inner validation anatomy")
    # Actor-visible echoes are generated before evaluator qualification. The
    # only exclusions come from image/pose validity and the public detector.
    f, c = np.nonzero(accept & public_valid[:,None])
    echoes = (position[f] + (c-images.shape[2]//2)[:,None]*PIXEL_MM*rotation[f,:,0] +
              depth[f,c,None]*PIXEL_MM*rotation[f,:,2])
    echo_path = out/case/f"{mode}_public_echoes.npz"
    echo_sha = emit(echo_path, xyz=echoes, frame=f, pixel_col=c, pixel_row=depth[f,c],
                    arm=kind[f], lane=lane[f], origin=position[f], rotation=rotation[f])
    receipt(echo_path.with_suffix(".json"),dict(arrays=echo_sha, image=file_sha256(image_path),
                      pose=file_sha256(manifest), detector=checkpoint, role=role))
    # Compare each plane on its own measured support. Dense frames may enrich
    # the fitting comparison and remain outside the budget-matched arm.
    banks = [("robot", valid)] if mode == "sweep" else [
        ("longitudinal", valid & (kind == "same-plane")),
        ("transverse", valid & (kind == "complementary")),
        ("dense", valid & np.isin(kind, ["complementary","dense-transverse"]))]
    case_results = []
    for arm, take in banks:
        if not take.any():
            continue
        ids = np.flatnonzero(take)
        if arm == "dense":
            ids = ids[np.argsort(position[ids,0])[::-1]]
        idx = np.arange(len(ids))
        vals = (depth[ids], accept[ids])
        events, ordinal, audit, xyz, level, source = event_labels(raw[ids], vals, take[ids],
                           position[ids], rotation[ids], geometry)
        outdir = out / case / arm
        actor_path = outdir/"observations.npz"
        actor_sha = emit(actor_path, ultrasound=images[ids], position=position[ids],
                         rotation=rotation[ids], lane=lane[ids], pair=pair[ids], frame=ids,
                         valid=take[ids])
        witness = emit(outdir/"supervision.npz", event=events, ordinal=ordinal)
        verified = idx[[p["verified_anchor"] for p in audit]]
        oracle = observed_oracles(events, ordinal, -position[ids,0], take[ids], verified, cfg)
        comparisons = []
        for j in idx:
            comparisons.append(dict(frame=int(j), image=int(ids[j]), label=CLASS_NAMES[events[j]],
                                    gap_reference_number=int(ordinal[j]) if events[j] == GAP else None, **audit[j]))
        path_sha = file_sha256(label_path)
        summary = dict(case=case, role=role, arm=arm, valid=len(ids),
                       **{name:int(np.sum(events == value)) for value,name in CLASS_NAMES.items()},
                       visible_gap_events=int(np.unique(ordinal[events == GAP]).size),
                       eligible_complete=oracle["eligible_complete"],
                       **{k:oracle["oracle"][k]["correct"] for k in ("O1","O2","O3")})
        receipt(outdir/"receipt.json", dict(observations=actor_sha, supervision=witness,
                    images=file_sha256(image_path), raw_qualification=file_sha256(raw_path),
                    pose_manifest=file_sha256(manifest), calibration_audit=file_sha256(geom_path),
                    proxy_sha256=path_sha, detector=checkpoint, detector_training=detector_fit,
                    summary=summary, oracle=oracle, evaluator_frames=comparisons))
        case_results.append(summary)
    return case_results


def run(acquisition, root, v33, out, cfg, engineering_only):
    rows, tables = read_acquisition(acquisition,cfg)
    if not rows:
        raise ValueError("No synchronized V34 capture")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"achieved_poses.csv", rows)
    write_csv(out/"acquisition.csv", summarize(rows,cfg))
    if engineering_only:
        return
    result = []
    for (case,mode),(path,poses) in tables.items():
        role = "fit" if case in cfg["fit"] else "inner"
        summary = qualify(case,role,mode,path,poses,root,v33,out,cfg)
        result.extend(summary)
        print(case, mode, summary, flush=True)
    write_csv(out/"event_coverage.csv", result)
    qualified = {}
    for arm in ("robot", "transverse", "dense"):
        selected = [r for r in result if r["arm"] == arm]
        qualified[arm] = {
            role:[r["case"] for r in selected if r["role"] == role and r["sacrum"] > 0 and r["bone"] > 0
                  and r["visible_gap_events"] >= cfg["min_verified_gap_events_per_eligible_anatomy"]]
            for role in ("fit","inner")}
    gate = {arm: len(v["fit"]) >= cfg["min_fit_anatomies_each_class"] and
            len(v["inner"]) >= cfg["min_inner_anatomies_each_class"] for arm,v in qualified.items()}
    receipt(out/"gate.json", dict(qualified=qualified, eligible=gate, examples=result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("acquisition", "root", "v33", "out", "protocol"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--engineering-only", action="store_true")
    p = parser.parse_args()
    run(p.acquisition,p.root,p.v33,p.out,json.loads(p.protocol.read_text())["pilot"],p.engineering_only)


if __name__ == "__main__":
    main()
