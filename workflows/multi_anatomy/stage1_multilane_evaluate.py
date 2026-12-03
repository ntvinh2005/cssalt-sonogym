"""Evaluate sealed raster point clouds against independently sampled bone surfaces."""

import argparse
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
import yaml

from run_stage1_confirmation import file_sha256, read_json, read_jsonl, validate_seal, write_json
from .stage1_multilane_actor import public_frames
from .stage1_multilane_clouds import cortical_peaks, fuse, image_points, read_cloud, stack, subset, write_cloud

LEVELS = {"S1": 26, "L5": 27, "L4": 28}
SOURCE_MAP = Path("source/spinal_surgery/spinal_surgery/lab/sensors/cfgs/label_conversion.yaml")
SPACING = 1.5


def exterior_faces(volume, mask):
    points, dimensions, labels = [], [], []
    for axis in range(3):
        for sign in (-1, 1):
            neighbor = np.zeros_like(mask)
            src, dst = [slice(None)] * 3, [slice(None)] * 3
            src[axis], dst[axis] = (slice(1, None), slice(None, -1)) if sign > 0 else (slice(None, -1), slice(1, None))
            neighbor[tuple(dst)] = mask[tuple(src)]
            ix = np.argwhere(mask & ~neighbor)
            vertices = (ix.astype(float) + .5) * SPACING
            vertices[:, axis] += sign * SPACING / 2
            points.append(vertices)
            dimensions.append(np.full(len(ix), axis, dtype=np.int8))
            labels.append(volume[tuple(ix.T)])
    return np.concatenate(points), np.concatenate(dimensions), np.concatenate(labels)


def face_distances(points, centers, dimensions):
    if len(points) == 0:
        return np.empty(0)
    tree = cKDTree(centers)
    k = min(16, len(centers))
    sizes = np.full((3, 3), SPACING / 2)
    np.fill_diagonal(sizes, 0.0)
    answer = []
    for start in range(0, len(points), 4096):
        p = points[start:start+4096]
        nearest, ix = tree.query(p, k=k)
        nearest, ix = nearest.reshape(len(p), k), ix.reshape(len(p), k)
        dist = np.linalg.norm(np.maximum(np.abs(p[:, None] - centers[ix]) - sizes[dimensions[ix]], 0), axis=2).min(1)
        extent = SPACING / np.sqrt(2)
        if k < len(centers):
            for j in np.flatnonzero(nearest[:, -1] < dist + extent):
                options = tree.query_ball_point(p[j], dist[j] + extent)
                d = np.linalg.norm(np.maximum(np.abs(p[j] - centers[options]) - sizes[dimensions[options]], 0), axis=1)
                dist[j] = d.min()
        answer.append(dist)
    return np.concatenate(answer)


def describe(d, radius):
    if not len(d):
        return {"count": 0, "within": {"1": None, "2": None, "5": None}, "outlier_fraction": None,
                "median_mm": None, "p90_mm": None, "p95_mm": None}
    return {"count": len(d), "within": {str(t): float(np.mean(d <= t)) for t in (1, 2, 5)},
            "outlier_fraction": float(np.mean(d > radius)), "median_mm": float(np.median(d)),
            "p90_mm": float(np.quantile(d,.9)), "p95_mm": float(np.quantile(d,.95))}


def coverage(predicted, reference, radius):
    if not len(reference):
        return {"hit": 0, "n": 0, "fraction": None}
    good = int(np.count_nonzero(cKDTree(predicted).query(reference)[0] <= radius)) if len(predicted) else 0
    return {"hit": good, "n": len(reference), "fraction": good/len(reference)}


def evaluate(capture, actor, output, entry, config):
    seal = actor / "seal.json"
    validate_seal(seal)
    receipt = read_json(seal)
    for name, h in receipt["files"].items():
        if file_sha256(actor / name) != h:
            raise ValueError("actor seal differs from the recorded predictions")
    if (file_sha256(capture / "public/frames.jsonl") != receipt["public_frames_sha256"]
            or file_sha256(capture / "public/ultrasound.npz") != receipt["public_ultrasound_sha256"]):
        raise ValueError("public inputs changed after the actor seal")
    output.mkdir(parents=True, exist_ok=False)
    rules = read_json(Path(config["echo_rule_source"]))
    label_path = Path(entry["native_label"])
    if file_sha256(label_path) != entry["native_label_sha256"]:
        raise ValueError("reference asset digest mismatch")
    volume = np.asarray(nib.load(label_path).dataobj, dtype=np.uint8)
    source_ids = [int(k) for k, v in yaml.safe_load(SOURCE_MAP.read_text()).items() if int(v) == 13]
    bone_lookup = np.isin(np.arange(256), source_ids)
    mask = bone_lookup[volume]
    xyz_native, dims, labels = exterior_faces(volume, mask)
    private = read_jsonl(capture / "privileged/annotations.jsonl")
    with np.load(capture / "privileged/raw_labels.npz", allow_pickle=False) as source:
        raw = source["raw_labels"]
    if len(raw) != len(private) or len(raw) != receipt["snapshot_count_including_home"]:
        raise ValueError("reference rows differ")
    r1, r2, frames = [], [], []
    counts = {level: Counter() for level in LEVELS}
    pose_checks = []
    origin = None
    prior_rotation, prior_translation = None, None
    bound = np.array(volume.shape)-1
    u, v = np.meshgrid((np.arange(150)-75)*.5, np.arange(200)*.5)
    for (meta, image, observation), protected, labels_in_image in zip(public_frames(capture / "public"), private, raw):
        if any(meta[k] != protected[k] for k in ("session_id", "frame_sequence", "frame_sha256")):
            raise ValueError("public and protected reference identity mismatch")
        rotation = np.asarray(observation.rotation) @ np.asarray(protected["human_to_ee_rotation_columns"]).T
        translation = np.asarray(observation.position_mm) - rotation @ (1000*np.asarray(protected["human_to_ee_position_m"]))
        if origin is None:
            origin = np.asarray(observation.contact_mm)
            prior_rotation, prior_translation = rotation, translation
        residual = float(np.linalg.norm(translation - prior_translation))
        pose_checks.append([protected["public_plane_lattice_error_mm"], residual, np.linalg.norm(rotation-prior_rotation)])
        if residual > .02 or pose_checks[-1][2] > 1e-5:
            raise ValueError("patient-to-base transform drift during sweep")
        if "lane_id" not in meta:
            continue
        zcam = np.asarray(observation.rotation)
        h_origin = (np.asarray(observation.image_origin_mm)-translation) @ rotation
        h_basis = rotation.T @ zcam
        native = (h_origin + u[...,None]*h_basis[:,0] + v[...,None]*h_basis[:,2]) / SPACING
        inside = ((native >= 0) & (native <= bound)).all(2)
        indices = np.clip(native, 0, bound).astype(int)
        native_labels = volume[indices[...,0],indices[...,1],indices[...,2]]
        replay_mismatch = int(np.count_nonzero(native_labels != labels_in_image))
        hit = bone_lookup[labels_in_image] & inside
        col = np.flatnonzero(hit.any(axis=0))
        row = hit.argmax(axis=0)[col]
        label = labels_in_image[row,col]
        first = image_points(observation, row, col, np.ones(len(row)), meta)
        r1.append({**first, "level": label})
        depth, score, qualified = cortical_peaks(image, rules)
        match = qualified[:,col] & (np.abs(depth[:,None]-row) <= config["oracle_echo_match_depth_pixels"])
        keep = match.any(axis=0)
        retained = subset(first, keep)
        strong = np.max(np.where(match[:,keep],score[:,col[keep]],0),axis=0)
        r2.append({**retained, "level": label[keep], "score": strong})
        frames.append({"frame":meta["frame_sequence"],"lane":meta["lane_id"],"clipped_pixels": int(inside.size-inside.sum()),
                       "raw_label_projection_mismatch_pixels":replay_mismatch,"bone_rays":len(row),
                       "echo_supported_rays":int(sum(keep))})
        for level, number in LEVELS.items():
            rays = ((labels_in_image==number)&inside).any(axis=0)
            geometric = label == number
            echo = geometric & keep
            counts[level].update({"fov_intersection_frames":int(rays.any()), "geometric_frames":int(geometric.any()),
                                  "echo_frames":int(echo.any()), "level_intersecting_rays":int(rays.sum()),
                                  "behind_other_bone_rays":int(rays.sum()-geometric.sum()),
                                  "first_visible_rays":int(geometric.sum()), "echo_supported_rays":int(echo.sum())})
    raw_clouds = {"R1":stack(r1, {"level":("u1",())}.items()),"R2":stack(r2, {"level":("u1",())}.items())}
    clouds = {}
    for arm in ("R0", "R3"):
        raw_clouds[arm] = read_cloud(actor / f"{arm}_raw.npz")
    for arm, points in raw_clouds.items():
        clouds[arm] = fuse(points,config["voxel_mm"])
        if arm in ("R1","R2"):
            write_cloud(output / f"{arm}_raw", points)
            write_cloud(output / f"{arm}_fused", clouds[arm])
    refs = {}
    ref_show = []
    for level, number in LEVELS.items():
        native_faces = xyz_native[labels == number]
        voxel = np.unique(np.floor(native_faces / config["voxel_mm"]).astype(int),axis=0,return_index=True)[1]
        refs[level] = native_faces[voxel] @ prior_rotation.T + prior_translation
        ref_show.append({"xyz_mm":refs[level],"level":np.full(len(voxel),number,dtype=np.uint8)})
    write_cloud(output / "ct_reference_surface", {k:np.concatenate([p[k] for p in ref_show]) for k in ("xyz_mm","level")})
    radius = config["coverage_radius_mm"]
    measured = {}
    for arm, cloud in clouds.items():
        xyz = cloud["xyz_mm"]
        native = (xyz-prior_translation) @ prior_rotation
        d = face_distances(native, xyz_native, dims)
        if arm in ("R1","R2"):
            for number in LEVELS.values():
                take, reference = cloud["level"] == number, labels == number
                if take.any() and reference.any():
                    d[take] = face_distances(native[take], xyz_native[reference], dims[reference])
        np.save(output / f"{arm}_fused_surface_error_mm.npy", d)
        measured[arm] = {"raw_points":len(raw_clouds[arm]["xyz_mm"]), "fused_points":len(xyz),
                         "distinct_frames":len(np.unique(cloud["frame"])),
                         "error":describe(d,config["outlier_distance_mm"]),
                         "coverage_geometric":coverage(xyz,clouds["R1"]["xyz_mm"],radius),
                         "coverage_echo_supported":coverage(xyz,clouds["R2"]["xyz_mm"],radius),
                         "per_level":{level:{"full_reference":coverage(xyz,refs[level],radius),
                             "geometric":coverage(xyz,clouds["R1"]["xyz_mm"][clouds["R1"]["level"]==number],radius),
                             "echo_supported":coverage(xyz,clouds["R2"]["xyz_mm"][clouds["R2"]["level"]==number],radius)}
                              for level,number in LEVELS.items()}}
    lane_order=sorted((int(k) for k in receipt["lane_offsets_mm"]),key=lambda k:(abs(receipt["lane_offsets_mm"][str(k)]),k))
    baseline=sum(frame["lane"]==receipt["central_available_lane"] for frame in frames)
    growth=[]
    for count in sorted(set([1,3,5,len(lane_order)])):
        if count > len(lane_order):
            continue
        active=lane_order[:count]
        ids_all=[row["frame"] for row in frames if row["lane"] in active]
        selected=np.asarray(ids_all)[np.linspace(0,len(ids_all)-1,baseline,dtype=int)] if baseline and ids_all else []
        result={"lanes":active,"valid_images":len(ids_all),"matched_budget":len(selected)}
        for arm in ("R1","R2","R3"):
            points=raw_clouds[arm]
            block={}
            for scope,ids in (("all_images",ids_all),("matched_image_count",selected)):
                cloud=fuse(subset(points,np.isin(points["frame"],ids)),config["voxel_mm"])
                xyz=cloud["xyz_mm"]
                block[scope]={"occupied_voxels":len(xyz),
                              "coverage_echo_supported":coverage(xyz,clouds["R2"]["xyz_mm"],radius),
                              "coverage_geometric":coverage(xyz,clouds["R1"]["xyz_mm"],radius)}
            result[arm]=block
        growth.append(result)
    write_json(output/"metrics.json",{"patient":entry["patient"],"actor_seal_sha256":file_sha256(seal),
        "reference_asset_sha256":entry["native_label_sha256"],"native_to_base_rotation":prior_rotation.tolist(),
        "native_to_base_translation_mm":prior_translation.tolist(),"home_robot_base_mm":origin.tolist(),
        "archived_capture":read_json(capture/"summary.json"),"oracle_echo_match_max_depth_mm":config["oracle_echo_match_depth_pixels"]*.5,
        "registration_checks":{"max_sampled_lattice_error_mm":max(float(x[0]) for x in pose_checks),
                               "max_patient_transform_translation_drift_mm":max(float(x[1]) for x in pose_checks),
                               "max_label_projection_mismatch_pixels_per_frame":max((x["raw_label_projection_mismatch_pixels"] for x in frames),default=0)},
        "coverage_radius_mm":radius,"voxel_mm":config["voxel_mm"],"arms":measured,
        "observable_rays":{k:dict(v) for k,v in counts.items()},"frames":frames,"lane_growth":growth})
    print(entry["patient"],len(frames), {k:v["fused_points"] for k,v in measured.items()}, flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("campaign",type=Path)
    p.add_argument("config",type=Path)
    p.add_argument("patient")
    a=p.parse_args()
    audit=read_json(a.campaign/"prepared/boundary_audit.json")
    result=a.campaign/"clouds"/a.patient
    evaluate(a.campaign/"acquisitions"/f"{a.patient}_raster",result/"actor",result/"evaluator",audit[a.patient],read_json(a.config))


if __name__ == "__main__":
    main()
