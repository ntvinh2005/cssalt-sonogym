"""Build same-stream native temporal support for verified annotated center images."""
import argparse
from collections import Counter
from io import BytesIO
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from real import evaluation_module

OFFSETS = tuple(range(-4, 0)) + tuple(range(1, 5))


def chain_ok(center, off, keys, timestamps=None):
    begin, end = sorted((center, center + off))
    if not all(i in keys for i in range(begin, end + 1)):
        return False
    if timestamps is not None:
        secs, max_gap = timestamps
        steps = np.diff(secs[begin:end+1])
        return len(steps) == end-begin and (steps > 0).all() and (steps <= max_gap).all()
    return True


def frame(image_archive, path, raster, evaluator):
    with Image.open(BytesIO(image_archive.read(path))) as image:
        array = np.asarray(image.convert("L"))
    return evaluator.Batch([raster.image(array)]).images[0, 0]


def archive_candidate(root, name):
    paths = [root/name, root/"raw"/name]
    return next((p for p in paths if p.is_file()), None)


def verified_pose(tracker, row, raster, arch, meta):
    try:
        poses, dt, stamps, name = tracker.read_poses(arch, row["modality"])
        members, transforms, _, summary = tracker.geometry(row["scan"], raster, poses, dt, stamps, name, arch)
    except (KeyError, ValueError, IndexError):
        return None, None, "pose_unavailable"
    if summary["status"] != "validated" or [x[0] for x in members] != sorted(meta):
        return None, None, summary["status"]
    return transforms, (dt, 3*float(np.median(np.diff(dt)))), "validated_pose_time"


def run(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    _, evaluator, tracker, _ = evaluation_module(
        args.v4/"experiments/multi_anatomy/stage1_model_a_v4/vendor/cavalcanti_v3.py", args.external)
    evaluator.DATA = tracker.DATA = args.data
    archive_roster = evaluator.manifest()
    original = json.loads((args.cache/"manifest.json").read_text())
    cases = []
    for row in original["scans"]:
        sid = row["scan"]
        record = archive_roster[sid]
        item = output/sid
        item.mkdir(exist_ok=True)
        with np.load(args.cache/sid/"reference.npz") as data:
            center_ids = data["frames"]
        counts = Counter()
        counts["annotated_frames"] = len(center_ids)
        valid = np.zeros((len(center_ids), len(OFFSETS)), dtype=np.bool_)
        poses = np.zeros((len(center_ids), len(OFFSETS), 6), dtype=np.float32)
        motion_ok = np.zeros_like(valid)
        qualified_path = archive_candidate(args.data,f"{sid}.raw.zip")
        status = "missing_raw"
        digest = None
        if qualified_path is not None:
            evaluator.verify(qualified_path, record["raw_md5"])
            digest = record["raw_md5"]
            raster = evaluator.Raster(row["modality"])
            cached = np.load(args.cache/sid/"images.npy", mmap_mode="r")
            count = len(cached)
            context = np.lib.format.open_memmap(item/"frames.npy", mode="w+", dtype=np.float16,
                                                shape=(count,len(OFFSETS),200,150))
            with ZipFile(qualified_path) as native:
                tuples = [(int(Path(name).stem),name) for name in native.namelist()
                          if name.lower().endswith(".png") and Path(name).stem.isdigit()]
                members = dict(tuples)
                if len(members) != len(tuples):
                    raise ValueError("Duplicate native raw frame IDs")
                transform, times, status = verified_pose(tracker, row, raster, native, members)
                decode = {}
                def get(i):
                    if i not in decode:
                        decode[i] = frame(native, members[i], raster, evaluator)
                    return decode[i]
                for j, c0 in enumerate(center_ids):
                    c = int(c0)
                    if c not in members:
                        counts["native_center_missing"] += 1
                        continue
                    if not np.array_equal(get(c), cached[j]):
                        counts["center_normalized_mismatch"] += 1
                        continue
                    counts["normalized_center_exact"] += 1
                    for k, off in enumerate(OFFSETS):
                        if not chain_ok(c, off, members, times):
                            continue
                        n = c+off
                        context[j,k] = get(n)
                        valid[j,k] = True
                        if transform is not None:
                            base = transform[c, :3, :3].T
                            poses[j,k,:3] = base @ (transform[n,:3,3] - transform[c,:3,3])
                            poses[j,k,3:] = Rotation.from_matrix(base @ transform[n,:3,:3]).as_rotvec()
                            motion_ok[j,k] = True
                context.flush()
                del context
        for width in (3,5,9):
            use = np.array([abs(v)<=width//2 for v in OFFSETS])
            counts[f"complete_{width}"] = int(valid[:,use].all(axis=1).sum())
            counts[f"at_least_one_{width}"] = int(valid[:,use].any(axis=1).sum())
        counts["poses_eligible_any"] = int(motion_ok.any(axis=1).sum())
        np.savez(item/"contract.npz", frame=center_ids, valid=valid, pose=poses, motion_ok=motion_ok)
        cases.append(dict(scan=sid, modality=row["modality"], protocol=row["protocol"], status=status,
                          raw_md5=digest, counts=dict(counts)))
        print("context",len(cases),status,dict(counts),flush=True)
    manifest = dict(offsets=OFFSETS, scans=cases,
                    adaptation_manifest_sha256=sha256((args.cache/"manifest.json").read_bytes()).hexdigest(),
                    policy="Same native archive and integer frame ID chain; exact normalized center identity. Guard pose time gaps when qualified.")
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("v4","external","data","cache","output"):
        p.add_argument("--"+name, required=True, type=Path)
    run(p.parse_args())
