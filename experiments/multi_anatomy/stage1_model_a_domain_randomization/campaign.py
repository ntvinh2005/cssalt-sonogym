"""Freeze, render and verify the Model A domain randomization campaign."""

import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import torch
import yaml

from run_stage1_confirmation import file_sha256, read_json, read_jsonl
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v150 import chart_sources, pose_check
from workflows.multi_anatomy.stage1_learned_labels import BASELINE, IGNORE, supervision
from workflows.multi_anatomy.stage1_learned_surface import normalize
from workflows.multi_anatomy.stage1_multilane_actor import public_frames
from workflows.multi_anatomy.stage1_multilane_clouds import cortical_peaks
from workflows.multi_anatomy.stage1_multilane_evaluate import SOURCE_MAP, SPACING
from workflows.multi_anatomy.stage1_model_a_v2 import Sample
from workflows.multi_anatomy.stage1_model_a_v3 import configuration

from replay import ARMS, BASE, CONVERSION, HERE, PROBES, RENDERER, Replay, ct_asset, guidance_file, profile

SOURCE = "stage1-model-a-v3-20261211"
HISTORICAL_CHECKPOINT = "0bc0c3bd8f95e2e6ca1bec69a06e8bf690e09ca17537c5d81313fb4f6761cdee"
A2_CHECKOUT = "1ef1df2e486066d0fbf23551c363484d539d4706"
U, V = np.meshgrid((np.arange(150)-75)*.5, np.arange(200)*.5)


def source_inputs(root, sid, entry):
    public = Path(entry["public"])
    geometry, _, _, registration, hashes = chart_sources(root, sid, SimpleNamespace(public=public))
    ct = ct_asset(root, geometry, sid)
    guidance = guidance_file(public)
    native = yaml.safe_load(guidance.read_text())
    if (native["sim"]["us"], native["sim"]["if_use_ct"], native["observation"]["3D"]) != ("conv", True, False):
        raise ValueError(f"{sid}: guidance drift at {guidance}")
    if native["patient"]["id_list"] != [sid]:
        raise ValueError(f"{sid}: archived guidance anatomy mismatch")
    return public, geometry, ct, guidance, native, registration, hashes


def freeze(root, out):
    source = root / SOURCE
    dataset = sealed(source / "dataset.json")
    check(source / "fits/final/A2/checkpoint.pt", HISTORICAL_CHECKPOINT)
    historical = sealed(source / "fits/final/A2/seal.json")
    fit, held = historical["split"]["fit"], historical["split"]["held"]
    cfg = configuration()
    assert len(fit) == 28 and len(held) == 16 and set(fit).isdisjoint(held)
    assert historical["epochs"] == 18 and historical["threshold"] == .45 and historical["parameters"] == 46382
    assert cfg["seed"] == 164021 and cfg["batch_size"] == 16 and cfg["scratch_lr"] == .001
    assert [epoch for epoch in cfg["lr_decay_epochs"] if epoch < historical["epochs"]] == [12]
    cases = {}
    for sid in sorted(fit+held):
        entry = dataset["cases"][sid]
        public, geometry, ct, guidance, _, _, hashes = source_inputs(root, sid, entry)
        cases[sid] = {
            "partition": "fit" if sid in fit else "held", "frames": entry["frames"],
            "public": str(public), "geometry": str(geometry), "ct": str(ct), "guidance": str(guidance),
            "guidance_sha256": file_sha256(guidance), "ct_sha256": file_sha256(ct), **hashes,
        }
    paths = [*HERE.glob("*.py"), *HERE.glob("*.sbatch"), BASE, CONVERSION, RENDERER, SOURCE_MAP, BASELINE]
    paths += [Path(read_json(BASELINE)["echo_rule_source"]),
              Path("workflows/multi_anatomy/stage1_model_a_v3.py"),
              Path("experiments/multi_anatomy/stage1_model_a_v3/protocol.json"),
              Path("experiments/multi_anatomy/stage1_model_a_v2/protocol.json")]
    card = {
        "source_commit": A2_CHECKOUT, "historical_a2_sha256": HISTORICAL_CHECKPOINT,
        "source_dataset_sha256": file_sha256(source / "dataset.json"),
        "fit": sorted(fit), "held": sorted(held), "pilot": sorted(fit)[:4], "cases": cases,
        "fit_original_frames": sum(cases[sid]["frames"] for sid in fit),
        "held_original_frames": sum(cases[sid]["frames"] for sid in held),
        "profiles_per_fitting_pose": 2, "profiles_per_held_pose": 1, "threshold": .45,
        "hashes": {str(p.relative_to(Path.cwd()) if p.is_absolute() else p): file_sha256(p) for p in sorted(paths)},
    }
    assert card["fit_original_frames"] == 23942
    write_once(out / "frozen.json", card)
    print("Frozen", len(fit), len(held), card["pilot"], card["fit_original_frames"], card["held_original_frames"], flush=True)


def write_once(path, card):
    if path.exists():
        if sealed(path) != card:
            raise ValueError(f"Frozen receipt changed at {path}")
    else:
        receipt(path, card)


def load_freeze(root, out):
    card = sealed(out / "frozen.json")
    check(root / SOURCE / "dataset.json", card["source_dataset_sha256"])
    for path, digest in card["hashes"].items():
        check(Path(path), digest)
    return card


def target_for(image, hit, inside, agrees, rules, tolerance):
    depth, _, qualified = cortical_peaks(image, rules)
    support = hit.any(0) & (qualified & (np.abs(depth[:, None]-hit.argmax(0)) <= tolerance)).any(0)
    return supervision(image, hit, inside, agrees, support, rules, tolerance)


def count_labels(labels):
    return {
        "positive": int(((labels >= 0) & (labels < 200)).sum()),
        "none": int((labels == 200).sum()), "ignore": int((labels == IGNORE).sum()),
    }


def render_case(replay, base, root, out, sid, dataset, card, *, pilot, arm=None):
    record = dataset["cases"][sid]
    original = Sample(root / SOURCE, sid, dataset)
    rays = original.rays
    public, geometry, ct, guidance, scan, registration, _ = source_inputs(root, sid, record)
    check(guidance, card["cases"][sid]["guidance_sha256"])
    check(ct, card["cases"][sid]["ct_sha256"])
    image_geometry = nib.load(geometry)
    if not np.allclose(nib.load(ct).affine, image_geometry.affine, rtol=0, atol=1e-4):
        raise ValueError(f"{sid}: source label and CT affines disagree")
    labels_volume = np.asarray(image_geometry.dataobj, dtype=np.uint8)
    replay.attach(sid, scan, labels_volume, ct)
    private = public.parent / "privileged"
    hashes = record["source_hashes"]
    for path, name in ((private/"raw_labels.npz", "private_label_sha256"),
                       (private/"annotations.jsonl", "private_pose_sha256"),
                       (public/"ultrasound.npz", "public_images_sha256"),
                       (public/"frames.jsonl", "public_poses_sha256")):
        check(path, hashes[name])
    with np.load(private / "raw_labels.npz", allow_pickle=False) as archive:
        archived = archive["raw_labels"]
    poses = read_jsonl(private / "annotations.jsonl")
    ref_rotation = np.asarray(registration["native_to_base_rotation"])
    ref_translation = np.asarray(registration["native_to_base_translation_mm"])
    mapping = yaml.safe_load(SOURCE_MAP.read_text())
    bone = np.isin(np.arange(256), [int(k) for k, v in mapping.items() if int(v) == 13])
    protocol = read_json(BASELINE)
    rules = read_json(Path(protocol["echo_rule_source"]))
    tolerance = protocol["oracle_echo_match_depth_pixels"]
    indices = np.linspace(0, len(rays["frame"])-1, 64, dtype=int) if pilot else np.arange(len(rays["frame"]))
    selected = {int(rays["frame"][i]): (j, i) for j, i in enumerate(indices)}
    group = "pilot" if pilot else ("fit" if sid in card["fit"] else "robust")
    dest = out / "pilot" / sid if pilot else out / "data" / arm / group / sid
    if (dest / "receipt.json").exists():
        saved = sealed(dest / "receipt.json")
        for name, digest in saved["files"].items():
            check(dest / name, digest)
        return saved
    dest.mkdir(parents=True, exist_ok=True)
    variants = 2 if group == "fit" and arm != "CONTROL" else 1
    keys = list(ARMS) + list(PROBES) if pilot else [str(v) for v in range(variants)]
    cfgs = {}
    for key in keys:
        chosen = PROBES.get(key, key) if pilot else arm
        cfgs[key] = profile(base, chosen, (group, sid, key, chosen), probe=key if key in PROBES else None)
    (dest / "profiles.json").write_text(json.dumps(cfgs, indent=2, sort_keys=True) + "\n")
    images = np.lib.format.open_memmap(dest/"images.npy", mode="w+", dtype="float16",
                                        shape=(len(keys), len(indices), 1, 200, 150))
    targets = np.lib.format.open_memmap(dest/"targets.npy", mode="w+", dtype="int16",
                                         shape=(len(keys), len(indices), 150))
    deltas = {key: [0., 0., 0] for key in keys}
    reasons = {key: Counter() for key in keys}
    originals = Counter()
    lattice_error = 0.
    visited = 0
    sheet = None
    for meta, clean, observation in public_frames(public):
        fid = meta["frame_sequence"]
        if fid not in selected:
            continue
        row, idx = selected[fid]
        pose = poses[fid]
        pose_check(meta, pose, observation, ref_rotation, ref_translation)
        assert pose["raw_label_archive_index"] == fid and meta["frame_sha256"] == rays["image_sha256"][idx]
        basis = ref_rotation.T @ np.asarray(observation.rotation)
        origin = (np.asarray(observation.image_origin_mm)-ref_translation) @ ref_rotation
        lattice = (origin+U[..., None]*basis[:, 0]+V[..., None]*basis[:, 2])/SPACING
        bound = np.array(labels_volume.shape)-1
        inside = ((lattice >= 0) & (lattice <= bound)).all(2)
        native_index = np.clip(lattice, 0, bound).astype(int)
        raw = archived[fid]
        agrees = labels_volume[tuple(np.moveaxis(native_index, -1, 0))] == raw
        hit = bone[raw] & inside
        clean_target, interface, _ = target_for(clean, hit, inside, agrees, rules, tolerance)
        np.testing.assert_array_equal(clean_target, rays["target"][idx])
        np.testing.assert_array_equal(interface, rays["interface"][idx])
        if row == 0:
            np.testing.assert_array_equal(normalize(clean[None]).numpy().astype("float16")[0], original.images[idx])
        originals.update(count_labels(clean_target))
        inputs = replay.inputs(pose, raw)
        p = inputs[-1].reshape(150, 200, 3).permute(1, 0, 2).cpu().numpy()
        pose_error = float(np.abs(p-np.clip(lattice, 0, bound)).max()*SPACING)
        lattice_error = max(lattice_error, pose_error)
        if pose_error > .005:
            raise ValueError(f"{sid}/{fid}: archived and rendered lattice differ by {pose_error:.6f} mm")
        raw_reference = norm_reference = None
        for k, key in enumerate(keys):
            image = replay.render(inputs, cfgs[key])
            if image.shape != (200, 150) or not np.isfinite(image).all() or float(image.std()) <= 1e-8:
                raise ValueError(f"{sid}/{fid}/{key}: invalid ultrasound render")
            target, actual, reason = target_for(image, hit, inside, agrees, rules, tolerance)
            np.testing.assert_array_equal(actual, interface)
            if not np.array_equal(target == 200, clean_target == 200):
                raise ValueError("Stable geometric NONE mask changed")
            normalized = normalize(image[None]).numpy()[0].astype("float16")
            images[k, row] = normalized
            targets[k, row] = target
            reasons[key].update(reason)
            if pilot:
                if k == 0:
                    raw_reference, norm_reference = image, normalized
                raw_delta = float(np.abs(image-raw_reference).mean())
                norm_delta = float(np.abs(normalized.astype(np.float32)-norm_reference).mean())
                deltas[key][0] += raw_delta
                deltas[key][1] += norm_delta
                deltas[key][2] += int(norm_delta > 1e-5)
        if pilot and row == len(indices)//2:
            sheet = (clean.copy(), np.asarray(images[:len(ARMS), row, 0]).copy(), targets[:len(ARMS), row].copy())
        visited += 1
    assert visited == len(indices)
    replay.release()
    files = ["images.npy", "targets.npy", "profiles.json"]
    if pilot:
        plot(dest / "matched_pose.png", sid, *sheet)
        files.append("matched_pose.png")
    images.flush()
    targets.flush()
    counts = {key: count_labels(targets[k]) for k, key in enumerate(keys)}
    if not all(item["positive"] and item["ignore"] for item in counts.values()):
        raise ValueError(f"{sid}: lost supervision classes in {counts}")
    if not pilot and variants == 2 and np.array_equal(images[0], images[1]):
        raise ValueError(f"{sid}: two generated variants are identical")
    result = {
        "anatomy": sid, "group": group, "frames": visited, "unique_variants": len(keys),
        "generated_images": visited*len(keys), "profile_order": keys, "new_counts": counts,
        "original_counts": originals, "label_reasons": reasons, "pilot_deltas": deltas if pilot else {},
        "max_lattice_error_mm": lattice_error, "frames_checked_against_archive": visited,
        "files": {name: file_sha256(dest/name) for name in files},
        "bytes": sum((dest/name).stat().st_size for name in files),
    }
    receipt(dest / "receipt.json", result)
    print(sid, group, arm, visited, lattice_error, counts, flush=True)
    return result


def plot(path, sid, clean, images, labels):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 6, figsize=(12, 3.4), sharex=True, sharey=True)
    for i, (name, image, ax) in enumerate(zip(("Original", *ARMS),
                                               [normalize(clean[None])[0, 0], *images], axes, strict=True)):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        if i:
            col = np.flatnonzero((labels[i-1] >= 0) & (labels[i-1] < 200))
            ax.scatter(col, labels[i-1, col], s=1, color="cyan")
        ax.set_title(name)
    fig.suptitle(f"{sid} · identical recorded pose · regenerated positive echoes in cyan")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def render(root, out, runtime, mode, arm):
    card = load_freeze(root, out)
    dataset = sealed(root / SOURCE / "dataset.json")
    from ruamel.yaml import YAML

    base = YAML(typ="safe").load(BASE.read_text())
    assert base["image_size"] == [150, 200] and base["resolution"] == .0005 and base["large_scale_speckle"]
    replay = Replay(runtime, base, "cuda")
    if mode == "pilot":
        cases = [render_case(replay, base, root, out, sid, dataset, card, pilot=True) for sid in card["pilot"]]
        checks = {key: np.sum([row["pilot_deltas"][key] for row in cases], axis=0).tolist()
                  for key in [*ARMS[1:], *PROBES]}
        if any(raw <= 1e-5 or norm <= 1e-4 or frames < 16 for raw, norm, frames in checks.values()):
            raise ValueError(f"Acoustic intervention did not survive normalization: {checks}")
        count = sum(row["frames"] for row in cases)
        assert count == 256
        receipt(out / "pilot_pass.json", {
            "poses": count, "anatomies": card["pilot"], "each_intervention": checks,
            "cases": cases, "frozen_sha256": file_sha256(out / "frozen.json"),
            "job": __import__("os").environ.get("SLURM_JOB_ID"),
        })
        return
    pilot = sealed(out / "pilot_pass.json")
    check(out / "frozen.json", pilot["frozen_sha256"])
    partition = card["fit"] if mode == "generate" else card["held"]
    cases = [render_case(replay, base, root, out, sid, dataset, card, pilot=False, arm=arm) for sid in partition]
    frames = sum(row["frames"] for row in cases)
    assert frames == card["fit_original_frames" if mode == "generate" else "held_original_frames"]
    receipt(out / "data" / arm / f"{mode}_pass.json", {
        "arm": arm, "cases": cases, "frames": frames,
        "generated_images": sum(row["generated_images"] for row in cases),
        "bytes": sum(row["bytes"] for row in cases),
        "pilot_sha256": file_sha256(out / "pilot_pass.json"),
        "frozen_sha256": file_sha256(out / "frozen.json"),
        "job": __import__("os").environ.get("SLURM_JOB_ID"),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("mode", choices=["freeze", "pilot", "generate", "robust"])
    parser.add_argument("arm", nargs="?", choices=ARMS)
    args = parser.parse_args()
    if args.mode == "freeze":
        freeze(args.root, args.out)
    else:
        if args.mode in ("generate", "robust") and not args.arm:
            parser.error("arm is required for dataset generation")
        with torch.inference_mode():
            render(args.root, args.out, args.runtime, args.mode, args.arm)


if __name__ == "__main__":
    main()
