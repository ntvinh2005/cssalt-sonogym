"""Same SonoGym CT-plane renderer and labels with segment-locked LHS acoustics."""

from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import nibabel as nib
import numpy as np
from ruamel.yaml import YAML
from scipy.stats import qmc
import torch
import yaml

from run_stage1_confirmation import file_sha256, read_json, read_jsonl
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v150 import pose_check
from workflows.multi_anatomy.stage1_learned_labels import BASELINE
from workflows.multi_anatomy.stage1_learned_surface import normalize
from workflows.multi_anatomy.stage1_model_a_v2 import Sample
from workflows.multi_anatomy.stage1_multilane_actor import public_frames
from workflows.multi_anatomy.stage1_multilane_evaluate import SOURCE_MAP, SPACING
from campaign import SOURCE, U, V, count_labels, source_inputs, target_for
from replay import BASE, RENDERER, Replay, load_direct, stable_seed

PARAMETERS = ("TGC_beta", "TGC_edge", "sx_E", "sy_E")
LOW = (.10, .00, 1.5, 1.5)
HIGH = (.30, .15, 3.5, 3.5)
PROFILE_COUNT = 8
CONDITIONS = ("BASE", "TGC", "PSF", "ENHANCED", "LEARNED")


def source_data(root):
    return sealed(root / SOURCE / "dataset.json")


def configuration():
    original = YAML(typ="safe").load(BASE.read_text())
    assert original["image_size"] == [150, 200] and original["kernel_size"] == [11, 11]
    return original


def schedule(case, lanes, held=False):
    """Partition ordered whole lanes into four segments and draw two profiles per segment."""
    lanes = np.asarray(lanes)
    distinct = list(dict.fromkeys(lanes.tolist()))
    if len(distinct) < 4:
        raise ValueError("A replay needs four nonempty contiguous scan segments")
    lane_segments = {lane: slot for slot, chunk in enumerate(np.array_split(distinct, 4)) for lane in chunk}
    if list(map(lane_segments.get, lanes)) != sorted(map(lane_segments.get, lanes)):
        raise ValueError("Recorded raster lanes are not temporally coherent")
    tag = "held" if held else "fit"
    grid = qmc.LatinHypercube(len(PARAMETERS), seed=stable_seed("v4-physical-profile", tag, case))
    unit = grid.random(PROFILE_COUNT)
    np.testing.assert_array_equal(np.sort(np.floor(unit*PROFILE_COUNT).astype(int), axis=0).T,
                                  np.tile(np.arange(PROFILE_COUNT), (len(PARAMETERS), 1)))
    if held:
        unit = (unit > .5).astype(float)
    profiles = qmc.scale(unit, LOW, HIGH)
    assigned = np.array([(2*lane_segments[lane], 2*lane_segments[lane]+1) for lane in lanes], dtype=np.uint8)
    return profiles, assigned


def knobs(base, condition, profile):
    cfg = deepcopy(base)
    for name, value in zip(PARAMETERS, profile, strict=True):
        if condition == "ENHANCED" or condition == "TGC" and name.startswith("TGC") or condition == "PSF" and name.endswith("_E"):
            cfg["system_params"][name] = float(value)
    return cfg


class VariedReplay(Replay):
    def attach(self, sid, scan, volume, ct_path):
        super().attach(sid, scan, volume, ct_path)
        self.sid = sid
        self.field_shape = (tuple(self.T.shape), tuple(self.V.shape))
        self.field = None
        self.kernels = {}
        del self.T, self.V

    def select_field(self, variant):
        if self.field != variant:
            rng = torch.Generator(device=self.device).manual_seed(stable_seed("v4-segment-fields-v1", self.sid, variant))
            if hasattr(self, "T"):
                del self.T, self.V
            self.T, self.V = [torch.randn(shape, device=self.device, generator=rng) for shape in self.field_shape]
            self.field = variant

    def kernel(self, cfg):
        para = cfg["system_params"]
        key = (para["sx_E"], para["sy_E"])
        if key not in self.kernels:
            tensor = self.renderer.compute_PSF_kernel(*key)
            array = tensor[0, 0].cpu().numpy()
            if (array.shape != (11, 11) or not np.isfinite(array).all() or array[5, 5] != 1
                    or not np.allclose(array, array[::-1, ::-1], atol=1e-6)):
                raise ValueError(f"Invalid reflection PSF {key}")
            support = [(arr >= .5).sum().item()*.5 for arr in (array[5, :], array[:, 5])]
            self.kernels[key] = (tensor, {"l1": float(np.abs(array).sum()), "l2_squared": float((array*array).sum()),
                                          "half_peak_support_mm": support})
        return self.kernels[key]

    def render(self, inputs, cfg):
        tensor, _ = self.kernel(cfg)
        sim = self.renderer
        group = cfg["system_params"]
        sim.sx_E, sim.sy_E = group["sx_E"], group["sy_E"]
        sim.PSF_E = tensor
        return super().render(inputs, cfg)


def ct_generator(runtime):
    modules = ModuleType("spinal_surgery")
    modules.MODELS_DIR = str(runtime / "models")
    renderer = RENDERER.with_name("simulate_US_network.py")
    cfg = YAML(typ="safe").load((BASE.parent / "us_generative_cfg.yaml").read_text())
    with patch.dict(sys.modules, {"spinal_surgery": modules}):
        network = load_direct("_sonogym_v4_generator", renderer)
    generator = network.USSimulatorNetwork(cfg, "cuda")
    inputs = [runtime / "models" / Path(p).name for p in cfg["model_path"]]
    calibration = sorted((runtime / "models/training_samples").glob("*.jpeg"))
    lineage = {"published_training": "Real CT-to-ultrasound pairs from seven ex vivo spine specimens (SonoGym paper).",
               "checkpoint_hashes": {p.name: file_sha256(p) for p in inputs},
               "histogram_reference_file_count": len(calibration),
               "histogram_reference_hashes": sorted(file_sha256(p) for p in calibration),
               "source_sha256": file_sha256(renderer)}
    return generator, lineage


def learned(generator, inputs):
    # The released CT network expects width then depth, followed by an inverse transpose.
    ct = inputs[4].transpose(-1, -2)[:, None]
    result = generator.simulate_US_image(ct)[0, 0].T
    return result.detach().cpu().numpy()


class Geometry:
    def __init__(self, root, out, sid, dataset):
        self.sid = sid
        self.old = None
        if sid in dataset["cases"]:
            self.old = Sample(root / SOURCE, sid, dataset)
            public, label, ct, guidance, scan, registration, hashes = source_inputs(root, sid, dataset["cases"][sid])
            self.rotation = np.asarray(registration["native_to_base_rotation"])
            self.translation = np.asarray(registration["native_to_base_translation_mm"])
            self.old_index = {int(f): i for i, f in enumerate(self.old.rays["frame"])}
            self.provenance = {"historical_v3": True, "source": hashes}
        else:
            case = out / "cases" / sid
            capture = sealed(case / "capture.json")
            check(case / "preparation.json", capture["preparation_sha256"])
            for name, digest in capture["files"].items():
                check(case / name, digest)
            public = case / "acquisitions" / f"{sid}_raster" / "public"
            label = case / "packages" / sid / "combined_label_map.nii.gz"
            ct = label.with_name("ct.nii.gz")
            guidance = case / "prepared" / "schedule" / f"{sid}_raster" / "guidance.yaml"
            scan = yaml.safe_load(guidance.read_text())
            summary = capture["sessions"]["raster"]
            if summary["valid_raster_samples"] < 480 or summary["lanes_with_observations"] < 12:
                raise ValueError(f"{sid}: insufficient comparable raster coverage")
            self.rotation = self.translation = None
            self.provenance = {"historical_v3": False, "source": {"capture_sha256": file_sha256(case / "capture.json")}}
        assert scan["sim"]["us"] == "conv" and scan["sim"]["if_use_ct"]
        self.public, self.ct, self.scan = public, ct, scan
        volume = nib.load(label)
        np.testing.assert_allclose(volume.affine, nib.load(ct).affine, atol=1e-4, rtol=0)
        self.volume = np.asarray(volume.dataobj, dtype=np.uint8)
        self.bound = np.asarray(self.volume.shape)-1
        private = public.parent / "privileged"
        with np.load(private / "raw_labels.npz", allow_pickle=False) as data:
            self.labels = data["raw_labels"]
        self.poses = read_jsonl(private / "annotations.jsonl")
        self.frames = [(meta, image, obs) for meta, image, obs in public_frames(public) if "lane_id" in meta]
        assert len(self.frames) > 0
        bone_map = yaml.safe_load(SOURCE_MAP.read_text())
        self.bone = np.isin(np.arange(256), [int(k) for k,v in bone_map.items() if int(v) == 13])
        protocol = read_json(BASELINE)
        self.rules = read_json(Path(protocol["echo_rule_source"]))
        self.tolerance = protocol["oracle_echo_match_depth_pixels"]

    def case(self, index):
        meta, clean, observation = self.frames[index]
        fid = meta["frame_sequence"]
        pose = self.poses[fid]
        if self.rotation is None:
            self.rotation = np.asarray(observation.rotation) @ np.asarray(pose["human_to_ee_rotation_columns"]).T
            self.translation = np.asarray(observation.position_mm) - self.rotation @ (
                1000*np.asarray(pose["human_to_ee_position_m"]))
        pose_check(meta, pose, observation, self.rotation, self.translation)
        assert pose["raw_label_archive_index"] == fid and meta["frame_sha256"] == pose["frame_sha256"]
        basis = self.rotation.T @ np.asarray(observation.rotation)
        origin = (np.asarray(observation.image_origin_mm)-self.translation) @ self.rotation
        lattice = (origin+U[..., None]*basis[:, 0]+V[..., None]*basis[:, 2])/SPACING
        inside = ((lattice >= 0) & (lattice <= self.bound)).all(2)
        native_index = np.clip(lattice, 0, self.bound).astype(int)
        raw = self.labels[fid]
        agrees = self.volume[tuple(np.moveaxis(native_index, -1, 0))] == raw
        hit = self.bone[raw] & inside
        target, interface, _ = target_for(clean, hit, inside, agrees, self.rules, self.tolerance)
        if self.old is not None:
            i = self.old_index[fid]
            np.testing.assert_array_equal(target, self.old.rays["target"][i])
            np.testing.assert_array_equal(interface, self.old.rays["interface"][i])
            if index == 0:
                np.testing.assert_array_equal(normalize(clean[None]).numpy().astype(np.float16)[0], self.old.images[i])
        return (meta, clean, observation, pose, raw, hit, inside, agrees, target, interface, lattice)

    def view(self, renderer, item):
        _, _, _, pose, raw, _, _, _, _, _, lattice = item
        planes = renderer.inputs(pose, raw)
        indices = planes[-1].reshape(150, 200, 3).permute(1, 0, 2).cpu().numpy()
        distance = float(np.abs(indices-np.clip(lattice, 0, self.bound)).max()*SPACING)
        if distance > .005:
            raise ValueError(f"{self.sid}: ray projection mismatch {distance:.6f} mm")
        return planes, distance

    def label(self, image, item):
        _, _, _, _, _, hit, inside, agrees, old, interface, _ = item
        if image.shape != (200, 150) or not np.isfinite(image).all() or np.std(image) < 1e-8:
            raise ValueError(f"{self.sid}: invalid renderer image")
        target, observed, _ = target_for(image, hit, inside, agrees, self.rules, self.tolerance)
        np.testing.assert_array_equal(observed, interface)
        np.testing.assert_array_equal(target == 200, old == 200)
        return normalize(image[None]).numpy()[0].astype(np.float16), target


def sound_metrics(image, target, interface):
    im = image.astype(np.float32).reshape(200, 150)
    col = np.flatnonzero((interface >= 8) & (interface <= 185))
    r = interface[col]
    out = {
        "intensity_depth_means": im.reshape(5, 40, 150).mean((1, 2)).tolist(),
        "speckle_lag1_abs_dx": float(np.abs(np.diff(im, axis=1)).mean()),
        "positive": int(((target >= 0)&(target < 200)).sum()),
    }
    if len(col):
        profile = im[r[:, None]+np.arange(-8, 15), col[:, None]]
        peak = profile[:, 6:11].max(1)
        superficial = profile[:, :5].mean(1)
        deep = profile[:, 13:].mean(1)
        half = superficial + (peak-superficial)/2
        out.update({"bone_contrast": float(np.median(peak-superficial)),
                    "echo_thickness_above_half_mm": float(.5*np.median((profile[:, 4:13] >= half[:, None]).sum(1))),
                    "acoustic_shadow_contrast": float(np.median(superficial-deep))})
        positive = (target[col] >= 0) & (target[col] < 200)
        if positive.any():
            out["median_interface_localization_mm"] = float(.5*np.median(np.abs(target[col][positive]-r[positive])))
    return out


def pilot(root, out, runtime):
    dataset = source_data(root)
    hist = sealed(root / SOURCE / "fits/final/A2/seal.json")["split"]
    ranked = sorted(hist["fit"])
    chosen = tuple(ranked[i] for i in (1, 2, 4, 5))
    assert set(chosen) <= set(hist["fit"]) and not set(chosen) & set(hist["held"])
    base = configuration()
    renderer = VariedReplay(runtime, base, "cuda")
    generator, generator_status = None, None
    try:
        generator, generator_status = ct_generator(runtime)
    except (OSError, ImportError, RuntimeError) as exc:
        generator_status = {"error": str(exc)}
    pilot_rows = []
    max_error = 0.
    kernel_rows = []
    samples = {}
    for sid in chosen:
        geometry = Geometry(root, out, sid, dataset)
        profiles, allocation = schedule(sid, [r[0]["lane_id"] for r in geometry.frames])
        renderer.attach(sid, geometry.scan, geometry.volume, geometry.ct)
        renderer.select_field(0)
        cfgs = {kind: [knobs(base, kind, p) for p in profiles] for kind in CONDITIONS[:-1]}
        for i in range(PROFILE_COUNT):
            energies = {name: renderer.kernel(cfgs[name][i])[1] for name in cfgs}
            assert energies["BASE"] == energies["TGC"] and energies["PSF"] == energies["ENHANCED"]
            assert abs(energies["PSF"]["l2_squared"]-energies["BASE"]["l2_squared"]) > 1e-4
            kernel_rows.append({"anatomy": sid, "profile": i, "sampled": profiles[i].tolist(), "kernel": energies})
        indices = np.linspace(0, len(geometry.frames)-1, 32, dtype=int)
        for index in indices:
            item = geometry.case(index)
            planes, error = geometry.view(renderer, item)
            max_error = max(max_error, error)
            results = {}
            images = {}
            selected = int(allocation[index, index%2])
            for condition in cfgs:
                rendered = renderer.render(planes, cfgs[condition][selected])
                image, target = geometry.label(rendered, item)
                results[condition] = sound_metrics(image, target, item[9])
                images[condition] = image
            if generator is not None:
                rendered = learned(generator, planes)
                image, target = geometry.label(rendered, item)
                results["LEARNED"] = sound_metrics(image, target, item[9])
                images["LEARNED"] = image
            for condition, image in images.items():
                results[condition]["normalized_mean_abs_diff_vs_baseline"] = float(
                    np.abs(image.astype(np.float32)-images["BASE"]).mean())
            if index == indices[len(indices)//2]:
                samples[sid] = dict(images)
            pilot_rows.append({"anatomy": sid, "record_index": int(index), "profile": selected,
                               "metrics": results})
        renderer.release()
    assert len(pilot_rows) == 128
    threshold = {"max_projection_mm": .005, "minimum_positive_retention_per_anatomy": .65,
                 "minimum_mean_normalized_difference": .001, "max_median_interface_localization_mm": 1.5}
    grades = {}
    for condition in CONDITIONS[1:]:
        if condition not in pilot_rows[0]["metrics"]:
            continue
        counts = {}
        for sid in chosen:
            subset = [row["metrics"] for row in pilot_rows if row["anatomy"] == sid]
            ratio = sum(r[condition]["positive"] for r in subset) / max(1, sum(r["BASE"]["positive"] for r in subset))
            counts[sid] = ratio
        signals = [row["metrics"][condition] for row in pilot_rows]
        median = np.median([row["median_interface_localization_mm"] for row in signals if "median_interface_localization_mm" in row])
        diff = np.mean([row["normalized_mean_abs_diff_vs_baseline"] for row in signals])
        passed = bool(min(counts.values()) >= threshold["minimum_positive_retention_per_anatomy"]
                      and diff >= threshold["minimum_mean_normalized_difference"]
                      and median <= threshold["max_median_interface_localization_mm"])
        grades[condition] = {"passed": passed, "positive_retention_by_case": counts, "localization_median_mm": float(median),
                             "normalized_mean_abs_difference": float(diff)}
    directory = out / "pilot"
    directory.mkdir(exist_ok=True)
    for sid, views in samples.items():
        from PIL import Image
        raster = np.concatenate([image[0] for image in views.values()], axis=1)
        Image.fromarray(np.rint(raster.astype(np.float32)*255).astype(np.uint8)).save(directory / f"{sid}.png")
    pass_path = directory / "receipt.json"
    result = {"poses": len(pilot_rows), "fitting_anatomies": chosen, "max_lattice_error_mm": max_error,
              "parameter_order": PARAMETERS, "ranges": [LOW, HIGH], "thresholds": threshold,
              "grades": grades, "generator": generator_status, "psf": kernel_rows,
              "per_pose": pilot_rows, "figure_conditions": list(next(iter(samples.values())))}
    receipt(pass_path, result)
    print("V4 pilot", json_text(grades), flush=True)
    if not all(grades[k]["passed"] for k in ("TGC", "PSF", "ENHANCED")):
        raise ValueError("Acoustic integrity pilot did not pass")


def json_text(obj):
    import json
    return json.dumps(obj, sort_keys=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out", "runtime"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with torch.inference_mode():
        pilot(args.root, args.out, args.runtime)
