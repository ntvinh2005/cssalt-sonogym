"""Isolate tissue mapping and CT-incidence behavior without changing historical corpora."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import yaml

from contracts import legacy_tissue_lookup, tissue_lookup
from depth_candidates import write_csv, write_json
from replay import CONVERSION
from replay_v4 import Geometry, VariedReplay, configuration, sound_metrics, source_data
from workflows.multi_anatomy.stage1_landmark_v6_data import sealed


def incidence_controls(renderer):
    """Vary only phantom interface angle and override the computed cosine to test its use."""
    sim = renderer.renderer
    sim.if_large_scale_speckle = False
    r, c = np.indices((200, 150))
    labels = torch.ones((1, 200, 150), dtype=torch.uint8)*2
    field = torch.zeros_like(labels, dtype=torch.float32)
    original_cos = sim.compute_cos_map
    original_ratio = sim.E_S_ratio
    rows = []
    for degrees in (0, 15, 30, 45, 60):
        angle = np.deg2rad(degrees)
        signed_distance_mm = .5*((r-94)*np.cos(angle) - (c-74.5)*np.sin(angle))
        ramp = 80 + 120*np.clip((signed_distance_mm+.5), 0, 1)
        ct = torch.as_tensor(ramp, dtype=torch.float32)[None]
        kwargs = {"if_noise": False, "if_ct": True, "ct_img": ct}
        sim.E_S_ratio = original_ratio
        sim.compute_cos_map = original_cos
        actual = sim.simulate_US_image_given_rand_map(labels, field, field, field, **kwargs)
        for factor in (0, 1):
            sim.compute_cos_map = lambda gradient: torch.full_like(gradient[..., 0], factor)
            alternative = sim.simulate_US_image_given_rand_map(labels, field, field, field, **kwargs)
            torch.testing.assert_close(alternative, actual, atol=0, rtol=0)
        sim.E_S_ratio = 0
        background = sim.simulate_US_image_given_rand_map(labels, field, field, field, **kwargs)
        reflection = (actual-background).numpy()[0, :, 65:85]
        rows.append({"incidence_degrees": degrees,
                     "median_lateral_peak_amplitude": float(np.median(reflection.max(0))),
                     "median_axial_integral_amplitude_half_mm": float(.5*np.median(reflection.sum(0))),
                     "zero_or_unit_cosine_max_abs_effect": 0.0})
    sim.compute_cos_map = original_cos
    sim.E_S_ratio = original_ratio
    return rows


def tissue(args, v4, cases):
    config = configuration()
    runtime = args.root.parent.with_name(args.root.parent.name+"-runtime")
    renderer = VariedReplay(runtime, config, "cpu")
    dataset = source_data(args.root)
    mapping = yaml.safe_load(CONVERSION.read_text())
    legacy, fixed = legacy_tissue_lookup(mapping), tissue_lookup(mapping)
    changed = legacy != fixed
    np.testing.assert_array_equal(np.flatnonzero(changed), np.arange(1, 10))
    np.testing.assert_array_equal(renderer.lut.numpy(), legacy)
    per_case, per_pose, acoustic_pairs = [], [], Counter()
    total_volumes = np.zeros(256, dtype=np.int64)
    pixel_counts = np.zeros(256, dtype=np.int64)
    for sid in cases:
        geom = Geometry(args.root, v4, sid, dataset)
        geom_rows = np.array([meta[0]["frame_sequence"] for meta in geom.frames])
        volume_counts = np.bincount(geom.volume.reshape(-1), minlength=256)
        total_volumes += volume_counts
        renderer.attach(sid, geom.scan, geom.volume, geom.ct)
        renderer.select_field(0)
        frame_count = len(geom_rows)
        pixels_changed, rays_changed = 0, 0
        for start in range(0, frame_count, 32):
            raw = geom.labels[geom_rows[start:start+32]]
            pixel_counts += np.bincount(raw.ravel(), minlength=256)
            bad = changed[raw]
            pixels_changed += int(bad.sum())
            rays_changed += int(bad.any(axis=1).sum())
            a, b = legacy[raw[:, :-1, :]], legacy[raw[:, 1:, :]]
            c, d = fixed[raw[:, :-1, :]], fixed[raw[:, 1:, :]]
            eligible = ((a != b) | (c != d)) & ((a != c) | (b != d))
            code = (((a.astype(np.int32)*16 + b)*16 + c)*16 + d)[eligible]
            acoustic_pairs.update({int(ix): int(n) for ix, n in enumerate(np.bincount(code, minlength=65536)) if n})
        per_case.append({"anatomy": sid, "volume_voxels": int(volume_counts.sum()),
                         "volume_nonzero_voxels": int(volume_counts[1:].sum()),
                         "volume_changed_voxels": int(volume_counts[changed].sum()),
                         "frames": frame_count, "imaging_pixels": frame_count*200*150,
                         "changed_imaging_pixels": pixels_changed, "imaging_rays": frame_count*150,
                         "changed_imaging_rays": rays_changed})
        indices = np.linspace(0, frame_count-1, 12, dtype=int)
        sample = None
        for i in indices:
            item = geom.case(i)
            planes, alignment = geom.view(renderer, item)
            raw = item[4]
            corrected = torch.as_tensor(fixed[raw][None], device=renderer.device)
            assert not ((planes[0] == 13) ^ (corrected == 13)).any()
            original = renderer.render(planes, config)
            corrected = renderer.render((corrected, *planes[1:]), config)
            base_image, base_labels = geom.label(original, item)
            new_image, new_labels = geom.label(corrected, item)
            base_image, new_image = (x.astype(np.float32)[0] for x in (base_image, new_image))
            base_pos = (base_labels >= 0) & (base_labels < 200)
            new_pos = (new_labels >= 0) & (new_labels < 200)
            same = base_pos & new_pos
            base_stats = sound_metrics(base_image, base_labels, item[9])
            new_stats = sound_metrics(new_image, new_labels, item[9])
            per_pose.append({
                "anatomy": sid, "pose_index": i, "lattice_alignment_mm": alignment,
                "mean_abs_normalized_change": float(np.mean(np.abs(new_image-base_image))),
                "baseline_p95_raw": float(np.percentile(original, 95)),
                "corrected_p95_raw": float(np.percentile(corrected, 95)),
                "baseline_saturated_fraction": float((base_image >= 1).mean()),
                "corrected_saturated_fraction": float((new_image >= 1).mean()),
                "new_visible_positive": int((~base_pos & new_pos).sum()),
                "no_longer_visible_positive": int((base_pos & ~new_pos).sum()),
                "depth_changed_shared_positive": int((same & (base_labels != new_labels)).sum()),
                "shared_positive": int(same.sum()),
                "none_changed": int(((base_labels == 200) ^ (new_labels == 200)).sum()),
                "baseline_bone_contrast": base_stats.get("bone_contrast"),
                "corrected_bone_contrast": new_stats.get("bone_contrast"),
                "baseline_echo_thickness_mm": base_stats.get("echo_thickness_above_half_mm"),
                "corrected_echo_thickness_mm": new_stats.get("echo_thickness_above_half_mm"),
                "baseline_shadow_contrast": base_stats.get("acoustic_shadow_contrast"),
                "corrected_shadow_contrast": new_stats.get("acoustic_shadow_contrast"),
            })
            if i == indices[len(indices)//2]:
                sample = np.concatenate((base_image, new_image, np.abs(base_image-new_image)), axis=1)
        renderer.release()
        if sample is not None:
            Image.fromarray(np.clip(sample*255,0,255).astype(np.uint8)).save(
                args.output/f"tissue_render_baseline_corrected_difference_{sid}.png")
        print("tissue", sid, per_case[-1], flush=True)
    write_csv(args.output/"tissue_affected_by_anatomy.csv", per_case)
    write_csv(args.output/"tissue_corrected_render_pose_pairs.csv", per_pose)
    write_csv(args.output/"tissue_conversion_labels.csv", (
        {"ts_source": ix, "historical": int(legacy[ix]), "simultaneous": int(fixed[ix]),
         "volume_voxels": int(total_volumes[ix]), "sampled_raster_pixels": int(pixel_counts[ix])}
        for ix in np.flatnonzero(changed)))
    write_csv(args.output/"tissue_acoustic_transition_counts.csv", (
        {"legacy_from": code//4096, "legacy_to": code//256 % 16,
         "corrected_from": code//16 % 16, "corrected_to": code % 16, "count": count}
        for code, count in acoustic_pairs.most_common()))
    write_csv(args.output/"ct_incidence_phantom.csv", incidence_controls(renderer))


def pilot_audit(args, v4):
    r = sealed(v4/"pilot/receipt.json")
    records = []
    for condition in r["figure_conditions"]:
        values = [d["metrics"][condition] for d in r["per_pose"]]
        record = {"condition": condition, "poses": len(values)}
        for k in ("normalized_mean_abs_diff_vs_baseline", "bone_contrast",
                  "echo_thickness_above_half_mm", "acoustic_shadow_contrast", "speckle_lag1_abs_dx",
                  "median_interface_localization_mm", "positive"):
            series = [d[k] for d in values if k in d]
            record[k+"_mean"] = float(np.mean(series))
            record[k+"_median"] = float(np.median(series))
        for i in range(5):
            record[f"depth_band_{20*i}_{20*(i+1)}mm_mean"] = float(
                np.mean([d["intensity_depth_means"][i] for d in values]))
        kernels = [k["kernel"][condition] for k in r["psf"] if condition in k["kernel"]]
        if kernels:
            record["kernel_l1_low"] = min(k["l1"] for k in kernels)
            record["kernel_l1_high"] = max(k["l1"] for k in kernels)
            record["kernel_l2_squared_low"] = min(k["l2_squared"] for k in kernels)
            record["kernel_l2_squared_high"] = max(k["l2_squared"] for k in kernels)
        records.append(record)
    write_csv(args.output/"v4_pilot_appearance.csv", records)
    return r["fitting_anatomies"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "root", "v4", "prior", "external", "data"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--pilot-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    v4 = args.v4/"artifacts/model-a-v4"
    cases = pilot_audit(args, v4)
    if not args.pilot_only:
        tissue(args, v4, cases)
