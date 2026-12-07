"""Render blinded Other references and assemble the source-review receipt."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v82_panels import plot_patch
from .stage1_landmark_v92_data import SUBTYPES, source_paths
from .stage1_landmark_v9_data import FIT
from .stage1_multilane_clouds import read_cloud


def patches(references):
    """Deterministically select interiors by subtype and nearby excluded interfaces."""
    cases = defaultdict(list)
    by_anatomy = Counter()
    for subtype, name in SUBTYPES.items():
        supporting = [s for s, z in references.items() if np.any((z["native_subtype"] == subtype)
                                                                 & (z["other_tier"] == 2))]
        ranking = sorted(supporting, key=lambda s: (by_anatomy[s], -np.sum(references[s]["native_subtype"] == subtype)))
        for sid in ranking[:2]:
            z = references[sid]
            at = np.flatnonzero((z["native_subtype"] == subtype) & (z["other_tier"] == 2))
            strongest_owner = Counter(z["owner_level"][at]).most_common(1)[0][0]
            at = at[z["owner_level"][at] == strongest_owner]
            density = cKDTree(z["xyz_mm"][at]).query_ball_point(z["xyz_mm"][at], r=4, return_length=True)
            seed = at[np.argmax(density)]
            near = np.linalg.norm(z["xyz_mm"][at] - z["xyz_mm"][seed], axis=1)
            cases[sid].append({"id": f"{sid}-{name}-interior", "type": "qualified interior", "subtype": name,
                               "vertices": at[np.argsort(near, kind="stable")[:16]], "owner": int(strongest_owner)})
            by_anatomy[sid] += 1
    for subtype, target, interface in ((7, 6, "SAP-IAP"), (3, 4, "SP-lamina")):
        ranked = []
        for sid, z in references.items():
            at = np.flatnonzero((z["source_native"] == subtype) & z["source_boundary"] & z["source_verified"]
                                & (z["common_target"] < 0))
            target_at = np.flatnonzero((z["source_native"] == target) & z["source_verified"])
            if len(at) and len(target_at):
                distance, i = cKDTree(z["xyz_mm"][target_at]).query(z["xyz_mm"][at])
                same = z["owner_level"][at] == z["owner_level"][target_at[i]]
                if np.any(same):
                    best = np.flatnonzero(same)[np.argmin(distance[same])]
                    ranked.append((by_anatomy[sid], distance[best], sid, int(at[best]), at))
        for _, distance, sid, seed, at in sorted(ranked)[:2]:
            z = references[sid]
            at = at[z["owner_level"][at] == z["owner_level"][seed]]
            near = np.linalg.norm(z["xyz_mm"][at] - z["xyz_mm"][seed], axis=1)
            at = at[near <= 4]
            cases[sid].append({"id": f"{sid}-{interface}-interface", "type": "excluded interface",
                               "subtype": SUBTYPES[subtype], "distance_to_target_mm": float(distance),
                               "vertices": np.sort(at)[:16], "owner": int(z["owner_level"][seed])})
            by_anatomy[sid] += 1
    return dict(cases)


def render(release, out):
    import matplotlib.pyplot as plt

    manifest_path = out / "development_reference_manifest.json"
    manifest = sealed(manifest_path)
    references = {}
    for sid in FIT:
        row = manifest["sessions"][sid]
        path = Path(row["path"])
        check(path, row["sha256"])
        with np.load(path, allow_pickle=False) as file:
            references[sid] = dict(file)
    quality = out / "quality"
    quality.mkdir(parents=True, exist_ok=True)
    cases = patches(references)
    panels = {}
    for sid, selected in cases.items():
        row, ct_path, sim_path, seg_path, public, echo, _ = source_paths(release, sid)
        ct, sim, seg = map(nib.load, (ct_path, sim_path, seg_path))
        grids = (np.asarray(ct.dataobj), np.asarray(seg.dataobj, dtype=np.uint8))
        cloud = read_cloud(Path(row["actor"]) / "A_fused.npz")
        rays = read_cloud(echo / "R2_raw.npz")
        with np.load(public / "ultrasound.npz", allow_pickle=False) as file:
            imgs = file["ultrasound"]
        z = {**references[sid], "tier": references[sid]["other_tier"]}
        fig, ax = plt.subplots(len(selected), 8, figsize=(17, 2.7 * len(selected)), squeeze=False)
        fig.subplots_adjust(left=.02, right=.98, bottom=.07, top=.84 if len(selected) == 1 else .95, hspace=.48)
        evidence = {}
        for axes, p in zip(ax, selected):
            name = f"{p['id']} | {len(p['vertices'])} measured points"
            evidence[p["id"]] = {**p, **plot_patch(axes, p, ct, seg, sim, cloud, rays, imgs, z, grids, caption=name)}
        fig.suptitle(f"{sid} source-only reference audit · cyan: admitted Other · yellow: excluded interface", fontsize=10)
        png = quality / f"{sid}_other_source_review.png"
        fig.savefig(png, dpi=110)
        plt.close(fig)
        panels[sid] = {"png": str(png), "png_sha256": file_sha256(png), "patches": evidence}
    receipt(quality / "panel_manifest.json", {"source_reference_manifest_sha256": file_sha256(manifest_path),
                                            "prediction_blinded": True, "panels": panels})
    print("Blinded visual panels:", sorted(panels), flush=True)


def resolve(out, decisions):
    """Record source-only audited subset separately from automatically qualified labels."""
    folder = out / "quality"
    manifest = sealed(folder / "panel_manifest.json")
    check(out / "development_reference_manifest.json", manifest["source_reference_manifest_sha256"])
    review = read_json(decisions)
    expected = {}
    for entry in manifest["panels"].values():
        check(Path(entry["png"]), entry["png_sha256"])
        expected.update(entry["patches"])
    if set(review["observations"]) != set(expected):
        raise ValueError("Each blinded example needs a recorded review")
    interiors = {p: expected[p] for p in expected if expected[p]["type"] == "qualified interior"}
    accepted = [name for name in interiors if review["observations"][name]["outcome"] == "supports"]
    supported_subtypes = {interiors[name]["subtype"] for name in accepted}
    qualified_anatomies = {name.split("-", 1)[0] for name in accepted}
    blockers = [name for name in interiors if review["observations"][name]["outcome"] == "contradiction"]
    quality_gate = len(supported_subtypes) >= 2 and len(qualified_anatomies) >= 3 and not blockers
    receipt(folder / "other_quality.json", {
        **review, "prediction_blinded": True, "panel_manifest_sha256": file_sha256(folder / "panel_manifest.json"),
        "admission_gate_passed": quality_gate,
        "source_reference_manifest_sha256": manifest["source_reference_manifest_sha256"],
        "interior_patches_supported": len(accepted), "interior_patches_total": len(interiors),
        "supporting_subtypes": sorted(supported_subtypes), "supporting_anatomies": sorted(qualified_anatomies),
        "interior_contradictions": blockers, "reviewed_other_tier_unchanged": True,
        "automated_other_status": "source-supported provisional",
        "clinical_validation": "NOT_ESTABLISHED",
    })
    print("Other visual gate:", quality_gate, sorted(supported_subtypes), sorted(qualified_anatomies), flush=True)
    if not quality_gate:
        raise ValueError("Blinded source review does not support Other training")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--decisions", type=Path)
    args = parser.parse_args()
    if args.decisions is None:
        render(args.release, args.out)
    else:
        resolve(args.out, args.decisions)
