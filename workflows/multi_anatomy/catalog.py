"""Audit patient exposure, screen the lumbar volumes, and lock patient-level splits."""

from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from .source import CASE, archive_image, file_hash, members, stage_case, write_json

LEVELS = ("L1", "L2", "L3", "L4", "L5", "S1")
REQUIRED = ("L3", "L4", "L5", "S1")


def level_path(level):
    return f"segmentations/vertebrae_{level}.nii.gz"


def canonical_grid(image):
    image = nib.as_closest_canonical(image)
    if (image.ndim != 3 or nib.aff2axcodes(image.affine) != ("R", "A", "S")
            or not np.isfinite(image.affine).all() or np.linalg.det(image.affine[:3, :3]) <= 0):
        raise ValueError("unresolved NIfTI orientation")
    if not np.allclose(image.affine[:3, :3], np.diag(image.header.get_zooms()[:3]), atol=.01):
        raise ValueError("oblique native CT must receive separate geometry review")
    return image


def mask_fingerprint(mask, spacing):
    indices = np.argwhere(mask)
    if not len(indices):
        return None
    lo, hi = indices.min(0), indices.max(0) + 1
    trimmed = mask[tuple(slice(a, b) for a, b in zip(lo, hi))]
    digest = sha256(np.asarray([*trimmed.shape, *np.round(spacing, 4)], dtype="<f8").tobytes())
    digest.update(np.packbits(trimmed, axis=None).tobytes())
    return digest.hexdigest()


def audit(humans, ssm, other_prior):
    ids, ct_hashes, l5_hashes, missing_fingerprints = {}, {}, {}, {}
    for asset in sorted((humans / "selected_dataset").iterdir()):
        ctfile = asset / "ct.nii.gz"
        label_file = humans / "selected_dataset_stl" / asset.name / "combined_label_map.nii.gz"
        if not ctfile.is_file() or not label_file.is_file():
            continue
        ids[asset.name] = ["historical SonoGym patient package"]
        ct_hashes[file_hash(ctfile)] = asset.name
        try:
            image = canonical_grid(nib.load(label_file))
            fp = mask_fingerprint(np.asanyarray(image.dataobj) == 27, image.header.get_zooms()[:3])
            if fp:
                l5_hashes[fp] = asset.name
        except (ValueError, OSError) as exc:
            missing_fingerprints[asset.name] = str(exc)
    for folder in (ssm / "external-ct/masks", ssm / "external-ct-expanded/masks"):
        for path in sorted(folder.glob("s*.nii.gz")):
            case = path.name.split(".")[0]
            if "historical statistical shape access" not in ids.setdefault(case, []):
                ids[case].append("historical statistical shape access")
                try:
                    image = canonical_grid(nib.load(path))
                    fp = mask_fingerprint(np.asanyarray(image.dataobj) > 0, image.header.get_zooms()[:3])
                    if fp:
                        l5_hashes[fp] = case
                except (ValueError, OSError) as exc:
                    missing_fingerprints[case] = str(exc)
    for path in sorted(other_prior):
        for case in sorted(set(re.findall(r"\bs\d{4,6}\b", path.read_text()))):
            reason = "historical experiment manifest"
            if reason not in ids.setdefault(case, []):
                ids[case].append(reason)
    return {"documented_exposed_ids": ids, "known_ct_sha256s": ct_hashes, "known_l5_fingerprints": l5_hashes,
            "historical_fingerprints_unavailable": missing_fingerprints,
            "alias_limit": "Exact CT and canonical cropped L5 fingerprint plus documented IDs. No cross-institution person key or near-duplicate linkage is available. Unresolved other aliases cannot be ruled out."}


def body_plane(hu):
    solid = ndi.binary_closing(hu > -350, iterations=2)
    components, count = ndi.label(solid)
    if not count:
        return np.zeros(hu.shape, dtype=bool)
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    main = ndi.binary_fill_holes(components == sizes.argmax())
    # Closing uses zero padding. Restore immediately adjacent thresholded voxels at the image border.
    border = np.zeros(hu.shape, dtype=bool)
    border[[0, -1], :] = True
    border[:, [0, -1]] = True
    return main | (border & (hu > -350) & ndi.binary_dilation(main, iterations=2))


def bone_stats(mask, spacing):
    p = np.argwhere(mask)
    if not len(p):
        return None
    lo, hi = p.min(0), p.max(0)
    cropped = mask[tuple(slice(a, b+1) for a, b in zip(lo, hi))]
    labels, _ = ndi.label(cropped)
    populations = np.bincount(labels[cropped])
    posterior = p[p[:, 1] <= lo[1] + (hi[1] - lo[1]) * .45]
    return {"bbox_index": [lo.tolist(), hi.tolist()], "centroid_index": p.mean(0).tolist(),
            "size_mm": ((hi-lo+1)*spacing).tolist(), "volume_ml": float(len(p)*np.prod(spacing)/1000),
            "connected_fraction": float(populations.max()/len(p)),
            "posterior_width_mm": float((np.ptp(posterior[:, 0])+1)*spacing[0]),
            "cropping_margin_mm": (np.minimum(lo, np.asarray(mask.shape)-1-hi)*spacing).tolist()}


def age_years(meta):
    text = (meta.get("age", "") or "").strip()
    return int(float(text)) if re.fullmatch(r"[0-9]{1,3}(?:\.0+)?", text) and float(text) <= 120 else None


def inspect_case(archive, source, case, entries, meta, history):
    row = {"case_id": case, "version": source["version"], "record": source["record"],
           "archive_md5": source["verified_md5"], "age_years": age_years(meta),
           "study_type": meta.get("study_type"), "reasons": [], "review_flags": [],
           "mask_names": sorted(mask_name(k) for k in entries if k.startswith("segmentations/")),
           "vertebral_levels": [l for l in LEVELS if level_path(l) in entries]}
    reasons = row["reasons"]
    if row["age_years"] is None:
        reasons.append("age_unknown")
    elif row["age_years"] < 18:
        reasons.append("pediatric")
    if case in history["documented_exposed_ids"]:
        reasons.append("documented_historical_exposure")
    if "ct.nii.gz" not in entries:
        reasons.append("missing_CT")
        return row
    path = entries["ct.nii.gz"]
    row["ct_archive_member"] = path.filename
    native, row["ct_sha256"] = archive_image(archive, path)
    row["native_affine"] = native.affine.tolist()
    row["native_shape"] = list(native.shape)
    row["native_spacing_mm"] = list(map(float, native.header.get_zooms()[:3]))
    row["native_orientation"] = list(nib.aff2axcodes(native.affine))
    if row["ct_sha256"] in history["known_ct_sha256s"]:
        reasons.append("historical_CT_checksum_match")
    ct = canonical_grid(native)
    spacing = np.asarray(ct.header.get_zooms()[:3])
    row["lumbar"] = stats = {}
    samples = {}
    for level in row["vertebral_levels"]:
        source_mask, sig = archive_image(archive, entries[level_path(level)])
        image = canonical_grid(source_mask)
        if image.shape != ct.shape or not np.allclose(image.affine, ct.affine, atol=.02, rtol=0):
            reasons.append(f"{level}_CT_mask_lattice_mismatch")
            continue
        mask = np.asanyarray(image.dataobj) > 0
        item = bone_stats(mask, spacing)
        if not item:
            continue
        item["sha256"] = sig
        stats[level] = item
        if level in ("L4", "L5"):
            samples[level] = item
        if level == "L5":
            row["l5_fingerprint"] = mask_fingerprint(mask, spacing)
            if row["l5_fingerprint"] in history["known_l5_fingerprints"]:
                reasons.append("historical_L5_fingerprint_match")
    if any(v not in stats for v in REQUIRED):
        reasons.append("incomplete_L3_to_S1_coverage")
    for level, item in samples.items():
        if min(item["cropping_margin_mm"]) < 3 or item["connected_fraction"] < .97:
            reasons.append(f"{level}_truncated_or_disconnected")
        if item["size_mm"][0] < 38 or item["size_mm"][1] < 32 or item["posterior_width_mm"] < 25:
            reasons.append(f"{level}_posterior_elements_require_review")
    if len(samples) == 2:
        lo = np.asarray(samples["L5"]["centroid_index"])
        hi = np.asarray(samples["L4"]["centroid_index"])
        if not 14 < (hi[2]-lo[2])*spacing[2] < 60:
            reasons.append("vertebral_level_order_or_spacing_unresolved")
        probes = []
        lateral_or_anterior = False
        for pos in np.linspace(lo, hi, 7):
            x, _, z = np.rint(pos).astype(int)
            hu = np.asarray(ct.dataobj[:, :, z])
            if not np.isfinite(hu).all() or np.percentile(hu, 99) <= 50:
                reasons.append("invalid_CT_intensity")
                break
            body = body_plane(hu)
            lateral_or_anterior |= body[[0, -1], :].any() or body[:, -1].any()
            for dx in (-round(12/spacing[0]), 0, round(12/spacing[0])):
                xx = x + dx
                ys = np.flatnonzero(body[xx]) if 0 <= xx < body.shape[0] else []
                if not len(ys):
                    continue
                level = "L5" if pos[2] <= (lo[2]+hi[2])/2 else "L4"
                posterior_bone = samples[level]["bbox_index"][0][1] * spacing[1]
                probes.append((ys[0]*spacing[1], posterior_bone - ys[0]*spacing[1]))
        if len(probes) != 21 or min((a for a, _ in probes), default=0) < 4:
            reasons.append("posterior_skin_missing_or_FOV_truncated")
        if probes:
            row["posterior_skin_depth_proxy_mm"] = float(np.median([b for _, b in probes]))
        if lateral_or_anterior:
            row["review_flags"].append("lateral_or_anterior_FOV_truncation_possible")
        row["posterior_samples"] = len(probes)
    else:
        reasons.append("missing_intact_L4_L5")
    row["reasons"] = sorted(set(reasons))
    return row


def mask_name(name):
    return name.split("/")[-1].removesuffix(".nii.gz")


def freeze(items, destination):
    accepted = [r for r in items if r["eligible_lumbar"]]
    order = sorted(accepted, key=lambda r: sha256(("sonogym-phase31/"+r["case_id"]).encode()).hexdigest())
    if len(order) < 3:
        raise ValueError(f"need three eligible development anatomies, have {len(order)}")
    def ids(rows):
        return [r["case_id"] for r in rows]
    size = min(12,len(order))
    holdout = min(2, (size-3)//2)
    train = order[:size-2*holdout]
    ordered = sorted(train, key=lambda r: r.get("posterior_skin_depth_proxy_mm", 0.))
    cohort = {k: ids(v) for k, v in (("development", train), ("validation", order[len(train):len(train)+holdout]), ("reserved_test", order[len(train)+holdout:size]))}
    cohort["pilot_development"] = ids([ordered[0], ordered[len(ordered)//2], ordered[-1]])
    cohort["identity_scope"] = "No detected exact or documented overlap. Cross-release/patient aliases remain incompletely resolved."
    cohort["source"] = order[0]["record"]
    cohort["cases"] = {r["case_id"]: {"ct_sha256": r["ct_sha256"], "l5_fingerprint": r["l5_fingerprint"]}
                       for r in order[:size]}
    path = destination / "split.json"
    if path.exists() and json.loads(path.read_text()) != cohort:
        raise ValueError("frozen patient split differs")
    write_json(path, cohort)
    (destination / "split.sha256").write_text(f"{file_hash(path)}  split.json\n")
    return cohort


def run(receipt_path, humans, ssm, prior, output):
    output.mkdir(parents=True, exist_ok=True)
    receipt = json.loads(receipt_path.read_text())
    path = Path(receipt["archive"])
    if path.stat().st_size != receipt["bytes"] or receipt["published_md5"] != receipt["verified_md5"]:
        raise ValueError("source receipt is inconsistent")
    history = audit(humans, ssm, prior)
    write_json(output / "historical_exposure.json", history)
    with ZipFile(path) as archive:
        cases, meta = members(archive)
        if len(cases) != receipt["case_count"]:
            raise ValueError("number of indexed subjects differs from release metadata")
        rows = []
        for case, entries in cases.items():
            try:
                row = inspect_case(archive, receipt, case, entries, meta.get(case, {}), history)
                row["integrity"] = "checked"
            except (ValueError, IndexError, OSError) as exc:
                row = {"case_id": case, "version": receipt["version"], "record": receipt["record"],
                       "archive_md5": receipt["verified_md5"], "integrity": "failed", "reasons": [str(exc)]}
            rows.append(row)
            print(case, row["reasons"], flush=True)
    ct, l5 = (Counter(r[k] for r in rows if r.get(k)) for k in ("ct_sha256", "l5_fingerprint"))
    for row in rows:
        if ct[row.get("ct_sha256")] > 1 or l5[row.get("l5_fingerprint")] > 1:
            row["reasons"].append("possible_duplicate_within_source")
        row["eligible_lumbar"] = not row["reasons"]
    write_json(output / "catalog.json", rows)
    headers = ("case_id version record archive_md5 age_years study_type ct_archive_member ct_sha256 native_shape "
               "native_spacing_mm native_orientation native_affine vertebral_levels mask_names posterior_samples "
               "posterior_skin_depth_proxy_mm integrity eligible_lumbar reasons review_flags").split()
    with (output / "catalog.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, headers, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k,v in row.items()})
    freeze(rows, output)


def stage(receipt_path, split_path, cache, cases):
    receipt = json.loads(receipt_path.read_text())
    split = json.loads(split_path.read_text())
    if file_hash(split_path) != split_path.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("patient split does not match its seal")
    with ZipFile(receipt["archive"]) as archive:
        indexed, meta = members(archive)
        for case in cases:
            expected = split["cases"][case]
            stage_case(archive, indexed[case], cache / case, expected["ct_sha256"])
            write_json(cache / case / "provenance.json", {**receipt, "case_id": case, **expected,
                        "age_years": age_years(meta.get(case, {})), "native_mask_filenames": sorted(indexed[case])})
