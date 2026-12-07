"""Screen new V2.0.1 source subjects and seal anatomy-level roles."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from run_stage1_confirmation import file_sha256, read_json, write_json, write_seal
from .catalog import canonical_grid
from .source import archive_image, members, stage_case, verify_archive
from .stage1_landmark_v6_data import sealed

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v10_1/protocol.json")
PHASE31 = Path("experiments/multi_anatomy/phase31_v201_split.json")
EXTERNAL = Path("experiments/unity_two_stage_transfer/mbb_final_registration_v1.json")
MODEL_A = Path("experiments/multi_anatomy/stage1_3d_landmarks/model_a_dependencies.json")
LEVELS = ("L1", "L2", "L3", "L4", "L5", "S1")
SACRUM = "segmentations/sacrum.nii.gz"


def receipt(path, value):
    write_json(path, value)
    write_seal(path)


def historical_index(prior, cfg, artifacts):
    base = read_json(prior/"historical_exposure.json")
    old = read_json(PHASE31)
    reserved = sorted(set(old["reserved_test"] + read_json(EXTERNAL)["external_reserve_candidates"]))
    exposed = set(base["documented_exposed_ids"]) | set(old["development"] + old["validation"])
    exposed.update(cfg["historical_fitting"] + cfg["historical_evaluation"])
    configured = set()
    for directory in ("multi_anatomy", "unity_two_stage_transfer"):
        for file in Path("experiments", directory).rglob("*.json"):
            if "stage1_model_b_v10_1" in file.parts:
                continue
            configured.update(re.findall(r"\bs\d{4,6}\b", file.read_text()))
    exposed.update(configured)
    runtime_lineage = {}
    for version in ("v5-1", "v8-2", "v9", "v9-1", "v9-2", "v9-3", "v10"):
        date = "20261204" if version == "v5-1" else ("20261207" if version == "v10" else "20261206")
        root = artifacts/f"stage1-model-b-{version}-{date}"
        choices = [root/"run/selection.json", root/"run/freeze.json", root/"release/dataset.json"]
        runtime_lineage[version] = {str(path): file_sha256(path) for path in choices if path.is_file() and sealed(path)}
    native = read_json(prior/"catalog.json")
    rows = {row["case_id"]: row for row in native}
    same_ct, same_l5 = (dict(base[key]) for key in ("known_ct_sha256s", "known_l5_fingerprints"))
    for case in exposed | set(reserved):
        row = rows.get(case, {})
        for value, table in ((row.get("ct_sha256"), same_ct), (row.get("l5_fingerprint"), same_l5)):
            if value:
                table[value] = case
    return rows, {
        "reserved_metadata_only": reserved, "documented_or_configured_prior_ids": sorted(exposed - set(reserved)),
        "raw_ct_sha256": same_ct, "canonical_l5_fingerprints": same_l5,
        "upstream_manifest_sha256": runtime_lineage,
        "model_a_dependency_sha256": file_sha256(MODEL_A),
        "historical_screen_sha256": file_sha256(prior/"catalog.json"),
        "limitations": "Documented or configured project IDs and exact hashes exclude known overlap. VerSe linkage and cross-dataset patient aliases are unavailable.",
    }


def ct_fingerprint(image, l5_centroid):
    """Hash normalized HU samples on a fixed L5-centered grid in measured millimetres."""
    spacing = np.asarray(image.header.get_zooms()[:3])
    axes = [np.arange(a, b, 4.) for a, b in ((-60., 64.), (-70., 44.), (-30., 104.))]
    grid = np.asarray(np.meshgrid(*axes, indexing="ij")).reshape(3, -1).T
    indexed = np.rint(np.asarray(l5_centroid) + grid / spacing).astype(int)
    present = np.all((indexed >= 0) & (indexed < image.shape), axis=1)
    sample = np.full(len(indexed), -32768, dtype="<i2")
    pts = indexed[present]
    values = np.asarray(image.dataobj)[tuple(pts.T)]
    if not np.isfinite(values).all():
        raise ValueError("nonfinite normalized CT samples")
    sample[present] = np.rint(values).clip(-32767, 32767).astype("<i2")
    return sha256(sample.tobytes()).hexdigest()


def screen_case(archive, items, prior_row, cfg):
    # The archived catalog already checked native lumbar masks and the posterior skin.
    result = {key: prior_row.get(key) for key in ("case_id", "native_shape", "native_spacing_mm",
              "native_orientation", "ct_sha256", "l5_fingerprint", "posterior_skin_depth_proxy_mm", "study_type")}
    reasons = list(prior_row.get("reasons", []))
    stats = prior_row.get("lumbar", {})
    if any(level not in stats for level in LEVELS):
        reasons.append("incomplete_L1_through_S1")
    else:
        centers = [stats[level]["centroid_index"][2] for level in reversed(LEVELS)]
        if any(b <= a for a, b in zip(centers, centers[1:])):
            reasons.append("lumbar_order_conflict")
        if any(min(stats[level]["cropping_margin_mm"]) < 3 for level in LEVELS[:-1]):
            reasons.append("lumbar_boundary_truncation")
    depth = result["posterior_skin_depth_proxy_mm"]
    if depth is None or depth <= cfg["minimum_skin_depth_proxy_mm"]:
        reasons.append("missing_or_nonpositive_posterior_skin_depth")
    if SACRUM not in items:
        reasons.append("missing_sacrum_file")
    if not reasons:
        original, digest = archive_image(archive, items["ct.nii.gz"])
        if digest != prior_row["ct_sha256"]:
            raise ValueError("Historical catalog CT hash differs from verified archive")
        image = canonical_grid(original)
        sacrum, sig = archive_image(archive, items[SACRUM])
        sacrum = canonical_grid(sacrum)
        if image.shape != sacrum.shape or not np.allclose(sacrum.affine, image.affine, atol=.02, rtol=0):
            reasons.append("sacrum_CT_lattice_mismatch")
        else:
            count = int(np.count_nonzero(sacrum.dataobj))
            result["sacrum_sha256"] = sig
            result["native_sacrum_voxels"] = count
            if not count:
                reasons.append("empty_sacrum")
        result["normalized_ct_fingerprint"] = ct_fingerprint(image, stats["L5"]["centroid_index"])
        result["l4_l5_spacing_mm"] = float((centers[2]-centers[1])*image.header.get_zooms()[2])
        result["native_lumbar_volume_ml"] = sum(stats[level]["volume_ml"] for level in LEVELS[:-1])
        result["lumbar_level_mask_hashes"] = {level: stats[level]["sha256"] for level in LEVELS}
    result["reasons"] = sorted(set(reasons))
    return result


def partition(available, cfg):
    order = sorted(available, key=lambda row: (row["posterior_skin_depth_proxy_mm"], row["case_id"]))
    blocks = np.array_split(np.arange(len(order)), 4)
    totals = ("fitting", "calibration", "held")
    assigned = {key: [] for key in totals}
    remaining = {key: [] for key in totals}
    counts = {key: cfg[f"new_{key}"] // 4 for key in totals}
    for quartile, positions in enumerate(blocks):
        ids = [order[i]["case_id"] for i in positions]
        ranked = sorted(ids, key=lambda case: sha256((cfg["sampling_key"] + case).encode()).hexdigest())
        # Calibration and held roles retain priority under a shortage.
        counter = 0
        for role in ("calibration", "held", "fitting"):
            n = counts[role]
            assigned[role].extend(ranked[counter:counter+n])
            counter += n
        for j, case in enumerate(ranked[counter:]):
            remaining[totals[(j + quartile) % len(totals)]].append(case)
    fit = assigned["fitting"]
    old = cfg["historical_fitting"]
    # Interleave quartiles so D12 spans the same depth bands as D16.
    fit = fit[::2] + fit[1::2] if len(fit) == 8 else fit
    return {**assigned, "fitting": fit, "D8": old, "D12": old+fit[:4], "D16": old+fit,
            "historical": cfg["historical_evaluation"], "replacement_candidates": remaining}


def run(archive_path, official, prior, artifacts, output):
    started = perf_counter()
    cfg = read_json(PROTOCOL)
    output.mkdir(parents=True, exist_ok=True)
    rows, history = historical_index(prior, cfg, artifacts)
    source = verify_archive(archive_path, official, str(cfg["source"]["cache_record"]), output/"source.json")
    source.update(full_release=cfg["source"], downloaded_bytes_this_run=0, archive_reused=True)
    receipt(output/"source.json", source)
    receipt(output/"dependency_audit.json", history)
    inspected = []
    protected = set(history["reserved_metadata_only"])
    excluded = set(history["documented_or_configured_prior_ids"])
    known_normalized = {}
    with ZipFile(archive_path) as archive:
        cases, _ = members(archive)
        if len(cases) != source["case_count"] or set(cases) != set(rows):
            raise ValueError("The archived source screen and verified archive have different IDs")
        for case in sorted(set(cfg["historical_fitting"] + cfg["historical_evaluation"]) & cases.keys() - protected):
            prior_row = rows[case]
            if "L5" in prior_row.get("lumbar", {}) and "ct.nii.gz" in cases[case]:
                image, _ = archive_image(archive, cases[case]["ct.nii.gz"])
                known_normalized[ct_fingerprint(canonical_grid(image), prior_row["lumbar"]["L5"]["centroid_index"])] = case
        for case, entries in cases.items():
            if case in protected or case in excluded:
                reason = "reserved_id" if case in protected else "documented_or_configured_prior_id"
                inspected.append({"case_id": case, "reasons": [reason], "content_screened": False})
                continue
            try:
                row = screen_case(archive, entries, rows[case], cfg)
            except (OSError, ValueError, KeyError, IndexError) as error:
                row = {"case_id": case, "reasons": [str(error)]}
            row["content_screened"] = True
            for field, known in (("ct_sha256", history["raw_ct_sha256"]),
                                 ("l5_fingerprint", history["canonical_l5_fingerprints"]),
                                 ("normalized_ct_fingerprint", known_normalized)):
                if row.get(field) in known:
                    row["reasons"].append(f"matches_prior_{field}")
            inspected.append(row)
            print("screen", case, row["reasons"], flush=True)
        for field in ("ct_sha256", "l5_fingerprint", "normalized_ct_fingerprint"):
            repeated = Counter(row[field] for row in inspected if row.get(field))
            for row in inspected:
                if repeated.get(row.get(field), 0) > 1:
                    row["reasons"].append(f"repeated_{field}_within_new_candidates")
        eligible = [row for row in inspected if not row["reasons"]]
        split = partition(eligible, cfg)
        selected = set(split["fitting"] + split["calibration"] + split["held"])
        if selected & (protected | excluded) or len(selected) != sum(len(split[k]) for k in ("fitting", "calibration", "held")):
            raise ValueError("Unsafe cohort intersection")
        target = output/"partitions.json"
        split.update(reserved_metadata_only=sorted(protected), protocol_sha256=file_sha256(PROTOCOL),
                     source_sha256=file_sha256(output/"source.json"), normalized_prior_count=len(known_normalized))
        if target.exists() and sealed(target) != split:
            raise ValueError("Existing partition is sealed with another assignment")
        receipt(target, split)
        by_case = {row["case_id"]: row for row in inspected}
        for role in ("fitting", "calibration", "held"):
            for case in split[role]:
                by_case[case]["assigned_role"] = role
        for case in split["fitting"] + split["calibration"] + split["held"]:
            row = by_case[case]
            dst = output/"native"/case
            stage_case(archive, cases[case], dst, row["ct_sha256"])
            hashes = {f.relative_to(dst).as_posix(): file_sha256(f)
                      for f in sorted(dst.rglob("*.nii.gz"))}
            receipt(dst/"provenance.json", {**source, "case_id": case, "ct_sha256": row["ct_sha256"],
                    "l5_fingerprint": row["l5_fingerprint"], "files_sha256": hashes,
                    "partition_sha256": file_sha256(target)})
            print("staged", case, flush=True)
    receipt(output/"screening.json", {"cases": inspected, "indexed": len(cases), "eligible": len(eligible),
            "selected": len(selected), "provenance_sha256": file_sha256(output/"source.json"),
            "runtime_seconds": perf_counter()-started})
    (output/"pilot_cases.txt").write_text("".join(case + "\n" for case in split["fitting"][:2]))
    (output/"production_cases.txt").write_text("".join(
        case + "\n" for case in split["fitting"][2:] + split["calibration"] + split["held"]))
    print("eligible", len(eligible), "partition", split, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("archive", "official", "prior", "artifacts", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.archive, args.official, args.prior, args.artifacts, args.output)
