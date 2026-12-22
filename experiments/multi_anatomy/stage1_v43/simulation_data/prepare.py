"""Prepare fitting-only simulator labels and verify the physical observation lineage."""

import argparse
from collections import Counter
import inspect
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.multi_anatomy.stage1_v39.structure.archives import arrays, digest, sealed, verified
from experiments.multi_anatomy.stage1_v42.lineage.reconstruct import write
from workflows.multi_anatomy.stage1_landmark_v6_data import fusion_membership
from workflows.multi_anatomy.stage1_model_a_v2 import project
from workflows.multi_anatomy.stage1_model_a_v2_evaluate import Geometry
from workflows.multi_anatomy.stage1_multilane_clouds import fuse

from .bank import Bank, DATASET_SHA256, FOLD_SHA256, SCRATCH_SHA256


def derivative_lineage(bank, previous, inventory, fit):
    stages = [bank.historical / f"stage1-model-b-v{stage}-1-20261207" for stage in (10, 11)]
    earlier = sealed(stages[0] / "dependency_audit.json")
    expansion_meta = (previous.parents[3] / "cssalt-sonogym-model-a-v4" / "artifacts" /
                      "model-a-v4" / "provenance" / "anatomy_inventory.json")
    verified(expansion_meta, inventory["provenance_sha256"])
    expansion = {row["case_id"]: row for row in sealed(expansion_meta)["accepted"]}
    native_meta = {}
    for case in bank.cases:
        candidates = [path for base in stages if (path := base / "native" / case / "provenance.json").exists()]
        if candidates:
            if len(candidates) != 1:
                raise ValueError("Ambiguous derivative lineage")
            row = sealed(candidates[0])
            if row["case_id"] != case:
                raise ValueError("Source CT identifies a different scan study")
            native_meta[case] = row
    verified_counts = {}
    for field, lookup in (("ct_sha256", "raw_ct_sha256"), ("l5_fingerprint", "canonical_l5_fingerprints")):
        earlier_by_case = {case: value for value, case in earlier[lookup].items()}
        historical = {case: (native_meta[case][field] if case in native_meta else earlier_by_case[case])
                      for case in bank.cases}
        init = {expansion[case][field] for case in fit}
        if len(set(historical.values())) != 44 or len(init) != 28 or init & set(historical.values()):
            raise ValueError(f"Duplicate or overlapping simulator source {field}")
        verified_counts[field] = {"tracked_unique": len(set(historical.values())),
                                  "initialization_unique": len(init), "cross_bank_collisions": 0}
    for field in ("label_sha256", "subregion_sha256", "r2_sha256", "reference_r1_sha256",
                  "public_images_sha256", "public_poses_sha256"):
        values = {entry["source_hashes"][field] for entry in bank.cases.values()}
        if len(values) != 44:
            raise ValueError(f"Shared processed derivative {field} within the fixed cohort")
        verified_counts[field] = {"tracked_unique": len(values)}
    return verified_counts


def lineage(bank, previous, reserve_file):
    report_file = previous / "scratch_receipt.json"
    inventory_file = previous / "inventory.json"
    report = json.loads(report_file.read_text())
    verified(inventory_file, report["inventory_sha256"])
    verified(previous / "scratch.pt", SCRATCH_SHA256)
    inventory = json.loads(inventory_file.read_text())
    verified(reserve_file, inventory["reserve_manifest_sha256"])
    protected = json.loads(reserve_file.read_text())
    ids = protected["ids"] if isinstance(protected, dict) else protected
    reserved = {r if isinstance(r, str) else r["case_id"] for r in ids}
    fit = set(report["fitting"])
    eligible = set(bank.cases)
    if report["checkpoint_sha256"] != SCRATCH_SHA256 or report["fitted_ancestors"]:
        raise ValueError("Starting checkpoint differs from the ancestor-free scratch receipt")
    if fit != set(inventory["fit"]) or eligible != set(inventory["eligible"]):
        raise ValueError("Checkpoint and tracked cohort roles disagree")
    if (len(fit), len(eligible), len(reserved)) != (28, 44, 12) or fit & eligible or reserved & (fit | eligible):
        raise ValueError("Leakage in initialization or tracked anatomy roles")
    if inventory["outcome_datasets_sha256"] != DATASET_SHA256:
        raise ValueError("Tracked dataset differs from the checkpoint inventory")
    return dict(starting_checkpoint_sha256=SCRATCH_SHA256,
                starting_receipt_sha256=digest(report_file),
                starting_inventory_sha256=digest(inventory_file),
                split_sha256=FOLD_SHA256, images_and_rays_manifest_sha256=DATASET_SHA256,
                initialization_fit_count=len(fit), development_count=len(eligible), reserved_metadata_count=len(reserved),
                fitted_ancestor_count=len(report["fitted_ancestors"]),
                known_historical_fingerprint_collisions=inventory["sampled_ct_or_l5_collision_with_known_prior"],
                source_patient_alias_crosswalk_available=inventory["provider_patient_crosswalk_available"],
                source_identity_and_derivatives=derivative_lineage(bank, previous, inventory, fit))


def ray_cloud(pose, frame, row, col, score):
    """Keep acquisition identity and coordinate provenance with every return."""
    return {"xyz_mm": project(pose, row, col, frame), "frame": pose["frame"][frame].astype(np.int32),
            "lane": pose["lane"][frame].astype(np.int32), "pixel_row": row.astype(np.uint16),
            "pixel_col": col.astype(np.uint16), "score": np.asarray(score, dtype=np.float32)}


def archived_projection(bank, previous, case):
    folder = previous / "scratch" / "measured" / case
    note = json.loads((folder / "actor.json").read_text())
    if note["frame_input_sha256"] != bank.cases[case]["files"] or note["checkpoint_sha256"] != SCRATCH_SHA256:
        raise ValueError("Archived observations differ from the verified image/pose stream")
    path = folder / "observations.npz"
    verified(path, note["observations_sha256"])
    actor = arrays(path)
    _, pose = bank.public(case)
    frame = np.searchsorted(pose["frame"], actor["raw_frame"])
    np.testing.assert_array_equal(pose["frame"][frame], actor["raw_frame"])
    np.testing.assert_array_equal(pose["lane"][frame], actor["raw_lane"])
    internal = ray_cloud(pose, frame, actor["raw_pixel_row"], actor["raw_pixel_col"], actor["raw_score"])
    np.testing.assert_array_equal(internal["xyz_mm"], actor["raw_xyz_mm"])
    np.testing.assert_array_equal(fuse(internal, 1.5)["xyz_mm"], actor["xyz"])
    return dict(archive_sha256=note["observations_sha256"], rays=len(frame), fused=len(actor["xyz"]),
                forward_max_error_mm=0.0)


def assign_labels(bank, case):
    started = perf_counter()
    _, pose = bank.public(case)
    with np.load(bank.data / "supervision" / case / "rays.npz", allow_pickle=False) as source:
        target = source["target"]
    if target.shape != (len(pose["frame"]), 150):
        raise ValueError("Cortical echo labels disagree with the image frame grid")
    positive = (target >= 0) & (target < 200)
    if not (positive | (target == 200) | (target == -100)).all():
        raise ValueError("Illegal cortical echo supervision state")
    frame, col = np.where(positive)
    raw = ray_cloud(pose, frame, target[frame, col], col, np.ones(len(frame)))
    fused = fuse(raw, 1.5)
    mapping = fusion_membership(raw, fused, 1.5)
    geometry = Geometry(bank.historical, case, bank.cases[case], {**pose, "target": target})
    reference, diagnostic = geometry.native(raw, fused, {"raw_to_fused": mapping})
    part = np.full(target.shape, -1, dtype=np.int8)
    owner = np.zeros(target.shape, dtype=np.int8)
    transferred_part = reference["part"][mapping]
    part[frame, col] = np.where(np.isin(transferred_part, (0, 1, 2, 3)), transferred_part, -1)
    owner[frame, col] = np.where(np.isin(transferred_part, (0, 1, 2)), reference["owner"][mapping], 0)
    labels = dict(frame=pose["frame"], target=target, part=part, owner=owner)
    counts = dict(frames=len(target), positive=int(positive.sum()), none=int((target == 200).sum()),
                  ignore=int((target == -100).sum()), qualified_part=int((part >= 0).sum()),
                  qualified_instance=int((owner > 0).sum()), sacrum=int((part == 3).sum()),
                  fused_reference=len(fused["xyz_mm"]))
    counts.update({f"part_{part_id}": int((part == part_id).sum()) for part_id in range(4)})
    return labels, counts, diagnostic, perf_counter() - started


def prepare(bank, previous, reserve_file):
    identity = lineage(bank, previous, reserve_file)
    folder = bank.artifacts / "labels"
    folder.mkdir(parents=True, exist_ok=True)
    fit_cases = sorted(set().union(*(set(f["fit"]) for f in bank.folds.values())))
    if set(fit_cases) != set(bank.cases):
        raise ValueError("A requested label case has no fitting role")
    counts = Counter()
    projected = Counter()
    for case in fit_cases:
        output = folder / f"{case}.npz"
        receipt = folder / f"{case}.json"
        if receipt.exists():
            row = sealed(receipt)
            verified(output, row["labels_sha256"])
            if row["sources"] != bank.cases[case]["files"]:
                raise ValueError("Cached labels differ from issued observations")
        else:
            projection = archived_projection(bank, previous, case)
            labels, states, diagnostic, seconds = assign_labels(bank, case)
            temp = output.with_suffix(".tmp.npz")
            np.savez_compressed(temp, **labels)
            temp.replace(output)
            row = dict(labels_sha256=digest(output), sources=bank.cases[case]["files"], states=states,
                       native_transfer=diagnostic, projection=projection, seconds=seconds,
                       source_sha256=digest(Path(__file__)), slurm_job_id=os.environ.get("SLURM_JOB_ID"))
            write(receipt, row)
            receipt.with_suffix(".sha256").write_text(digest(receipt) + "\n")
        counts.update(row["states"])
        projected.update({key: row["projection"][key] for key in ("rays", "fused")})
        print("QUALIFIED", case, row["states"], flush=True)
    runtime_modules = {key: {"path": inspect.getfile(item), "sha256": digest(inspect.getfile(item))}
                       for key, item in (("bank", Bank), ("projection", project),
                                         ("fusion", fuse), ("semantic_transfer", Geometry))}
    totals = dict(identity=identity, labelled_cases=len(fit_cases), counts=counts,
                  archived_projection=projected, forward_max_error_mm=0.0, runtime_modules=runtime_modules,
                  label_cache="Cortical rays transferred from registered simulator references, gated by fold roles",
                  slurm_job_id=os.environ.get("SLURM_JOB_ID"))
    write(bank.artifacts / "prepare_summary.json", totals)
    print("PREPARATION COMPLETE", totals, flush=True)


def parser(description):
    p = argparse.ArgumentParser(description=description)
    for name in ("historical", "folds", "artifacts", "previous", "reserve"):
        p.add_argument("--" + name, type=Path, required=True)
    return p


def main():
    args = parser(__doc__).parse_args()
    prepare(Bank(args.historical, args.folds, args.artifacts), args.previous, args.reserve)


if __name__ == "__main__":
    main()
