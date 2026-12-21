"""Conservatively audit anatomy exposure without opening confirmation images."""

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path

CASE = re.compile(rb"(?<![A-Za-z0-9])s[0-9]{4}(?![A-Za-z0-9])")
SUFFIXES = (".py", ".json", ".yaml", ".yml", ".csv", ".tsv", ".md", ".sbatch", ".sh", ".psv", ".txt")
HISTORICAL_PATHS = ("experiments", "workflows", "config", "configs", "docs", "tests", "SETUP_STATUS.md", "README.md")
SEED = "sonogym-v39-confirmation-metadata-v1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ids(value):
    return {x.decode() for x in CASE.findall(value.encode() if isinstance(value, str) else value)}


def tracked_exposure():
    result = subprocess.run(
        ["git", "rev-list", "--objects", "--all", "--", *HISTORICAL_PATHS],
        check=True, capture_output=True, text=True,
    )
    listed = {}
    by_path = set()
    for line in result.stdout.splitlines():
        revision, _, name = line.partition(" ")
        by_path.update(ids(name))
        if name.endswith(SUFFIXES) and not name.startswith("experiments/multi_anatomy/stage1_v39/"):
            listed[revision] = name
    command = ["git", "cat-file", "--batch"]
    payload = "\n".join(listed).encode() + b"\n"
    result = subprocess.run(command, input=payload, check=True, capture_output=True)
    data = result.stdout
    offset = 0
    by_content = set()
    text_blobs = 0
    for key in listed:
        stop = data.index(b"\n", offset)
        kind = data[offset:stop].split()
        if len(kind) != 3 or kind[0].decode() != key:
            raise ValueError("Git object order changed")
        size = int(kind[2])
        start = stop + 1
        offset = start + size + 1
        if kind[1] == b"blob" and b"\x00" not in data[start:offset - 1]:
            text_blobs += 1
            by_content.update(ids(data[start:offset - 1]))
    return by_path | by_content, text_blobs


def archived_exposure(roots):
    exposed = set()
    seen_directories = 0
    skip = {".git", ".agents", ".venv", "node_modules", "us_images", "masks",
            "ultrasound_only", "dicom", "raw", "cache", "downloads", "checkout", "site-packages"}
    for root in roots:
        for top, dirs, files in os.walk(root):
            seen_directories += 1
            parents = [(d, ids(d)) for d in dirs if d not in skip]
            for _, named in parents:
                exposed.update(named)
            for f in files:
                exposed.update(ids(f))
            # Once a case name has been recorded, its per-frame payload cannot add exposures.
            dirs[:] = [d for d, named in parents if not named and not d.startswith(".")]
    return exposed, seen_directories


def audit_real(root):
    manifest = list(csv.DictReader((root / "cohort_manifest.csv").open()))
    metrics = list(csv.DictReader((root / "metrics_per_scan.csv").open()))
    labels = list(csv.DictReader((root / "annotation_inventory.csv").open()))
    scans = {r["scan_id"]: r for r in manifest}
    if not {r["scan_id"] for r in labels} <= scans.keys():
        raise ValueError("Annotated scan archive is missing its cohort row")
    return dict(
        annotation_bundles=len(labels),
        annotated_subjects=len({scans[r["scan_id"]]["subject_id"] for r in labels}),
        annotated_frames=sum(int(r["bundled_frames"]) for r in labels),
        annotated_modalities=dict(Counter(scans[r["scan_id"]]["modality"] for r in labels)),
        cohort_modalities=dict(Counter((r["partition"] + "/" + r["modality"]) for r in manifest)),
        scored_scans=dict(Counter((r["partition"] + "/" + r["modality"] + "/" + r["e1_status"]) for r in metrics)),
        tracking_status=dict(Counter(r["e2_status"] for r in metrics)),
        independent_annotated_confirmation_cohort=False,
        raw_data_read=False,
        cohort_sha256=digest(root / "cohort_manifest.csv"),
        annotation_inventory_sha256=digest(root / "annotation_inventory.csv"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "cohort", "inventory", "cavalcanti", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, action="append", required=True)
    args = parser.parse_args()
    indexed = json.loads(args.index.read_text())
    metadata = {r["image_id"]: r for r in indexed["meta"]}
    known = set(indexed["cases"]) & metadata.keys()
    tracked, blobs = tracked_exposure()
    archived, directories = archived_exposure(args.artifact_root)
    v4 = ids(args.cohort.read_bytes())
    v4_inventory = json.loads(args.inventory.read_text())
    reviewed = ids(json.dumps({k: v4_inventory[k] for k in ("screened", "accepted")}))
    exposed = tracked | archived | v4 | reviewed
    remaining = known - exposed
    adults = {case for case in remaining if metadata[case]["age"] and float(metadata[case]["age"]) >= 18}
    studies = {case for case in adults if any(s in metadata[case]["study_type"].lower()
                                             for s in ("abdomen", "polytrauma", "pelvis"))}
    reserve = sorted(studies, key=lambda case: hashlib.sha256(f"{SEED}/{case}".encode()).digest())[:12]
    args.out.mkdir(parents=True, exist_ok=True)
    shortlist = args.out / "confirmation_shortlist.json"
    shortlist.write_text(json.dumps(dict(
        seed=SEED, ids=reserve, metadata_only=True, imaging_qualified=False, patient_aliases_ruled_out=False,
        index_sha256=digest(args.index),
    ), indent=2) + "\n")
    result = dict(
        source_study_ids=len(known), git_text_blobs=blobs, artifact_directories=directories,
        git_mentioned=len(tracked & known), archived_named=len(archived & known),
        v4_cohort=len(v4 & known), v4_examined=len(reviewed & known),
        conservative_exclusion_union=len(exposed & known), remaining_study_ids=len(remaining),
        adult_relevant_study_metadata=len(studies), held_metadata_candidates=len(reserve),
        shortlist_sha256=digest(shortlist), index_sha256=digest(args.index), cohort_sha256=digest(args.cohort),
        git_refs=subprocess.check_output(["git", "for-each-ref", "--format=%(refname):%(objectname)",
                                        "refs/remotes/origin"], text=True).splitlines(),
        real=audit_real(args.cavalcanti),
    )
    (args.out / "confirmation_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "git_refs"}, indent=2))


if __name__ == "__main__":
    main()
