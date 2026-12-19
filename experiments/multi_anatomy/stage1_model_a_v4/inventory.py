"""Preselect new V4 anatomy source cases before any model or image scores exist."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from run_stage1_confirmation import file_sha256, read_json
from workflows.multi_anatomy.catalog import age_years, inspect_case
from workflows.multi_anatomy.source import members, stage_case
from workflows.multi_anatomy.stage1_landmark_v6_data import sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v101_source import screen_case
from source_archive import RemoteArchive, SIZE, URL

KEY = "stage1-v4-new-anatomy-source-v1"
HISTORICAL = "stage1-model-a-v3-20261211"
OLD_SCREEN = "stage1-model-b-v10-1-20261207"
WANTED = 44


def old_exposure(root, cases):
    audit = sealed(root / OLD_SCREEN / "dependency_audit.json")
    ids = set(cases) | set(audit["reserved_metadata_only"]) | set(audit["documented_or_configured_prior_ids"])
    small = Path(sealed(root / OLD_SCREEN / "source.json")["archive"])
    with ZipFile(small) as archive:
        old, _ = members(archive)
    ids.update(old)
    stage = root / "multi-anatomy-010738"
    for path in stage.glob("**/catalog.json"):
        ledger = read_json(path)
        if isinstance(ledger, list):
            for row in ledger:
                if row.get("ct_sha256"):
                    audit["raw_ct_sha256"][row["ct_sha256"]] = row["case_id"]
                if row.get("l5_fingerprint"):
                    audit["canonical_l5_fingerprints"][row["l5_fingerprint"]] = row["case_id"]
    return ids, {
        "known_ct_sha256s": dict(audit["raw_ct_sha256"]),
        "known_l5_fingerprints": dict(audit["canonical_l5_fingerprints"]),
        "documented_exposed_ids": ids,
    }


def ranked_candidates(meta, excluded):
    groups = {}
    for wide_scan in ("ct abdomen-pelvis", "wide"):
        for gender in ("f", "m"):
            selected = []
            for case, row in meta.items():
                if case in excluded or row.get("gender") != gender or (age_years(row) or 0) < 18:
                    continue
                scan = row.get("study_type", "")
                if not ("abdomen" in scan and "pelvis" in scan or "lumbar" in scan):
                    continue
                if (scan == "ct abdomen-pelvis") != (wide_scan == "ct abdomen-pelvis"):
                    continue
                selected.append(case)
            groups[(wide_scan, gender)] = sorted(selected, key=lambda sid: sha256((KEY+sid).encode()).hexdigest())
    return groups


def prep_fetch(archive, reader, entries):
    # Most patients are contiguous in the published ZIP. CRC verification takes place
    # when each member is read by zipfile, independently of the HTTP range.
    end = max(item.header_offset + item.compress_size + 4096 for item in entries.values())
    start = min(item.header_offset for item in entries.values())
    if end-start < 100*1024**2:
        reader.start = start
        reader.cache = reader.request(start, min(end, reader.size-1))


def run(root, out):
    provenance = out / "provenance"
    provenance.mkdir(parents=True, exist_ok=True)
    history = sealed(root / HISTORICAL / "fits/final/A2/seal.json")["split"]
    assert len(history["fit"]) == 28 and len(history["held"]) == 16
    if (out / "partitions.sha256").is_file() and (provenance / "anatomy_inventory.sha256").is_file():
        print("Existing completed inventory", file_sha256(provenance / "anatomy_inventory.json"))
        return
    excluded, known = old_exposure(root, history["fit"] + history["held"])
    source = {"version": "2.0.1", "record": "10047292", "doi": "10.5281/zenodo.10047292",
              "url": URL, "bytes": SIZE, "verified_md5": None,
              "integrity": "Official HTTPS byte ranges validated, ZIP member CRC, local file SHA-256. Whole-archive MD5 not claimed."}
    accepted, reviewed = [], []
    with RemoteArchive() as reader, ZipFile(reader) as archive:
        cases, meta = members(archive)
        assert len(cases) == len(meta) == 1228
        groups = ranked_candidates(meta, excluded)
        jobs = {key: list(value) for key,value in groups.items()}
        def inspect(key, sid):
            entries = cases[sid]
            if any(f"segmentations/vertebrae_{v}.nii.gz" not in entries for v in ("L1", "L2", "L3", "L4", "L5", "S1")):
                reviewed.append({"case_id": sid, "stratum": list(key), "reasons": ["missing_required_lumbar_members"]})
                return
            prep_fetch(archive, reader, entries)
            try:
                row = inspect_case(archive, source, sid, entries, meta[sid], known)
                result = screen_case(archive, entries, row, {"minimum_skin_depth_proxy_mm": 3.0})
            except (ValueError, IndexError, KeyError) as exc:
                reviewed.append({"case_id": sid, "stratum": list(key), "reasons": [str(exc)]})
                print("Rejected geometry", sid, str(exc), flush=True)
                return
            if result.get("normalized_ct_fingerprint") in {x["normalized_ct_fingerprint"] for x in accepted}:
                result["reasons"] = sorted(set(result["reasons"] + ["candidate_normalized_CT_duplicate"]))
            review = {"case_id": sid, "stratum": list(key), "reasons": result["reasons"],
                      "provider_split": meta[sid]["split"]}
            reviewed.append(review)
            if not result["reasons"]:
                target = out / "native" / sid
                stage_case(archive, entries, target, row["ct_sha256"])
                accepted.append({**result, **review, "files_sha256": {
                    str(f.relative_to(target)): file_sha256(f) for f in target.rglob("*.nii.gz")
                }})
                known["known_ct_sha256s"][row["ct_sha256"]] = sid
                known["known_l5_fingerprints"][row["l5_fingerprint"]] = sid
            print("Screened", sid, review["reasons"], "accepted", len(accepted), flush=True)
            receipt(provenance / "screening_live.json", {"screened": reviewed, "accepted": len(accepted)})

        for key, pool in jobs.items():
            print("Source stratum", key, "eligible metadata", len(pool), flush=True)
        while len(accepted) < WANTED:
            available = [key for key, pool in jobs.items() if pool]
            if not available:
                raise ValueError("Insufficient nonoverlapping, geometrically eligible anatomies")
            counts = Counter(tuple(row["stratum"]) for row in accepted)
            group = min(available, key=lambda key: (counts[key], key))
            inspect(group, jobs[group].pop(0))
        transfer = reader.received
    by_stratum = {key: [row["case_id"] for row in accepted if tuple(row["stratum"]) == key] for key in groups}
    held = []
    for _ in range(2):
        for key, block in by_stratum.items():
            if len(block) > 2:
                held.append(block.pop())
    held.extend(row["case_id"] for row in reversed(accepted)
                if len(held) < 8 and row["case_id"] not in held)
    training = [row["case_id"] for row in accepted if row["case_id"] not in held]
    assert len(set(training) | set(held)) == WANTED and not (set(training+held) & excluded)
    parts = {"fitting": training, "calibration": [], "held": held, "D8": history["fit"],
             "historical": history["held"], "reserved_metadata_only": [], "selection_key": KEY}
    receipt(out / "partitions.json", parts)
    digest = file_sha256(out / "partitions.json")
    for row in accepted:
        sid = row["case_id"]
        receipt(out / "native" / sid / "provenance.json", {
            **source, "case_id": sid, "ct_sha256": row["ct_sha256"], "l5_fingerprint": row["l5_fingerprint"],
            "normalized_ct_fingerprint": row["normalized_ct_fingerprint"], "files_sha256": row["files_sha256"],
            "partition_sha256": digest,
        })
    (out / "acquisition_cases.txt").write_text("\n".join(training + held) + "\n")
    receipt(provenance / "anatomy_inventory.json", {
        "source": source, "bytes_received": transfer, "excluded_ids": sorted(excluded), "screened": reviewed,
        "accepted": accepted, "partitions_sha256": digest, "confirmed_additional_training_goal": 28,
        "new_training_candidates": len(training), "sealed_independent_anatomies": len(held),
        "duplicate_policy": "Id outside full archived 102-case subset and documented exposures. Exact CT and L5 hashes compared to project history. Exact normalized CT compared among new candidates. No cross-institute patient linkage is supplied.",
    })
    print("Frozen source", len(training), len(held), transfer, Counter(tuple(row["stratum"]) for row in accepted), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_artifacts", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.source_artifacts, args.out)


if __name__ == "__main__":
    main()
