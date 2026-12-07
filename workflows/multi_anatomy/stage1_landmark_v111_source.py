"""Seal fresh confirmation assignments from the verified V10.1 source screen."""

from argparse import ArgumentParser
from hashlib import md5, sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .source import members, stage_case
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v101_reference import current_policy

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v11_1/protocol.json")
MODEL_A = Path("experiments/multi_anatomy/stage1_3d_landmarks/model_a_dependencies.json")
FINGERPRINTS = ("ct_sha256", "l5_fingerprint", "normalized_ct_fingerprint")


def choose(screen, prior, excluded, cfg):
    eligible = sorted((row for row in screen["cases"] if not row["reasons"]),
                      key=lambda row: (row["posterior_skin_depth_proxy_mm"], row["case_id"]))
    previous = set(prior["fitting"] + prior["calibration"] + prior["held"])
    available = set(sum(prior["replacement_candidates"].values(), []))
    if available & excluded or available != {row["case_id"] for row in eligible} - previous:
        raise ValueError("The unused source pool differs from the original audited partition")
    for key in FINGERPRINTS:
        observed = [row[key] for row in eligible]
        if any(not x for x in observed) or len(observed) != len(set(observed)):
            raise ValueError(f"Eligible source candidates repeat or lack {key}")
    blocks = []
    for group in np.array_split(np.arange(len(eligible)), 4):
        rows = [eligible[i] for i in group]
        ranked = sorted((r["case_id"] for r in rows if r["case_id"] in available),
                        key=lambda sid: sha256((cfg["sampling_key"] + sid).encode()).hexdigest())
        n = cfg["fresh_per_source_stratum"]
        if len(ranked) < n:
            raise ValueError("Insufficient unused anatomies in an original source stratum")
        blocks.append({"initial": ranked[:n], "replacements": ranked[n:],
                       "source_depth_range_mm": [rows[0]["posterior_skin_depth_proxy_mm"],
                                                 rows[-1]["posterior_skin_depth_proxy_mm"]]})
    initial = [sid for block in blocks for sid in block["initial"]]
    if len(initial) != cfg["fresh_count"]:
        raise ValueError("Incorrect fresh cohort size")
    return initial, blocks


def stage(previous, output, cases=None):
    cfg = read_json(PROTOCOL)
    prior = sealed(previous / "partitions.json")
    screen = sealed(previous / "screening.json")
    audit = sealed(previous / "dependency_audit.json")
    source = sealed(previous / "source.json")
    check(previous / "source.json", screen["provenance_sha256"])
    check(previous / "source.json", prior["source_sha256"])
    check(MODEL_A, audit["model_a_dependency_sha256"])
    protected = set(prior["reserved_metadata_only"])
    if protected != set(audit["reserved_metadata_only"]):
        raise ValueError("Reserved anatomy records disagree")
    original_policy = sealed(previous / "privileged/reference_policy.json")
    check(previous / "partitions.json", original_policy["partitions_sha256"])
    if original_policy["policy"] != current_policy():
        raise ValueError("The reference code differs from the qualified V10.1 procedure")
    previous_cases = prior["D16"] + prior["calibration"] + prior["held"] + prior["historical"]
    excluded = protected | set(previous_cases) | set(audit["documented_or_configured_prior_ids"])
    initial, blocks = choose(screen, prior, excluded, cfg)
    reserves = [sid for b in blocks for sid in b["replacements"]]
    requested = initial if cases is None else cases
    if not requested or len(set(requested)) != len(requested) or not set(requested) <= set(initial + reserves):
        raise ValueError("Requested source anatomy is outside the frozen confirmation and replacement pool")
    rows = {r["case_id"]: r for r in screen["cases"]}
    for key, table in (("ct_sha256", "raw_ct_sha256"), ("l5_fingerprint", "canonical_l5_fingerprints")):
        if any(rows[sid][key] in audit[table] for sid in initial + reserves):
            raise ValueError("A fresh source fingerprint matches documented prior anatomy")
    parents = ("partitions.json", "screening.json", "source.json", "dependency_audit.json",
               "privileged/reference_policy.json", "release/actor_manifest.json")
    plan = {"initial": initial, "strata": blocks, "algorithm": "V10.1 source strata with fixed SHA-256 rank",
            "usable_pool": len(initial + reserves), "historical_comparison": prior["held"],
            "calibration": prior["calibration"], "training": prior["D16"],
            "reserved_ids_metadata_only": sorted(protected), "audited_rows": {s: rows[s] for s in initial + reserves},
            "provenance": {f: file_sha256(previous / f) for f in parents}, "source": source,
            "protocol_sha256": file_sha256(PROTOCOL), "limitations": audit["limitations"]}
    output.mkdir(parents=True, exist_ok=True)
    decision = output / "confirmation_plan.json"
    def lock(path, payload):
        if path.is_file():
            if sealed(path) != payload:
                raise ValueError(f"The frozen source receipt differs from the requested release: {path}")
        else:
            receipt(path, payload)

    lock(decision, plan)
    parts = output / "partitions.json"
    lock(parts, {"fitting": [], "calibration": [], "held": initial + reserves,
                    "D8": prior["D8"], "historical": sorted(set(previous_cases) - set(prior["D8"])),
                    "reserved_metadata_only": sorted(protected), "plan_sha256": file_sha256(decision)})
    reference_policy = output / "privileged/reference_policy.json"
    reference_policy.parent.mkdir(exist_ok=True)
    lock(reference_policy, {**original_policy, "partitions_sha256": file_sha256(parts),
                               "inherited_sha256": file_sha256(previous / "privileged/reference_policy.json")})
    archive_path = Path(source["archive"])
    h = md5(usedforsecurity=False)
    with archive_path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    if h.hexdigest() != source["verified_md5"] or archive_path.stat().st_size != source["bytes"]:
        raise ValueError("The cached TotalSegmentator archive changed")
    with ZipFile(archive_path) as archive:
        files, _ = members(archive)
        for sid in requested:
            row = rows[sid]
            dst = output / "native" / sid
            provenance = dst / "provenance.json"
            stage_case(archive, files[sid], dst, row["ct_sha256"])
            hashes = {f.relative_to(dst).as_posix(): file_sha256(f) for f in sorted(dst.rglob("*.nii.gz"))}
            receipt(provenance, {**source, "case_id": sid, "ct_sha256": row["ct_sha256"],
                    "l5_fingerprint": row["l5_fingerprint"], "files_sha256": hashes,
                    "partition_sha256": file_sha256(parts)})
            print("staged", sid, flush=True)
    for slot in (0, 1):
        (output / f"production_{slot}.txt").write_text("".join(s + "\n" for s in initial[slot::2]))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", nargs="+")
    args = parser.parse_args()
    stage(args.previous, args.output, args.cases)
