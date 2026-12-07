"""Verify the ordered V10.1 fitting subsets and isolate measured inputs."""

from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v9_data import FIT, load_scene, load_targets
from .stage1_landmark_v9_features import PROTOCOL as V9
from .stage1_landmark_v91_run import PROTOCOL as V91
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v101_benchmark import actor_record, load_partitions, target_scene
from .stage1_landmark_v7_study import reference
from .stage1_multilane_clouds import read_cloud

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v11/protocol.json")
ARMS = ("B0", "B1", "B2", "J1")


def sources(data):
    root = data.parent
    return {key: root / path for key, path in {
        "old_data": "stage1-model-b-v8-2-20261206/release",
        "r2": "stage1-model-b-v5-1-20261204",
        "m1": "stage1-model-b-v9-20261206/run",
        "d1": "stage1-model-b-v9-1-20261206/run",
        "other": "stage1-model-b-v9-2-20261206/run",
        "g0": "stage1-model-b-v9-3-20261206/run",
        "v10": "stage1-model-b-v10-20261207/run",
    }.items()}


def decoder(bundle):
    selection = sealed(bundle["d1"] / "selection.json")
    check(V91, selection["protocol_sha256"])
    if selection["selected"] != "D1-M1":
        raise ValueError("Unexpected archived decoder")
    return read_json(V91), selection["arms"]["D1-M1"]["factor"]


def validate_split(training, testing, subsets):
    if (tuple(training) != subsets["D12"] or tuple(training) + tuple(testing) != subsets["D16"]
            or len(set(training) | set(testing)) != 16 or len(testing) != 4):
        raise ValueError("V11 must use the exact ordered D12/D16 subsets")


def actor(data, bundle, sid):
    if sid in FIT:
        row = sealed(bundle["old_data"] / "actor_manifest.json")["sessions"][sid]
        return row, load_scene(bundle["old_data"], sid)
    row, frozen = actor_record(data, sid)
    cloud = read_cloud(Path(row["actor"]) / "A_fused.npz")
    return row, {"case": sid, "anatomy": sid, "xyz": frozen["xyz_mm"],
                 "vertex_index": frozen["vertex_index"], "probability": frozen["probability"],
                 "semantic": frozen["semantic"], "lane": cloud["lane"], "frame": cloud["frame"]}


def study(data, sid):
    return sealed(data / "privileged/fitting/studies" / f"{sid}.json")


def targets(data, bundle, scene, split, prediction_freeze=None):
    sid = scene["case"]
    if sid not in split["training"]:
        if prediction_freeze is None or sid not in split["internal_test"]:
            raise PermissionError("Internal test references require a complete prediction seal")
        if any(sid not in prediction_freeze["predictions"][arm] for arm in ARMS):
            raise PermissionError("Internal test predictions are incomplete")
    if sid in FIT:
        old = load_targets(bundle["old_data"], scene)
        source = sealed(bundle["old_data"] / "dataset.json")["sessions"][sid]
        path = Path(old["reference_path"])
        version = "expanded_reference" if "expanded_reference" in source else "historical_reference"
        if old["reference_sha256"] != source[version + "_sha256"]:
            raise ValueError("Historical reference version changed")
        ownership = npz(path)["owner_level"]
        return {**old, "reliable_lumbar_owners": int(np.isin(ownership, range(27, 32)).sum())}

    new = target_scene(data, sid, "fitting", {"xyz_mm": scene["xyz"], "vertex_index": scene["vertex_index"]})
    arrays = npz(Path(new["reference_path"]))
    _, part, _, _, _, _ = reference(arrays)
    return {**new, "semantic_target": np.where(np.isin(part, (0, 1, 2, 3)), part, -1).astype(np.int64),
            "instance_target": np.where(new["truth"] >= 0, new["truth"], -1).astype(np.int64),
            "reliable_lumbar_owners": int(np.isin(arrays["owner_level"], range(27, 32)).sum())}


def other_reference(data, bundle, scene):
    sid = scene["case"]
    if sid in FIT:
        manifests = sealed(bundle["other"] / "development_reference_manifest.json")
        entry = manifests["sessions"][sid]
    else:
        entry = study(data, sid)["other_reference"]
    path = Path(entry["path"])
    check(path, entry["sha256"])
    arrays = npz(path)
    np.testing.assert_array_equal(arrays["xyz_mm"], scene["xyz"])
    np.testing.assert_array_equal(arrays["vertex_index"], scene["vertex_index"])
    return {key: arrays[key] for key in ("expanded_target", "source_native")}


def establish(data, out):
    cfg = read_json(PROTOCOL)
    bundle = sources(data)
    _, subsets = load_partitions(data / "partitions.json")
    validate_split(cfg["training"], cfg["internal_test"], subsets)
    sessions = (*cfg["training"], *cfg["internal_test"])
    manifest = data / "release/actor_manifest.json"
    release = sealed(manifest)
    check(data / "partitions.json", release["partitions_sha256"])
    for key in ("historical_actor_manifest", "historical_reference_release"):
        check(Path(release[key]), release[key + "_sha256"])
    if any(tuple(release["actor_available_fitting_subsets"][key]) != subsets[key] for key in ("D8", "D12", "D16")):
        raise ValueError("Actor release and frozen fitting subsets disagree")
    v8 = sealed(bundle["old_data"] / "dataset.json")
    prior = sealed(bundle["v10"] / "pretraining.json")
    audit = sealed(data / "dependency_audit.json")
    dependencies = audit["documented_or_configured_prior_ids"]
    fitting = sealed(data / "privileged/fitting/manifest.json")
    r2 = bundle["r2"] / "models/R2-61"
    r2_meta = sealed(r2 / "frozen.json")
    selection = sealed(bundle["m1"] / "selection.json")
    m1 = selection["arms"]["M1"]
    check(V9, selection["protocol_sha256"])
    check(bundle["old_data"] / "dataset.json", selection["dataset_sha256"])
    m1_freeze = sealed(bundle["m1"] / "freeze.json")
    check(bundle["m1"] / "selection.json", m1_freeze["selection_sha256"])
    d1 = sealed(bundle["d1"] / "selection.json")
    check(bundle["m1"] / "freeze.json", d1["v9_freeze_sha256"])
    g0 = sealed(bundle["g0"] / "freeze.json")
    check(bundle["g0"] / "selection.json", g0["selection_sha256"])
    check(bundle["old_data"] / "dataset.json", g0["dataset_sha256"])
    g0_selection = sealed(bundle["g0"] / "selection.json")
    check(bundle["d1"] / "freeze.json", g0_selection["v91_freeze_sha256"])
    check(bundle["m1"] / "freeze.json", g0_selection["v9_freeze_sha256"])
    d1_freeze = sealed(bundle["d1"] / "freeze.json")
    check(bundle["d1"] / "selection.json", d1_freeze["selection_sha256"])
    init_roles = {"R2_fitting": r2_meta["roles"]["fitting"], "R2_checkpoint_selection": r2_meta["roles"]["calibration"],
                  "M1_fitting": read_json(V9)["fitting"], "M1_checkpoint_selection": [selection["calibration_case"]]}
    known = set(dependencies) | set(sum(init_roles.values(), []))
    if known.intersection(cfg["internal_test"]):
        raise ValueError("Internal test anatomy has a recorded initialization dependency")
    model_paths = {"R2": r2 / "checkpoint.pt", "M1": Path(m1["path"])}
    checksums = {"R2": r2_meta["checkpoint_sha256"], "M1": m1["sha256"]}
    for key, path in model_paths.items():
        check(path, checksums[key])
    case_rows = {}
    for sid in sessions:
        row = release["sessions"][sid]
        if row["anatomy"] != sid:
            raise ValueError("Sessions must be independent by anatomy")
        if sid in FIT:
            record = prior["graph_audit"][sid]
            entry = v8["sessions"][sid]
            version = "expanded_reference" if "expanded_reference" in entry else "historical_reference"
            if record["reference_sha256"] != entry[version + "_sha256"]:
                raise ValueError("Historical fitting reference differs from the benchmark audit")
            src = Path(entry[version])
            nums = (record["measured"], record["qualified_instance_points"], record["qualified_lumbar_owner"])
            ref_hash = record["reference_sha256"]
        else:
            entry = study(data, sid)
            if entry != fitting["sessions"][sid]:
                raise ValueError("Case reference receipt differs from V10.1 fitting release")
            src = Path(entry["references_path"])
            c = entry["counts"]
            nums = (c["measured"], c["complete_lumbar_identity"], c["lumbar_owner"])
            ref_hash = entry["references_sha256"]
        if nums[0] != row["measured_vertices"]:
            raise ValueError("Actor and offline audit sizes differ")
        check(src, ref_hash)
        check(Path(row["actor"]) / "A_fused.npz", row["cloud_sha256"])
        case_rows[sid] = dict(zip(("measured", "complete_instances", "lumbar_owners"), nums))
        case_rows[sid].update(reference_sha256=ref_hash, cloud_sha256=row["cloud_sha256"])
    totals = {k: sum(r[k] for r in case_rows.values()) for k in ("measured", "complete_instances", "lumbar_owners")}
    if any(v != cfg["expected_" + k] for k, v in totals.items()):
        raise ValueError(f"D16 release counts differ from the planned audit: {totals}")
    settings, factor = decoder(bundle)
    receipt(out / "split.json", {
        "training": cfg["training"], "internal_test": cfg["internal_test"], "cases": case_rows, "totals": totals,
        "partition_sha256": file_sha256(data / "partitions.json"), "actor_manifest_sha256": file_sha256(manifest),
        "fitting_manifest_sha256": file_sha256(data / "privileged/fitting/manifest.json"),
        "dependency_audit_sha256": file_sha256(data / "dependency_audit.json"),
        "protocol_sha256": file_sha256(PROTOCOL), "decoder_sha256": file_sha256(V91),
        "decoder": settings, "decoder_factor": factor, "initialization_roles": init_roles,
        "initialization": {key: {"path": str(path), "sha256": checksums[key]} for key, path in model_paths.items()},
    })
