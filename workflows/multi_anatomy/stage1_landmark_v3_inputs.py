"""Verify and read frozen Model B evidence and matched evaluation references."""

from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json, validate_seal
from .stage1_landmark_v2_data import (
    BASE_PROTOCOL, LEVELS, grouped_rows, identity, make_supervision, public_cloud, target_candidates,
)
from .stage1_landmark_observability import LEVEL_CODES
from .stage1_multilane_clouds import read_cloud

EXPERIMENT = Path("experiments/multi_anatomy/stage1_model_b_v3")
FACTORS = ("part", "level", "side")
CHECKPOINT = "bef32cf1c3c1bcc8ecfd03f012efaf1a8436b1ed4266caaf2d8a4b43c905b47b"


def frozen_inputs(v1, v2):
    for root, files in ((v2, ("input_audit", "predictions", "models/V2-C/frozen", "models/V2-C+Home/frozen")),
                        (v1, ("model_a_dependencies", "held_out_predictions", "model_b/frozen"))):
        for name in files:
            validate_seal(root / f"{name}.json")
    audit = read_json(v2 / "input_audit.json")
    config = read_json(BASE_PROTOCOL)
    expected = {role: config[role] for role in ("training", "calibration", "evaluation")}
    deps = read_json(v1 / "model_a_dependencies.json")
    v2_predictions = read_json(v2 / "predictions.json")
    if (deps["model_b_partition"] != expected or audit["partition"] != expected
            or audit["model_a_dependencies_sha256"] != file_sha256(v1 / "model_a_dependencies.json")
            or audit["B1_prediction_sha256"] != file_sha256(v1 / "held_out_predictions.json")
            or audit["landmarks"] != v2_predictions["landmarks"]
            or deps["sessions"].keys() != audit["sessions"].keys()):
        raise ValueError("Frozen study digests or partitions disagree")
    for session, entry in audit["sessions"].items():
        original = deps["sessions"][session]
        ancestry = set(expected["training"]) - {entry["anatomy"]}
        declared = entry["fitting_selection_and_calibration"]
        seal = v1 / "actor" / session / "actor.json"
        if (any(entry[key] != value for key, value in original.items())
                or set(declared) != {"fit","selection","calibration"}
                or any(set(cases) != ancestry for cases in declared.values())
                or entry["anatomy"] not in expected[entry["source_role"]]
                or validate_seal(seal) != entry["actor_sha256"]
                or read_json(seal)["files"]["A_fused.npz"] != entry["cloud_sha256"]):
            raise ValueError(f"Model A ancestry or point-cloud seal failure for {session}")
    for arm in ("V2-C", "V2-C+Home"):
        path = v2 / "models" / arm / "frozen.json"
        frozen = read_json(path)
        if (frozen["roles"] != expected or frozen["landmarks"] != audit["landmarks"]
                or frozen["input_audit_sha256"] != file_sha256(v2 / "input_audit.json")
                or file_sha256(path.parent / "checkpoint.pt") != frozen["checkpoint_sha256"]
                or (arm == "V2-C" and frozen["checkpoint_sha256"] != CHECKPOINT)):
            raise ValueError(f"Frozen model mismatch for {arm}")
        for session, entry in v2_predictions["sessions"].items():
            if (audit["sessions"][session]["source_role"] != "evaluation"
                    or entry["arms"][arm]["frozen_sha256"] != file_sha256(path)):
                raise ValueError(f"Prediction model link mismatch for {session}/{arm}")
    b1 = v1 / "model_b/checkpoint.pt"
    if file_sha256(b1) != audit["B1_checkpoint_sha256"]:
        raise ValueError("Original Model B checkpoint changed")
    return audit, v2_predictions


def held_evidence(v2, predictions, session, arm="V2-C"):
    path = v2 / "predictions" / f"{session}_{arm}.npz"
    record = predictions["sessions"][session]["arms"][arm]
    if file_sha256(path) != record["prediction_sha256"]:
        raise ValueError(f"Changed predictions for {session} {arm}")
    with np.load(path, allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


def cal_evidence(v1, v2, audit):
    import torch

    from .stage1_landmark_v2 import evidence
    from .stage1_landmark_v2_data import PROTOCOL as V2_PROTOCOL
    from .stage1_landmark_v2_model import LandmarkV2, neighborhood_features

    cfg = read_json(V2_PROTOCOL)
    receipt = read_json(v2 / "models/V2-C/frozen.json")
    if file_sha256(V2_PROTOCOL) != receipt["protocol_sha256"]:
        raise ValueError("V2 feature protocol changed")
    model = LandmarkV2("V2-C", audit["landmarks"], cfg)
    model.load_state_dict(torch.load(v2 / "models/V2-C/checkpoint.pt", weights_only=True, map_location="cpu"))
    model.eval()
    for session, entry in audit["sessions"].items():
        if entry["source_role"] != "calibration":
            continue
        _, xyz, _ = public_cloud(v1, entry, session)
        with torch.inference_mode():
            features = torch.from_numpy(neighborhood_features(xyz, cfg["radii_mm"]))
            output = model(features, torch.from_numpy(xyz))
            calls, landmark, factors = evidence(xyz, output, audit["landmarks"], cfg)
        yield session, {**factors, "landmark":landmark, "nodes":output["nodes"].numpy(),
                        "edges":output["edges"].softmax(-1).numpy(),
                        "point_region":output["point_region"].numpy()}, calls


def evaluator_session(v1, prior, audit, session):
    entry = audit["sessions"][session]
    if validate_seal(v1 / "observability.json") != audit["observability_sha256"]:
        raise ValueError("The sealed observability references changed")
    rows = {row["landmark"]:row for row in grouped_rows(v1)[session]}
    cloud, _, _ = public_cloud(v1, entry, session)
    path = prior / "matched/clouds" / session / "evaluator/R2_raw.npz"
    if file_sha256(path) != entry["r2_sha256"]:
        raise ValueError(f"Changed qualified echo reference for {session}")
    r2 = read_cloud(path)
    _, labels, _, ray = make_supervision(rows.values(), cloud, r2, audit["landmarks"])
    cfg = read_json(BASE_PROTOCOL)
    eligible = {name:target_candidates(row, cloud, r2, cfg)[1] for name,row in rows.items()}
    strict = {}
    for name, indices in eligible.items():
        row = rows[name]
        level, side = identity(name)[1:]
        opposite = rows.get(name[:-1]+("R" if side == 0 else "L")) if side in (0, 1) else None
        if len(indices):
            xyz = cloud["xyz_mm"][indices]
            distance = np.linalg.norm(xyz-row["reference_base_mm"], axis=1)
            keep = (distance <= 5) & (ray[indices] == LEVEL_CODES[LEVELS[level]])
            if opposite and opposite["annotation_reviewed"]:
                away = np.linalg.norm(xyz-opposite["reference_base_mm"], axis=1)
                keep &= ~((away <= 5) & (away < distance))
            strict[name] = indices[keep]
        else:
            strict[name] = indices
    return rows, cloud, labels, ray, eligible, strict
