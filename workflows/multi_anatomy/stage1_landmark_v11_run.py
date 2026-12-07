"""Prepare the fixed V11 comparison, train, and replay the original G0 decoder."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np
import torch

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v9_data import FIT
from .stage1_landmark_v9_model import supervision
from .stage1_landmark_v91_decoder import density_modes, weighted_bins
from .stage1_landmark_v92_evaluate import CENTER_KEYS, decode_foreground, npz
from .stage1_landmark_v11_data import ARMS, PROTOCOL, V9, V91, actor, establish, sources, targets
from .stage1_landmark_v11_model import JointAnatomicalModel, centered, geometry, initialized, train

COMPARE = ("xyz_mm", "vertex_index", "semantic", "embedding", "decoder_eligible", "membership", *CENTER_KEYS)


def frozen_actor(data, bundle, scene, split, model):
    sid, xyz, prob = scene["case"], scene["xyz"], scene["probability"]
    device = torch.device("cpu")
    with torch.inference_mode():
        features = model.r2.features(*geometry(xyz, device))
        replay = model.r2.out(features).softmax(-1).numpy()
    np.testing.assert_allclose(replay, prob, rtol=2e-4, atol=3e-5)
    np.testing.assert_array_equal(replay.argmax(axis=1), scene["semantic"])
    if sid in FIT:
        old_p = bundle["m1"] / "features" / f"{sid}.npz"
        old = sealed(old_p.with_suffix(".json"))
        check(old_p, old["actor_array_sha256"])
        if old["frozen_checkpoint_sha256"] != split["initialization"]["R2"]["sha256"]:
            raise ValueError("Cached M1 features use a different R2 encoder")
        cached = npz(old_p)
        np.testing.assert_array_equal(cached["vertex_index"], scene["vertex_index"])
        np.testing.assert_array_equal(cached["xyz_mm"], xyz)
        np.testing.assert_array_equal(cached["probability"], prob)
        np.testing.assert_allclose(features.numpy(), cached["features"], rtol=2e-4, atol=3e-5)
        features = torch.from_numpy(cached["features"])
        gold = bundle["g0"] / "predictions/G0" / f"{sid}.npz"
        stamp = sealed(bundle["g0"] / "freeze.json")["predictions"]["G0"][sid]
    else:
        p = data / "benchmark/case_receipts" / f"{sid}.json"
        archived = sealed(p)
        prior = archived["sources"]["frozen_checkpoints"]
        if any(prior[key] != split["initialization"][tag]["sha256"] for key, tag in (("R2-61", "R2"), ("M1", "M1"))):
            raise ValueError("V10.1 G0 has different initialization")
        stamp = archived["predictions"]["B0"]
        gold = data / "benchmark/predictions/B0" / f"{sid}.npz"
    check(gold, stamp)
    expected = npz(gold)
    with torch.inference_mode():
        coordinates = torch.from_numpy(centered(xyz, read_json(V9)))
        embedding = model.m1(coordinates, features, torch.from_numpy(prob)).numpy()
    archived_embedding = expected.get("embedding")
    if archived_embedding is not None:
        np.testing.assert_allclose(embedding, archived_embedding, atol=2e-6, rtol=2e-5)
    expected_prob = expected.get("decoder_probability", expected["probability"][:, :4])
    np.testing.assert_array_equal(prob, expected_prob)
    # Preserve archived float values after rechecking the same frozen representation.
    public = decoded(scene, split, prob, embedding if archived_embedding is None else archived_embedding)
    for key in COMPARE:
        if key in expected:
            np.testing.assert_array_equal(public[key], expected[key], err_msg=f"{sid} {key}")
    return public, features.numpy(), {"source": str(gold), "sha256": stamp,
                    "max_abs_embedding_replay_delta": None if archived_embedding is None else
                    float(np.max(np.abs(embedding - archived_embedding))),
                    "max_abs_semantic_replay_delta": float(np.max(np.abs(prob - replay))),
                    "memberships_exact": True, "archived_centers_compared_exactly": archived_embedding is not None}


def decoded(scene, split, probabilities, embedding):
    xyz = scene["xyz"]
    semantic = probabilities.argmax(1).astype(np.int8)
    output = decode_foreground(xyz, semantic, probabilities, embedding, split["decoder"], split["decoder_factor"])
    return {"xyz_mm": xyz, "vertex_index": scene["vertex_index"], "semantic": semantic,
            "probability": probabilities, "embedding": embedding, **output}


def density_receipt(prediction, split):
    cfg = split["decoder"]
    xyz = prediction["xyz_mm"].astype(np.float64)
    coordinates = prediction["embedding"].astype(np.float64) * cfg["m1_units_to_mm"]
    prob = prediction["probability"].max(axis=1)
    basin_id = np.full(len(xyz), -1, dtype=np.int32)
    peak_xyz = np.empty_like(prediction["centers_xyz_mm"])
    peak_density = np.empty(len(peak_xyz), dtype=np.float64)
    for part in range(3):
        at = np.flatnonzero(prediction["decoder_eligible"] & (prediction["semantic"] == part))
        if not len(at):
            continue
        bandwidth = np.asarray(cfg["bandwidth_mm"][part]) * split["decoder_factor"]
        scale = np.r_[bandwidth, np.repeat(np.exp(np.log(bandwidth).mean()), coordinates.shape[1] - 3)]
        bins, physical, mass, count, mapping = weighted_bins(xyz[at], coordinates[at] / scale,
                                                              prob[at], cfg["measured_pooling_mm"])
        _, density, parent = density_modes(bins, mass, cfg)
        support = np.bincount(parent, weights=count, minlength=len(bins))
        peaks = np.flatnonzero(support)
        peaks = peaks[np.lexsort((peaks, -density[peaks], -support[peaks]))]
        ids = np.flatnonzero(prediction["center_part"] == part)
        np.testing.assert_array_equal(support[peaks], prediction["center_support"][ids])
        peak_density[ids], peak_xyz[ids] = density[peaks], physical[peaks]
        lookup = np.full(len(bins), -1, dtype=np.int32)
        lookup[peaks] = ids
        basin_id[at] = lookup[parent[mapping]]
    if not np.array_equal(basin_id >= 0, prediction["decoder_eligible"]):
        raise ValueError("Initial density basins must cover every G0-eligible measured vertex")
    return {"density_peak_xyz_mm": peak_xyz, "density_peak_weight": peak_density, "vertex_density_peak": basin_id}


def prepare(data, out):
    establish(data, out)
    prepare_training(data, out)


def prepare_training(data, out, previous=None):
    split = sealed(out / "split.json")
    bundle = sources(data)
    model = initialized(split, torch.device("cpu")).eval()
    cases = {}
    cfg = read_json(V9)
    cached_plan = sealed(previous / "training_inputs.json") if previous is not None else {"cases": {}}
    for sid in split["training"]:
        if sid in cached_plan["cases"]:
            card = cached_plan["cases"][sid]
            for directory, key in (("actor/fitting", "actor_sha256"), ("privileged/training", "training_target_sha256")):
                relative = Path(directory) / f"{sid}.npz"
                check(previous / relative, card[key])
                (out / relative).parent.mkdir(parents=True, exist_ok=True)
                copyfile(previous / relative, out / relative)
                check(out / relative, card[key])
            cases[sid] = card
            continue
        _, scene = actor(data, bundle, sid)
        prediction, features, proof = frozen_actor(data, bundle, scene, split, model)
        target = targets(data, bundle, scene, split)
        base = split["cases"][sid]
        instance = target["instance_target"]
        semantic = target["semantic_target"]
        if (target["reference_sha256"] != base["reference_sha256"]
                or (instance >= 0).sum() != base["complete_instances"]
                or target["reliable_lumbar_owners"] != base["lumbar_owners"]):
            raise ValueError(f"Training targets differ from source accounting: {sid}")
        rows = supervision(scene["xyz"], instance, semantic, cfg["hard_negative_distance_mm"], cfg["seed"])
        fields = {f"{key}_{i}": val for i, row in enumerate(rows)
                  for key, val in zip(("points", "groups", "n", "positive", "negative"), row)}
        actor_sha = emit(out / "actor/fitting" / f"{sid}.npz", **prediction, features=features)
        target_sha = emit(out / "privileged/training" / f"{sid}.npz", vertex_index=scene["vertex_index"],
                          semantic_target=semantic, instance_target=instance, classes_with_instance_targets=len(rows), **fields)
        cases[sid] = {"actor_sha256": actor_sha, "training_target_sha256": target_sha,
                      "semantic_points": np.bincount(semantic + 1, minlength=5)[1:].tolist(),
                      "instance_points": int((instance >= 0).sum()),
                      "instance_count": len(target["references"]),
                      "hard_positive_pairs": sum(len(r[3]) for r in rows),
                      "hard_negative_pairs": sum(len(r[4]) for r in rows), "baseline": proof}
        print("prepared and reproduced B0", sid, len(scene["xyz"]), flush=True)
    receipt(out / "training_inputs.json", {"cases": cases, "split_sha256": file_sha256(out / "split.json"),
                                          "internal_test_targets_materialized": False})


def checkpoint_freeze(out, split):
    trained = {}
    for arm in ARMS[1:]:
        path = out / "checkpoints" / arm / "training.json"
        if not path.exists():
            raise ValueError(f"Missing trained arm {arm}")
        row = sealed(path)
        check(out / "split.json", row["split_sha256"])
        check(out / "training_inputs.json", row["input_sha256"])
        check(Path(row["checkpoint"]), row["checkpoint_sha256"])
        if row["training"] != split["training"] or row["internal_test_loaded"]:
            raise ValueError("Checkpoint used a different data split")
        trained[arm] = {"checkpoint": row["checkpoint"], "checkpoint_sha256": row["checkpoint_sha256"],
                        "training_json_sha256": file_sha256(path)}
    receipt(out / "checkpoint_freeze.json", {"trained": trained, "protocol_sha256": file_sha256(PROTOCOL),
                "split_sha256": file_sha256(out / "split.json"), "decoder_sha256": file_sha256(V91),
                "evaluation_code_sha256": file_sha256(Path(__file__).with_name("stage1_landmark_v11_evaluate.py"))})


def predict(data, out):
    split = sealed(out / "split.json")
    check(PROTOCOL, split["protocol_sha256"])
    check(V91, split["decoder_sha256"])
    checkpoint_freeze(out, split)
    freeze = sealed(out / "checkpoint_freeze.json")
    plan = sealed(out / "training_inputs.json")
    bundle, cfg = sources(data), read_json(V9)
    device = torch.device("cpu")
    initial = initialized(split, device).eval()
    models = {}
    for arm, row in freeze["trained"].items():
        instance = JointAnatomicalModel().eval()
        instance.load_state_dict(torch.load(row["checkpoint"], map_location=device, weights_only=True))
        if arm == "B1":
            for k, v in instance.r2.state_dict().items():
                torch.testing.assert_close(v, initial.r2.state_dict()[k], rtol=0, atol=0)
        models[arm] = instance
    all_digests = {arm: {} for arm in ARMS}
    reproductions = {}
    for sid in split["training"] + split["internal_test"]:
        started = perf_counter()
        _, scene = actor(data, bundle, sid)
        if sid in split["training"]:
            p = out / "actor/fitting" / f"{sid}.npz"
            check(p, plan["cases"][sid]["actor_sha256"])
            base = npz(p)
            features = base.pop("features")
            proof = plan["cases"][sid]["baseline"]
        else:
            base, features, proof = frozen_actor(data, bundle, scene, split, initial)
        representations = {"B0": base}
        xyz = torch.from_numpy(centered(scene["xyz"], cfg))
        measured = geometry(scene["xyz"], device)
        with torch.inference_mode():
            for arm, model in models.items():
                if arm == "B1":
                    prob = base["probability"]
                    embedding = model.m1(xyz, torch.from_numpy(features), torch.from_numpy(prob)).numpy()
                else:
                    logits, embedded = model(measured, xyz)
                    prob, embedding = logits.softmax(-1).numpy(), embedded.numpy()
                representations[arm] = decoded(scene, split, prob, embedding)
        for arm, row in representations.items():
            np.testing.assert_array_equal(row["xyz_mm"], scene["xyz"])
            np.testing.assert_array_equal(row["vertex_index"], scene["vertex_index"])
            all_digests[arm][sid] = emit(out / "predictions" / arm / f"{sid}.npz", **row, **density_receipt(row, split))
        reproductions[sid] = proof
        print("full G0 inference", sid, len(scene["xyz"]), round(perf_counter() - started, 2), flush=True)
    receipt(out / "prediction_freeze.json", {"predictions": all_digests, "B0_reproduction": reproductions,
            "checkpoint_freeze_sha256": file_sha256(out / "checkpoint_freeze.json"),
            "split_sha256": file_sha256(out / "split.json"), "decoder_sha256": file_sha256(V91),
            "internal_test_references_loaded": False})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "train", "predict", "score", "review"))
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--arm", choices=ARMS[1:])
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.stage == "prepare":
        prepare(args.data, args.out)
    elif args.stage == "train":
        if args.arm is None:
            p.error("training requires --arm")
        train(args.out, args.arm, torch.device(args.device))
    elif args.stage == "predict":
        predict(args.data, args.out)
    elif args.stage == "score":
        from .stage1_landmark_v11_evaluate import evaluate
        evaluate(args.data, args.out)
    else:
        from .stage1_landmark_v11_review import review
        review(args.data, args.out)
