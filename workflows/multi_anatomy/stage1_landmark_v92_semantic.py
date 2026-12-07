"""Train a compact five-class semantic head and freeze foreground decisions."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v5_model import CONFIG as V5_CONFIG
from .stage1_landmark_v51_experiment import forward, frozen
from .stage1_landmark_v51_model import semantic_loss
from .stage1_landmark_v51_train import CONFIG as V51_CONFIG
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v9_data import FIT, CALIBRATION, VALIDATION, RETROSPECTIVE, load_scene
from .stage1_landmark_v9_features import PROTOCOL as V9_PROTOCOL
from .stage1_landmark_v9_train import scene_inputs
from .stage1_landmark_v91_run import PROTOCOL as V91_PROTOCOL

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v9_2/protocol.json")
ARMS = ("S0", "S1", "S2", "S2-UNKNOWN")
DEVELOPMENT = FIT + CALIBRATION
HELD = VALIDATION + RETROSPECTIVE


class ExpandedSemantics(nn.Module):
    def __init__(self, other_prior):
        super().__init__()
        self.other_logit = float(np.log(other_prior / (1. - other_prior)))
        self.residual = nn.Sequential(nn.Linear(63, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 5))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, xyz, features, probability):
        normalized = F.layer_norm(features, (features.shape[-1],))
        residual = self.residual(torch.cat((xyz, normalized, probability), dim=1))
        base = torch.cat((probability.clamp_min(1e-6).log(),
                          probability.new_full((len(probability), 1), self.other_logit)), dim=1)
        return base + residual


def foreground(probability, semantics, original, threshold):
    """Preserve accepted point density weights when rerouting the frozen decoder."""
    result = np.zeros_like(original)
    eligible = (semantics >= 0) & (semantics < 3) & (probability.max(axis=1) >= threshold)
    point_id = np.flatnonzero(eligible)
    result[point_id, semantics[point_id]] = np.maximum(original[eligible].max(axis=1), threshold)
    result[~eligible, 3] = 1
    return result, eligible


def abstain(probability, threshold, margin):
    labels = probability.argmax(axis=1).astype(np.int8)
    second, first = np.sort(probability, axis=1)[:, -2:].T
    rejected = (first < threshold) | ((first - second) < margin)
    labels[rejected] = -1
    return labels


def basic_metrics(labels, predicted):
    valid = labels >= 0
    assigned = predicted[valid]
    target = labels[valid]
    matrix = np.bincount(6 * target.astype(np.int64) + np.where(assigned < 0, 5, assigned),
                         minlength=30).reshape(5, 6)
    matched = np.diag(matrix[:, :5])
    support = matrix.sum(axis=1)
    n_pred = matrix[:, :5].sum(axis=0)
    recall = matched / np.maximum(1, support)
    precision = matched / np.maximum(1, n_pred)
    f1 = 2 * matched / np.maximum(1, support + n_pred)
    return {"confusion": matrix, "recall": recall, "precision": precision, "f1": f1,
            "macro_f1": float(f1[support > 0].mean()), "support": support,
            "target_precision": float(matched[:3].sum() / max(1, n_pred[:3].sum())),
            "other_as_target": float(matrix[4, :3].sum() / max(1, support[4])),
            "accepted_reference": int((assigned >= 0).sum()), "accepted_total": int((predicted >= 0).sum())}


def calibrate(probability, expanded_target, cfg):
    raw = basic_metrics(expanded_target, probability.argmax(axis=1))
    trials = []
    for p, margin in cfg["rejection_grid"]:
        semantic = abstain(probability, p, margin)
        result = basic_metrics(expanded_target, semantic)
        loss = raw["recall"][:3] - result["recall"][:3]
        guard = bool(np.max(loss) <= cfg["rejection_max_target_recall_loss"])
        rank = [int(guard), -float(np.max(loss)) if not guard else 0.,
                result["target_precision"] - result["other_as_target"], result["accepted_reference"]]
        trials.append({"probability": p, "margin": margin, "rank": rank, "metrics": result,
                       "max_target_recall_loss": float(np.max(loss))})
    selected = max(trials, key=lambda q: q["rank"])
    return selected, trials


def source(release, v9, v91):
    manifest = sealed(release / "actor_manifest.json")
    if set(manifest["sessions"]) != set(DEVELOPMENT + HELD):
        raise ValueError("V9.2 sessions must match the frozen partition")
    a, b = (sealed(d / "freeze.json") for d in (v9, v91))
    check(release / "dataset.json", a["dataset_sha256"])
    check(release / "dataset.json", b["dataset_sha256"])
    check(v9 / "freeze.json", b["v9_freeze_sha256"])
    check(v91 / "selection.json", b["selection_sha256"])
    prior = sealed(v91 / "selection.json")
    check(V91_PROTOCOL, prior["protocol_sha256"])
    if prior["selected"] != "D1-M1":
        raise ValueError("Expected the archived selected D1-M1 decoder")
    return manifest, a["dataset_sha256"]


def e1_cache(release, v51, out, cases):
    model, metadata = frozen(v51 / "models/E1-61", v51, "cpu")
    archive = sealed(v51 / "prediction_seal.json")["arms"]["E1-61"]
    v51_cfg, v5_cfg = read_json(V51_CONFIG), read_json(V5_CONFIG)
    for sid in cases:
        scene = load_scene(release, sid)
        result, seconds = forward(model, metadata["arm"], scene["xyz"], v51_cfg, v5_cfg, "cpu")
        probability = result["probability"]
        max_delta = None
        if sid in archive["sessions"]:
            reference = v51 / "predictions" / f"E1-61-{sid}.npz"
            check(reference, archive["sessions"][sid]["sha256"])
            with np.load(reference, allow_pickle=False) as z:
                expected = z["probability"]
            np.testing.assert_allclose(probability, expected, rtol=3e-4, atol=5e-5)
            np.testing.assert_array_equal(probability.argmax(1), expected.argmax(1))
            max_delta = float(np.max(np.abs(probability - expected)))
        path = out / "e1_cache" / f"{sid}.npz"
        digest = emit(path, xyz_mm=scene["xyz"], vertex_index=scene["vertex_index"], probability=probability)
        receipt(path.with_suffix(".json"), {"sha256": digest, "checkpoint_sha256": metadata["checkpoint_sha256"],
                "cloud_sha256": scene["cloud_sha256"], "archived_probability_max_delta": max_delta, "seconds": seconds})
        print("E1-61", sid, len(scene["xyz"]), flush=True)


def inputs(v9, sid, cfg):
    (_, features, probability), data = scene_inputs(v9, sid, read_json(V9_PROTOCOL))
    xyz = data.pop("xyz_mm")
    centered = (xyz.astype(np.float64) - xyz.mean(axis=0, dtype=np.float64)) / cfg["coordinate_scale_mm"]
    return (torch.from_numpy(centered.astype(np.float32)), features, probability), {"xyz_mm": xyz, **data}


def reference(out, sid, manifest):
    path = out / "references" / f"{sid}.npz"
    check(path, manifest["sessions"][sid]["sha256"])
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def train(release, v9, v91, out):
    cfg = read_json(PROTOCOL)
    _, digest = source(release, v9, v91)
    reference_manifest = out / "development_reference_manifest.json"
    dev = sealed(reference_manifest)
    oracle = sealed(out / "oracle_foreground.json")
    review = sealed(out / "quality/other_quality.json")
    check(reference_manifest, oracle["development_reference_manifest_sha256"])
    check(reference_manifest, review["source_reference_manifest_sha256"])
    check(v91 / "freeze.json", oracle["v91_freeze_sha256"])
    if not (oracle["evaluator_only"] and review["admission_gate_passed"] and review["prediction_blinded"]):
        raise ValueError("The development Oracle and blinded source audit must precede training")
    if set(dev["sessions"]) != set(DEVELOPMENT):
        raise ValueError("Training requires the full fitting/calibration supervision manifest")
    calibration = {}
    dataset = []
    other_scenes = 0
    total_other = 0
    subtype_support = Counter()
    subtype_scenes = defaultdict(set)
    for sid in DEVELOPMENT:
        vectors, data = inputs(v9, sid, cfg)
        labels = reference(out, sid, dev)
        for field in ("xyz_mm", "vertex_index"):
            np.testing.assert_array_equal(data[field], labels[field])
        y = labels["expanded_target"].astype(np.int64)
        if sid in CALIBRATION:
            calibration = {"vectors": vectors, "data": data, "target": y, "common": labels["common_target"]}
            continue
        n = int((y == 4).sum())
        total_other += n
        other_scenes += n > 0
        for k in (1, 2, 3, 7):
            n = int(np.sum((y == 4) & (labels["native_subtype"] == k)))
            if n:
                subtype_support[k] += n
                subtype_scenes[k].add(sid)
        dataset.append((vectors, torch.from_numpy(y)))
    covered = sum(subtype_support[k] >= cfg["minimum_subtype_points"]
                  and len(subtype_scenes[k]) >= cfg["minimum_subtype_anatomies"] for k in subtype_support)
    if (total_other < cfg["minimum_other_points"] or other_scenes < cfg["minimum_other_anatomies"]
            or covered < cfg["minimum_supported_other_subtypes"]):
        raise ValueError(f"Insufficient expanded Other support: {total_other}, {other_scenes}, {dict(subtype_support)}")

    started = perf_counter()
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    model = ExpandedSemantics(cfg["other_prior_probability"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    base = basic_metrics(calibration["common"], calibration["data"]["semantic"])
    history, candidates = [], []
    folder = out / "checkpoints"
    folder.mkdir(exist_ok=True)
    for epoch in range(1, cfg["epochs"] + 1):
        losses = []
        model.train()
        for i in rng.permutation(len(dataset)):
            (x, h, p), target = dataset[i]
            optimizer.zero_grad(set_to_none=True)
            loss = semantic_loss(model(x, F.dropout(h, p=cfg["feature_dropout"]), p), target)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite semantic objective")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append(float(np.mean(losses)))
        if epoch not in cfg["checkpoint_epochs"]:
            continue
        model.eval()
        with torch.inference_mode():
            p = model(*calibration["vectors"]).softmax(1).numpy()
        prediction = p.argmax(axis=1)
        common = basic_metrics(calibration["common"], prediction)
        expanded = basic_metrics(calibration["target"], prediction)
        drop = float(np.max(base["recall"][:3] - common["recall"][:3]))
        guard = drop <= cfg["calibration_max_target_recall_loss"]
        path = folder / f"S2-epoch-{epoch:03d}.pt"
        torch.save(model.state_dict(), path)
        candidates.append({"epoch": epoch, "sha256": file_sha256(path), "path": str(path),
                           "rank": [int(guard), -drop if not guard else 0, expanded["macro_f1"], -epoch],
                           "max_common_target_recall_loss": drop, "common": common, "expanded": expanded})
        print("S2", epoch, history[-1], expanded["macro_f1"], common["recall"].tolist(), flush=True)
    checkpoint = max(candidates, key=lambda r: r["rank"])
    model.load_state_dict(torch.load(checkpoint["path"], weights_only=True))
    model.eval()
    with torch.inference_mode():
        p = model(*calibration["vectors"]).softmax(1).numpy()
    rejection, trials = calibrate(p, calibration["target"], cfg)
    receipt(out / "training.json", {"history": history, "candidates": candidates, "s0_common_calibration": base,
            "rejection_trials": trials, "fitting_other_points": total_other, "fitting_other_anatomies": other_scenes,
            "subtypes": dict(subtype_support), "subtype_anatomies": {k: sorted(v) for k,v in subtype_scenes.items()},
            "elapsed_seconds": perf_counter() - started, "calibration_session": CALIBRATION[0]})
    receipt(out / "selection.json", {"selected": "S2-UNKNOWN", "dataset_sha256": digest,
            "v9_freeze_sha256": file_sha256(v9 / "freeze.json"), "v91_freeze_sha256": file_sha256(v91 / "freeze.json"),
            "protocol_sha256": file_sha256(PROTOCOL), "development_reference_manifest_sha256": file_sha256(reference_manifest),
            "quality_sha256": file_sha256(out / "quality/other_quality.json"),
            "oracle_sha256": file_sha256(out / "oracle_foreground.json"),
            "semantic_checkpoint_sha256": checkpoint["sha256"], "checkpoint": checkpoint,
            "rejection": {"probability": rejection["probability"], "margin": rejection["margin"]}})
    print("selected", checkpoint["epoch"], rejection["probability"], rejection["margin"], flush=True)


def predict(release, v9, v91, out):
    _, source_sha = source(release, v9, v91)
    selection = sealed(out / "selection.json")
    check(PROTOCOL, selection["protocol_sha256"])
    check(release / "dataset.json", selection["dataset_sha256"])
    check(v9 / "freeze.json", selection["v9_freeze_sha256"])
    check(v91 / "freeze.json", selection["v91_freeze_sha256"])
    checkpoint = Path(selection["checkpoint"]["path"])
    check(checkpoint, selection["semantic_checkpoint_sha256"])
    cfg = read_json(PROTOCOL)
    model = ExpandedSemantics(cfg["other_prior_probability"])
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    model.eval()
    limit = read_json(V91_PROTOCOL)["semantic_min_probability"]
    stamps = {a: {} for a in ARMS}
    for sid in DEVELOPMENT + HELD:
        scene = load_scene(release, sid)
        vectors, data = inputs(v9, sid, cfg)
        for field, value in (("xyz_mm", scene["xyz"]), ("vertex_index", scene["vertex_index"]),
                             ("probability", scene["probability"]), ("semantic", scene["semantic"])):
            np.testing.assert_array_equal(data[field], value)
        source_p = data["probability"]
        cached = out / "e1_cache" / f"{sid}.npz"
        e1 = sealed(cached.with_suffix(".json"))
        check(cached, e1["sha256"])
        with np.load(cached, allow_pickle=False) as z:
            for field in ("xyz_mm", "vertex_index"):
                np.testing.assert_array_equal(data[field], z[field])
            p_e1 = z["probability"]
        with torch.inference_mode():
            p_new = model(*vectors).softmax(1).numpy()
        for a, probability in zip(ARMS, (np.pad(source_p, ((0,0),(0,1))), p_e1, p_new, p_new)):
            semantic = (abstain(probability, selection["rejection"]["probability"], selection["rejection"]["margin"])
                        if a == "S2-UNKNOWN" else probability.argmax(1).astype(np.int8))
            route, eligible = foreground(probability, semantic, source_p, limit)
            if a == "S0":
                route = source_p
            path = out / "semantic" / a / f"{sid}.npz"
            stamps[a][sid] = emit(path, xyz_mm=data["xyz_mm"], vertex_index=data["vertex_index"], semantic=semantic,
                           confidence=probability.max(axis=1), probability=probability, rejection=semantic < 0,
                           decoder_probability=route, foreground=eligible)
        print("semantic actor", sid, len(scene["xyz"]), flush=True)
    receipt(out / "semantic_freeze.json", {"predictions": stamps, "dataset_sha256": source_sha,
             "selected": selection["selected"], "selection_sha256": file_sha256(out / "selection.json")})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("e1-development", "e1-held", "train", "predict"))
    for name in ("release", "v51", "v9_run", "v91_run", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase.startswith("e1-"):
        if args.phase == "e1-held":
            selection = sealed(args.out / "selection.json")
            check(args.release / "dataset.json", selection["dataset_sha256"])
        e1_cache(args.release, args.v51, args.out, DEVELOPMENT if args.phase == "e1-development" else HELD)
    elif args.phase == "train":
        train(args.release, args.v9_run, args.v91_run, args.out)
    else:
        predict(args.release, args.v9_run, args.v91_run, args.out)
