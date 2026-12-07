"""Fit, calibrate and freeze supervised anatomical-part instance embeddings."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v8_audit import PROTOCOL as V8_PROTOCOL
from .stage1_landmark_v8_evaluation import PARTS, evaluate
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v9_data import load_scene
from .stage1_landmark_v9_features import PROTOCOL
from .stage1_landmark_v9_model import PartEmbedding, decode, instance_loss, labeled_groups, supervision


def scene_inputs(out, sid, cfg):
    path = out / "features" / f"{sid}.npz"
    source = sealed(path.with_suffix(".json"))
    check(path, source["actor_array_sha256"])
    with np.load(path, allow_pickle=False) as z:
        frozen = dict(z)
    xyz = frozen["xyz_mm"].astype(np.float32)
    centered = (xyz - xyz.mean(axis=0, dtype=np.float64)) / cfg["coordinate_scale_mm"]
    inputs = (torch.from_numpy(centered.astype(np.float32)), torch.from_numpy(frozen.pop("features")),
              torch.from_numpy(frozen["probability"]))
    return inputs, frozen


def fitting_scene(release, out, sid, cfg, include_provisional):
    inputs, data = scene_inputs(out, sid, cfg)
    truth = load_scene(release, sid, targets=True, include_provisional=include_provisional)
    np.testing.assert_array_equal(truth["xyz"], data["xyz_mm"])
    np.testing.assert_array_equal(truth["vertex_index"], data["vertex_index"])
    rows = supervision(truth["xyz"], truth["instance_target"], truth["semantic_target"],
                       cfg["hard_negative_distance_mm"], cfg["seed"])
    return inputs, [tuple(v if isinstance(v, int) else torch.from_numpy(v) for v in row) for row in rows]


def optimize(model, optimizer, dataset, order, cfg, augment):
    epoch_loss = []
    for i in order:
        (xyz, feature, probability), rows = dataset[i]
        keep = None
        if augment:
            jitter = cfg["center_jitter_mm"] / cfg["coordinate_scale_mm"]
            xyz = xyz + torch.randn(1, 3) * jitter
            feature = F.dropout(feature, p=cfg["feature_dropout"])
            keep = torch.rand(len(xyz)) < cfg["point_keep_probability"]
        optimizer.zero_grad(set_to_none=True)
        loss, parts = instance_loss(model(xyz, feature, probability), rows, cfg, keep)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite embedding objective")
        loss.backward()
        optimizer.step()
        epoch_loss.append([loss.item(), *parts.detach().tolist()])
    return np.mean(epoch_loss, axis=0)


def optimizer_for(cfg):
    torch.manual_seed(cfg["seed"])
    model = PartEmbedding(cfg["embedding_dimension"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    return model, opt


def relationship_fit(embedding, rows, cfg):
    statistics = []
    for points, groups, n, positives, negatives in rows:
        values = embedding[points]
        centers = torch.stack([values[groups == i].mean(0) for i in range(n)])
        get_distance = lambda pairs: (embedding[pairs[:, 0]] - embedding[pairs[:, 1]]).norm(dim=1)
        local = torch.cdist(values, centers).argmin(1)
        statistics.append({
            "qualified": len(points), "instances": n, "nearest_reference_center_correct": int((local == groups).sum()),
            "median_center_distance": float(torch.pdist(centers).median()) if n > 1 else None,
            "disconnected_pairs": len(positives), "near_different_pairs": len(negatives),
            "disconnected_within_pull": int((get_distance(positives) <= 2 * cfg["pull_margin"]).sum()),
            "near_different_separated": int((get_distance(negatives) >= .9).sum()),
        })
    return dict(zip(PARTS, statistics))


def sanity(release, out, cfg):
    fit = fitting_scene(release, out, cfg["fitting"][0], cfg, True)
    model, opt = optimizer_for(cfg)
    with torch.no_grad():
        before = relationship_fit(model(*fit[0]), fit[1], cfg)
    curve = [optimize(model, opt, [fit], [0], cfg, False) for _ in range(cfg["sanity_epochs"])]
    model.eval()
    with torch.no_grad():
        embedding = model(*fit[0])
    after = relationship_fit(embedding, fit[1], cfg)
    receipt(out / "sanity.json", {"before": before, "after": after, "curve": curve,
            "scene": cfg["fitting"][0], "scoring": "offline fitting reference centers and qualified sampled pairs"})
    print("single-scene", after, flush=True)
    if any(row["nearest_reference_center_correct"] < 0.85 * row["qualified"]
           or row["median_center_distance"] is None or row["median_center_distance"] < .5
           for row in after.values()):
        raise ValueError("Single-scene embeddings failed to distinguish supervised same-class instances")


def calibration_scores(embedding, data, oracle, cfg, distances, evaluation):
    variants = decode(embedding, data["probability"], cfg, distances)
    return {str(d): evaluate(labeled_groups(membership, data["semantic"]), oracle["truth"],
                             oracle["references"], data["semantic"], evaluation)["groups"]
            for d, membership in variants.items()}


def calibration_key(scores, epoch, distance):
    rows = [scores[part] for part in PARTS]
    macro_50 = np.mean([r["matched_50"] / r["reference"] for r in rows if r["reference"]])
    macro_75 = np.mean([r["matched_75"] / r["reference"] for r in rows if r["reference"]])
    return [float(macro_50), float(macro_75), -sum(r["merged"] for r in rows), -epoch, -distance]


def train(release, out):
    cfg = read_json(PROTOCOL)
    evaluation = read_json(V8_PROTOCOL)
    cal = cfg["calibration"][0]
    cal_inputs, cal_data = scene_inputs(out, cal, cfg)
    oracle = load_scene(release, cal, targets=True)
    frozen_arms = {}
    for arm, include_provisional in (("M1", True), ("M1-v81", False)):
        dataset = [fitting_scene(release, out, sid, cfg, include_provisional) for sid in cfg["fitting"]]
        model, optimizer = optimizer_for(cfg)
        rng = np.random.default_rng(cfg["seed"])
        path = out / "checkpoints" / arm
        path.mkdir(parents=True, exist_ok=True)
        history, options = [], []
        started = perf_counter()
        for epoch in range(1, cfg["epochs"] + 1):
            model.train()
            history.append(optimize(model, optimizer, dataset, rng.permutation(len(dataset)), cfg, True))
            if epoch not in cfg["checkpoint_epochs"]:
                continue
            model.eval()
            checkpoint = path / f"epoch-{epoch:03d}.pt"
            torch.save(model.state_dict(), checkpoint)
            if include_provisional:
                distances = cfg["decoder_link_distance"]
            elif epoch == frozen_arms["M1"]["epoch"]:
                distances = [frozen_arms["M1"]["distance"]]
            else:
                continue
            with torch.inference_mode():
                embedding = model(*cal_inputs).numpy()
            scored = calibration_scores(embedding, cal_data, oracle, cfg, distances, evaluation)
            for d, score in scored.items():
                options.append({"epoch": epoch, "distance": float(d), "path": str(checkpoint),
                                "rank": calibration_key(score, epoch, float(d)), "calibration": score})
            print(arm, epoch, [(k, [v[p]["matched_50"] for p in PARTS]) for k, v in scored.items()], flush=True)
        selected = max(options, key=lambda r: r["rank"])
        selected["sha256"] = file_sha256(Path(selected["path"]))
        frozen_arms[arm] = selected
        receipt(path / "history.json", {"loss_terms": ["total", "pull", "push", "reg", "hard"],
                "history": history, "evaluations": options, "selected": selected, "elapsed_seconds": perf_counter() - started,
                "provisional_v82_in_training": include_provisional})
    geometry = cal_inputs[0].numpy()
    variants = calibration_scores(geometry, cal_data, oracle, cfg, cfg["decoder_link_distance"], evaluation)
    d = max(variants, key=lambda k: calibration_key(variants[k], 0, float(k)))
    frozen_arms["XYZ"] = {"distance": float(d), "calibration": variants[d]}
    receipt(out / "selection.json", {"selected": "M1", "arms": frozen_arms, "protocol_sha256": file_sha256(PROTOCOL),
            "dataset_sha256": file_sha256(release / "dataset.json"), "calibration_case": cal,
            "comparison_criterion": cfg["selection"], "held_references_loaded": False})
    print("FROZEN", {k: (v.get("epoch"), v["distance"]) for k, v in frozen_arms.items()}, flush=True)


def predict(release, out):
    cfg = read_json(PROTOCOL)
    selection = sealed(out / "selection.json")
    check(PROTOCOL, selection["protocol_sha256"])
    check(release / "dataset.json", selection["dataset_sha256"])
    all_sessions = sum((cfg[k] for k in ("fitting", "calibration", "validation", "retrospective")), [])
    if set(all_sessions) != set(sealed(release / "actor_manifest.json")["sessions"]):
        raise ValueError("Inference sessions differ from the authorized partition")
    seals = {}
    for arm, settings in selection["arms"].items():
        model = None
        if "path" in settings:
            path = Path(settings["path"])
            check(path, settings["sha256"])
            model = PartEmbedding(cfg["embedding_dimension"])
            model.load_state_dict(torch.load(path, weights_only=True))
            model.eval()
        seals[arm] = {}
        for sid in all_sessions:
            inputs, data = scene_inputs(out, sid, cfg)
            with torch.inference_mode():
                embedding = (model(*inputs) if model is not None else inputs[0]).numpy()
            distance = settings["distance"]
            membership = decode(embedding, data["probability"], cfg, [distance])[distance]
            p = out / "predictions" / arm / f"{sid}.npz"
            seals[arm][sid] = emit(p, **data, embedding=embedding, membership=membership)
            print(arm, sid, len(data["vertex_index"]), int((membership >= 0).sum()), flush=True)
    receipt(out / "freeze.json", {"dataset_sha256": selection["dataset_sha256"], "selected": selection["selected"],
            "selection_sha256": file_sha256(out / "selection.json"), "predictions": seals})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("sanity", "train", "predict"))
    parser.add_argument("release", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.phase == "sanity":
        sanity(args.release, args.out, read_json(PROTOCOL))
    elif args.phase == "train":
        if not (args.out / "sanity.sha256").is_file():
            raise ValueError("Run and seal the controlled fitting check first")
        train(args.release, args.out)
    else:
        predict(args.release, args.out)
