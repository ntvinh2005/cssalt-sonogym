"""Audit frozen checkpoint fit, calibration, retention and masked target loss."""

from collections import Counter, defaultdict
from math import ceil

import nibabel as nib
import numpy as np
import torch
from torch.nn import functional as F

from two_stage_navigation.contracts import ultrasound_sha256
from workflows.mbb_direct_sonographic.prepare import read_json, verify, write_json
from workflows.mbb_target_training.data import label_record
from workflows.mbb_target_training.metrics import average_precision, operating_point, two_dimensional_error
from workflows.mbb_target_training.models import TargetUNet, masked_target_loss, normalize, regions
from workflows.mbb_target_training.evaluate import read_ledger
from workflows.mbb_target_training.prospective import patient_to_base
from .failure_data import (ARMS, CONFIG, arguments, core_distance, input_protocol, load_records,
                           model_path, npz, references)


def stack(rows, records):
    return {k: np.stack([records[r["frame_sha256"]][k] for r in rows])
            for k in ("images", "heat", "valid", "echo", "kind")}


def score(pred, data, threshold, error=None):
    kind = data["kind"]
    pos = np.isin(kind, [2, 3])
    supervised = kind <= 3
    if error is None:
        error = two_dimensional_error(pred, data)
    confidence = pred["score"]
    spatial = np.where(pred["extent_mm"] <= 6, confidence, -1.0)
    result = {"frames": len(kind), "ap": average_precision(confidence[supervised], pos[supervised]),
              "detection": operating_point(confidence, kind, error, threshold),
              "with_extent": operating_point(spatial, kind, error, threshold)}
    result["unrestricted_top1"] = {f"within_{mm}_count": int((pos & (error <= mm)).sum()) for mm in (2, 5)}
    return result


@torch.inference_mode()
def predict(model, data, batch_size):
    logits = torch.cat([model(batch.contiguous(memory_format=torch.channels_last))[0]
                        for batch in normalize(data["images"]).split(batch_size)])
    return logits, regions(logits.sigmoid().numpy())


def sample_draws(rows, data, history, epoch, config, original):
    kind = data["kind"]
    if original:
        blocks = [np.isin(kind, [2, 3]), kind <= 1, kind >= 4]
        p = sum(weight * group / group.sum() for weight, group in zip([.45, .45, .10], blocks))
    else:
        cells = [(r["anatomy"], bool(c in (2, 3))) for r, c in zip(rows, kind)]
        frequency = Counter(cells)
        p = np.array([1. / (len(frequency) * frequency[cell]) for cell in cells])
    rng = np.random.default_rng(config["seed"])
    keys = [f"{r['anatomy']}/{r['visibility']}" for r in rows]
    complete = Counter()
    selected = Counter()
    batches = []
    for entry in history:
        draw = rng.choice(len(rows), len(rows), replace=True, p=p)
        complete.update(keys[i] for i in draw)
        if entry["epoch"] <= epoch:
            selected.update(keys[i] for i in draw)
        if entry["epoch"] == epoch:
            batches = np.array_split(draw, ceil(len(draw) / config["batch_size"]))
    weights = defaultdict(float)
    for k, w in zip(keys, p):
        weights[k] += float(w)
    return {"through_selected_epoch": dict(selected), "all_epochs": dict(complete),
            "expected_fraction_by_patient_visibility": dict(weights),
            "optimizer_steps_at_selection": epoch * ceil(len(rows) / config["batch_size"]),
            "optimizer_steps_completed": len(history) * ceil(len(rows) / config["batch_size"])}, batches


def loss_audit(logits, rows, data, records, batches, hard_count):
    heat = torch.from_numpy(data["heat"]).float()
    valid = torch.from_numpy(data["valid"]).bool()
    target = heat > 0
    l4 = torch.from_numpy(np.stack([records[r["frame_sha256"]].get("l4", np.zeros_like(data["valid"][0]))
                                   for r in rows]))
    patients = defaultdict(Counter)
    for i, row in enumerate(rows):
        item = patients[row["anatomy"]]
        item["frames"] += 1
        item["valid_positive_pixels"] += int((target[i] & valid[i]).sum())
        item["valid_background_pixels"] += int((~target[i] & valid[i]).sum())
        item["excluded_pixels"] += int((~valid[i]).sum())
        item["excluded_uncertainty_pixels"] += int((~valid[i] & records[row["frame_sha256"]]["uncertainty"]).sum())
        item["l4_pixels"] += int(l4[i].sum())
        item["l4_valid_background_pixels"] += int((l4[i] & valid[i] & ~target[i]).sum())
        item["l4_excluded_pixels"] += int((l4[i] & ~valid[i]).sum())
        item["l4_uncertainty_excluded_pixels"] += int(
            (l4[i] & ~valid[i] & records[row["frame_sha256"]]["uncertainty"]).sum())
        item["frames_with_l4_correspondence"] += int("l4" in records[row["frame_sha256"]])
    totals = []
    for idx in batches:
        batch = logits[idx].float()
        y, v, l = heat[idx], valid[idx], l4[idx]
        pixel = F.binary_cross_entropy_with_logits(batch, y, reduction="none")
        p, b = (y > 0) & v, (y == 0) & v
        hard_values, indices = torch.topk((pixel * b).flatten(1), hard_count, dim=1)
        h = torch.zeros_like(b.flatten(1)).scatter_(1, indices, hard_values > 0).view_as(b)
        wp = p / p.sum().clamp(min=1)
        wb = .3 * b / b.sum().clamp(min=1)
        wh = .7 * h / h.sum().clamp(min=1)
        terms = torch.stack([(pixel * w).sum((1, 2)) for w in (wp, wb, wh)], dim=1)
        exact = masked_target_loss(batch, y, v, hard_count)
        if not torch.isclose(terms.sum(), exact, atol=1e-6):
            raise ValueError("Loss decomposition diverges from sealed implementation")
        totals.append(float(exact))
        grad = (batch.sigmoid() - y).abs() * (wp + wb + wh)
        for j, i in enumerate(idx):
            item = patients[rows[i]["anatomy"]]
            item["evaluated_draws"] += 1
            for k, v in zip(("positive_loss_sum", "full_background_loss_sum_weighted", "hard_loss_sum_weighted"),
                            terms[j].tolist()):
                item[k] += v
            item["l4_hard_selected_pixel_draws"] += int((l[j] & h[j]).sum())
            item["l4_valid_pixel_draws"] += int((l[j] & b[j]).sum())
            item["l4_p_above_0_49_pixel_draws"] += int((l[j] & (batch[j].sigmoid() >= .49)).sum())
            item["l4_p_above_0_49_valid_pixel_draws"] += int((l[j] & b[j] & (batch[j].sigmoid() >= .49)).sum())
            item["l4_p_above_0_49_hard_selected_pixel_draws"] += int((l[j] & h[j] & (batch[j].sigmoid() >= .49)).sum())
            item["l4_gradient_abs_sum"] += float(grad[j][l[j]].sum())
    return {"mean_batch_loss": float(np.mean(totals)), "batches": len(totals),
            "patient_terms_and_pixels": dict(patients)}


def l4_confusion(rows, records, pred, cutoff):
    result = Counter()
    for row, rc, score_value, extent in zip(rows, pred["rc"], pred["score"], pred["extent_mm"]):
        record = records[row["frame_sha256"]]
        if "l4" not in record:
            continue
        positive = record["kind"] in (2, 3)
        group = "positive" if positive else "negative" if record["kind"] <= 1 else "diagnostic"
        result[group + "_frames"] += 1
        l4 = np.argwhere(record["l4"])
        if not len(l4):
            continue
        first = np.argwhere(record["first_bone"] & ~record["l4"])
        distance = float(.5 * np.linalg.norm(l4 - rc, axis=1).min())
        other = float(.5 * np.linalg.norm(first - rc, axis=1).min()) if len(first) else np.inf
        if distance <= 1 and not (other <= 1 and other - distance <= .25):
            result[group + "_clear_L4_top1"] += 1
            if score_value >= cutoff and extent <= 6:
                result[group + "_clear_L4_accepted"] += 1
    return dict(result)


def main():
    args = arguments(__doc__)
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    fit, calibration, _, integrity = input_protocol(args)
    orig_split = read_json(args.original / "split/split.json")
    calibrate_by_hash = {r["frame_sha256"]: r for r in calibration}
    original_cal = [calibrate_by_hash[r["frame_sha256"]] for r in orig_split["partitions"]["validation"]]
    record = load_records([*calibration, *(r for rows in fit.values() for r in rows)])
    prospective = args.original / "evaluation_verified/prospective_labels"
    manifest = read_json(prospective / "manifest.json")
    verify(prospective / "labels.npz", manifest["labels_sha256"])
    arrays = npz(prospective / "labels.npz")
    retention = []
    affine = None
    native = {}
    if args.historical_label_volume is not None:
        verify(args.historical_label_volume, fit["M1"][0]["processed_segmentation_sha256"])
        affine = nib.load(args.historical_label_volume).affine
        capture = (args.original / "evaluation_verified" / manifest["capture_path"]).resolve()
        ledger = read_ledger(capture / "privileged/full_pose_replay.jsonl")
        native = {r["acquisition_id"]: r for r in ledger}
    for i, row in enumerate(manifest["frames"]):
        r = {**row, "anatomy": "s0010"}
        entry = label_record(r, arrays, i, require_semantic=False)
        entry["first_bone"] = arrays["first_bone_mask"][i]
        entry["l4"] = (arrays["raw_simulator_labels"][i] == 28) & entry["first_bone"]
        if affine is not None:
            source = native[r["acquisition_id"]]
            if source["frame_sha256"] != r["frame_sha256"]:
                raise ValueError("Historical private geometry frame mismatch")
            rotation, offset = patient_to_base(r, source)
            grid = nib.affines.apply_affine(affine, ((entry["grid_frame"] - offset) @ rotation) / 1.5)
            entry["ras_grid"] = np.stack([grid[0], grid[2] - grid[0], grid[1] - grid[0]])
        record[r["frame_sha256"]] = entry
        retention.append(r)
    del arrays
    info = read_json(args.original / "evaluation_verified/prospective/prediction_seal.json")
    archived = args.original / "evaluation_verified/prospective/M1_original.npz"
    verify(archived, info["predictions"][archived.name])
    if info["frame_sha256"] != [r["frame_sha256"] for r in retention]:
        raise ValueError("Retention frames disagree with prediction seal")
    for part, rows in (("train", fit["M1"]), ("validation", original_cal)):
        path = args.original / "split" / (part + ".npz")
        verify(path, orig_split["array_sha256"][part])
        if [ultrasound_sha256(im) for im in npz(path, ("images",))["images"]] != [
            r["frame_sha256"] for r in rows
        ]:
            raise ValueError("Original binary split order disagrees")
    trees = references(args, [r for rows in fit.values() for r in rows if r["anatomy"] != "s0010"]
                       + ([fit["M1"][0]] if affine is not None else []))
    config = read_json(CONFIG)["training"]
    out = {"metric": "Fit/calibration/retention 2D nearest qualified echo distance, 3D fit for anatomies with archived RAS basis",
           "config": config, "precision": "Frozen CPU inference, float32. Logit gradients only, no weights updated.",
           "optimizer": "AdamW; backbone and target head updated in historical fits; anatomical segmentation head frozen.",
           "amplitude_and_loss": "Frozen normalized B-mode and original BCE with weights 1 / 0.7 / 0.3 for target / hard / full background. No data augmentation.",
           "arms": {}}
    supervision = {"normalization": "Valid positive and background pixel sums per batch; top 24 valid hard background pixels per frame, pooled across batch. Post-fit loss uses selected-epoch sampled draws.",
                   "arms": {}}
    for arm in ARMS:
        path = model_path(args, arm)
        bundle = torch.load(path, weights_only=True, map_location="cpu")
        selected = integrity[arm]
        threshold = bundle["threshold"]
        if threshold != selected["threshold"] or bundle["epoch"] != selected["epoch"]:
            raise ValueError("Bundle and selection receipt disagree")
        model = TargetUNet(args.t4, False).eval().to(memory_format=torch.channels_last)
        model.load_state_dict(bundle["state"])
        model.requires_grad_(False)
        history = read_json(path.with_name("M1_history.json"))
        rows = fit[arm]
        train = stack(rows, record)
        sampling, batches = sample_draws(rows, train, history, bundle["epoch"], config, arm == "M1")
        head = {"selected_epoch": bundle["epoch"], "threshold": threshold, "sampling": sampling,
                "history": history, "fit_by_patient": {}}
        for name, group in (("fit", rows), ("calibration", original_cal if arm == "M1" else calibration),
                            ("retention_prospective_39", retention)):
            data = train if name == "fit" else stack(group, record)
            logits, pred = predict(model, data, config["batch_size"])
            head[name] = score(pred, data, threshold)
            head[name]["clear_L4_first_interface"] = l4_confusion(group, record, pred, threshold)
            if name == "retention_prospective_39" and affine is not None:
                error = np.array([core_distance(r, record[r["frame_sha256"]], rc, trees)
                                  for r, rc in zip(group, pred["rc"])])
                head[name]["3d_core"] = score(pred, data, threshold, error)
                head[name]["3d_core_original_M1_operating_point"] = score(
                    pred, data, integrity["M1"]["threshold"], error)["with_extent"]
            head[name]["original_M1_operating_point"] = score(pred, data, integrity["M1"]["threshold"])["with_extent"]
            head[name]["sealed_eval_style_loss"] = loss_audit(
                logits, group, data, record, np.array_split(np.arange(len(group)),
                                                            ceil(len(group) / config["batch_size"])), 24
            )["mean_batch_loss"]
            if name == "fit":
                supervision["arms"][arm] = loss_audit(logits, group, data, record, batches, 24)
                for case in sorted({r["anatomy"] for r in group}):
                    ids = [i for i, r in enumerate(group) if r["anatomy"] == case]
                    dd, pp = ({k: v[ids] for k, v in d.items()} for d in (data, pred))
                    result = score(pp, dd, threshold)
                    if case != "s0010":
                        error3 = np.array([core_distance(group[i], record[group[i]["frame_sha256"]], pred["rc"][i], trees)
                                           for i in ids])
                        result["3d_core"] = score(pp, dd, threshold, error3)
                    head["fit_by_patient"][case] = result
            if name in ("calibration", "retention_prospective_39"):
                pathref = (path.with_name("M1_validation_predictions.npz") if name == "calibration"
                           else archived if arm == "M1" else None)
                if pathref is not None:
                    previous = npz(pathref, ("rc", "score", "extent_mm"))
                    head[name]["archived_prediction_metrics"] = score(previous, data, threshold)
                    head[name]["archived_numerical_delta"] = {
                        k: float(np.max(np.abs(pred[k] - previous[k]))) for k in previous}
        out["arms"][arm] = head
        write_json(args.output / "training_fit_audit.json", out)
        write_json(args.output / "fit_supervision.json", supervision)
        print(arm, head["fit"]["with_extent"], flush=True)


if __name__ == "__main__":
    main()
