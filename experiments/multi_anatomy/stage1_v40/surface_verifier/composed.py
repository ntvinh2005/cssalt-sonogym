"""Evaluate a fixed A3 detector composed with the cross-fit B2.3 verifier."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from fit_verifier import (Data, THRESHOLDS, Verifier, decode_validation_index, dump, infer,
                          metric, protocol_group, scan_curves, summary, write_csv)
from prepare import candidates, evaluation_module, feature_pack
from workflows.multi_anatomy.stage1_model_a_v2 import WideSurfaceUNet


class CandidateView(Data):
    def __init__(self, images, candidate, device):
        self.images = torch.as_tensor(images, device=device)
        coords = np.column_stack((candidate["frame"], candidate["row"], candidate["col"]))
        self.coordinates = torch.as_tensor(coords, dtype=torch.int32, device=device)
        self.features = torch.as_tensor(candidate["features"], device=device)
        self.device = device
        grid = torch.arange(-10, 11, device=device)
        self.offset = torch.stack((grid, 2*grid))


def actor(detector, verifier, images, raster, threshold, device):
    probabilities, batch_decoded = [], []
    valid = torch.from_numpy(raster.valid).to(device)
    with torch.inference_mode():
        for i in range(0, len(images), 32):
            x = torch.as_tensor(images[i:i+32, None], dtype=torch.float32, device=device)
            raw = detector(x)
            raw[:, :-1] = raw[:, :-1].masked_fill(~valid, -1e4)
            p = raw.softmax(1)
            decoded = candidates(p, valid, raster.scale, 2)
            cols = np.arange(raster.valid.shape[1])
            admitted = ((decoded["op_confidence"] >= threshold) &
                        (decoded["op_confidence"] > decoded["none"]) &
                        raster.valid[decoded["op_row"], cols])
            decoded["operational"] = np.where(admitted, decoded["op_row"], -1)
            batch_decoded.append(decoded)
            probabilities.append(p.to(torch.float16).cpu().numpy())
    decoded = {k: np.concatenate([chunk[k] for chunk in batch_decoded]) for k in batch_decoded[0]}
    # This generation path deliberately supplies no marked-return labels.
    unknown = [np.empty((0, 2), dtype=np.float32)] * len(images)
    candidate = feature_pack(np.concatenate(probabilities), decoded, raster, unknown, "A")
    view = CandidateView(images, candidate, device)
    values = infer(verifier, view, np.arange(len(candidate["frame"])), 2048)
    return candidate, values


def run(args):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    _, evaluator, _, _ = evaluation_module(
        args.v4/"experiments/multi_anatomy/stage1_model_a_v4/vendor/cavalcanti_v3.py", args.external)
    evaluator.DATA = args.data
    cache = args.verifier/"cache"
    manifest = json.loads((cache/"manifest.json").read_text())
    # Preserve the preplanned full-tuning result when reporting a secondary composition.
    tag = "composition" if args.method == "finetune" else f"composition_{args.method}"
    output = args.verifier/tag
    output.mkdir(exist_ok=True)
    results = []
    missing = []
    start = monotonic()
    for i, fold in enumerate(manifest["folds"]):
        detector_fit = args.adaptation/"fits"/args.method/f"fold_{i:02d}"
        verifier_fit = args.verifier/"loso"/f"fold_{i:02d}"/"fusion"
        if not (detector_fit/"complete.json").exists() or not (verifier_fit/"fit_receipt.json").exists():
            missing.append(i)
            continue
        det_receipt = json.loads((detector_fit/"complete.json").read_text())
        verify_receipt = json.loads((verifier_fit/"fit_receipt.json").read_text())
        for artifact, key in ((det_receipt, "train"), (verify_receipt, "training")):
            for name in ("validation", "test"):
                if artifact["fold"][name] != fold[name]:
                    raise ValueError("Outer or inner split mismatch between the detector and verifier")
            if set(artifact["fold"][key]) != set(fold["training"]):
                raise ValueError("The model fit cohort changed")
        detector = WideSurfaceUNet().to(args.device).eval()
        detector.load_state_dict(torch.load(detector_fit/"best.pt", map_location=args.device, weights_only=True))
        verifier = Verifier("fusion").to(args.device).eval()
        verifier.load_state_dict(torch.load(verifier_fit/"checkpoint.pt", map_location=args.device, weights_only=True))
        totals = defaultdict(lambda: np.zeros((len(THRESHOLDS), 6)))
        for scan in manifest["scans"]:
            subject = scan["subject"]
            if subject not in (fold["test"], fold["validation"]):
                continue
            raster = evaluator.Raster(scan["modality"])
            with np.load(cache/scan["scan"]/"observations.npz") as stored:
                candidate, score = actor(detector, verifier, stored["images"], raster, det_receipt["threshold"], args.device)
                counts = scan_curves(stored, candidate, {"operational": None, "composition": score})
            for name, value in counts.items():
                totals[subject, "all", name] += value
                totals[subject, protocol_group(scan), name] += value
        gate = decode_validation_index(metric(totals[fold["validation"], "all", "composition"]))
        for (subject, protocol, mode), values in totals.items():
            if subject != fold["test"]:
                continue
            at = gate if mode == "composition" else np.searchsorted(THRESHOLDS, .45)
            p, r, f, fp, n, refs, fp_frame = metric(values)[at]
            results.append(dict(subject=subject, protocol=protocol, mode=mode,
                                threshold=float(THRESHOLDS[gate]) if mode == "composition" else det_receipt["threshold"],
                                precision=float(p), recall=float(r), f1=float(f), unmatched_per_cm2=float(fp),
                                predicted_points=float(n), reference_points=float(refs), unmatched_per_frame=float(fp_frame),
                                A_checkpoint_sha256=det_receipt["checkpoint_sha256"],
                                B_checkpoint_sha256=verify_receipt["checkpoint_sha256"]))
        print("composed fold", i, flush=True)
    if not results:
        raise ValueError("No matching completed A3 and B2.3 outer folds")
    write_csv(output/"subject_metrics_private.csv", results)
    summary(results, output, 4043)
    dump(output/"composition_receipt.json", {"A_method": args.method, "B_method": "fusion",
                                             "omitted_folds": missing, "seconds": monotonic()-start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("v4", "external", "data", "verifier", "adaptation"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--method", default="finetune")
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())
