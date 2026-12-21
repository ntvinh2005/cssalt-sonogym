"""Test measured sacral hard negatives on the matched single-view architecture."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve1d
import torch

from experiments.multi_anatomy.stage1_v39.structure.archives import arrays, digest
from .model import GlobalModel
from .train import decode, fit_fold, match, read_actor, target


def hard_negatives(axis, spacing, observed, labels):
    """Qualify only x-bins with sampled Sacrum support and no visible lumbar conflict."""
    x = labels["reference_xyz"][:, 0]
    scaled = np.rint((x-axis[0])/spacing).astype(int)
    inside = (scaled >= 0) & (scaled < len(axis)) & (labels["fixed_index"] >= 0)
    known_sacrum = inside & (labels["part"] == 3)
    known_lumbar = inside & (labels["part"] < 3)
    sacral_count = np.bincount(scaled[known_sacrum], minlength=len(axis))
    lumbar_count = np.bincount(scaled[known_lumbar], minlength=len(axis))
    nearby_sacrum = convolve1d(sacral_count, np.ones(3, dtype=int), mode="constant")
    nearby_lumbar = convolve1d(lumbar_count, np.ones(9, dtype=int), mode="constant")
    available = labels["centers_mm"]
    qualified = available[np.isfinite(available)]
    if not len(qualified):
        return np.zeros(len(axis), bool)
    return observed & (nearby_sacrum >= 5) & (nearby_lumbar == 0) & (axis >= np.max(qualified)+10.)


def diagnose_validation(fold, bank, baseline, device, negatives):
    ckpt = torch.load(baseline / f"fold-{fold['fold']}.pt", map_location=device, weights_only=True)
    if ckpt["fold"] != fold or ckpt["views"] != 1:
        raise ValueError("Reference checkpoint is not the matched C2 fold")
    model = GlobalModel(1).to(device)
    model.load_state_dict(ckpt["state"])
    model.eval()
    output = []
    with torch.no_grad():
        for case in fold["validation"]:
            x, axis, spacing, observed, refs, _, _ = bank[case]
            predictions = model(torch.from_numpy(x[None]).to(device)).sigmoid().cpu().numpy()[0]
            centers, _, bounds, _ = decode(predictions, axis, spacing, observed, ckpt["thresholds"])
            negative = negatives[case]
            i = np.rint((centers-axis[0])/spacing).astype(int)
            errors, emitted, qualified = match(centers, refs[0], 8.)
            output.append({"case": case, "negative_positions": int(negative.sum()), "predicted": emitted,
                           "qualified": qualified, "matched": len(errors),
                           "center_peaks_in_qualified_sacrum": int(negative[i].sum())})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "baseline", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=6)
    args = parser.parse_args()
    args.views = 1
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if not torch.cuda.is_available():
        raise RuntimeError("C2R requires the scheduled CUDA device")
    device = torch.device("cuda")
    (args.output / "held").mkdir(parents=True, exist_ok=True)
    folds = json.loads((args.cache / "folds.json").read_text())
    shas = {key: digest(args.cache / key) for key in ("folds.json", "actor_manifest.json", "supervision_manifest.json")}
    for fold in folds:
        bank, negatives = {}, {}
        for case in fold["fit"] + fold["validation"]:
            x, axis, spacing, observed = read_actor(args.cache, case, 1)
            labels = arrays(args.cache / "supervision" / f"{case}.npz")
            refs = (labels["centers_mm"], labels["boundary_mm"])
            values, eligible = target(axis, observed, *refs, labels["foreground"])
            hard = hard_negatives(axis, spacing, observed, labels)
            # Inference and primary validation metric are untouched.
            if case in fold["fit"]:
                # Qualified sacrum is negative for anonymous lumbar centers and inter-lumbar boundaries.
                values[:2, hard] = 0.
                eligible[:2, hard] = True
            negatives[case] = hard
            bank[case] = x, axis, spacing, observed, refs, values, eligible
        validation = diagnose_validation(fold, bank, args.baseline, device, negatives)
        report = {"fold": fold["fold"], "baseline_validation": validation,
                  "fit_negative_positions": sum(int(negatives[c].sum()) for c in fold["fit"])}
        (args.output / f"fold-{fold['fold']}_hard_negatives.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"c2r fold={fold['fold']} baseline_validation_sacrum_peaks={sum(r['center_peaks_in_qualified_sacrum'] for r in validation)}", flush=True)
        result = fit_fold(fold, bank, args, device, shas)
        result["objective"] = "V40-C2 plus independently supported Sacrum hard negatives (fit only)"
        (args.output / f"fold-{fold['fold']}_receipt.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"completed C2R fold={fold['fold']} selected={result['epoch']}", flush=True)


if __name__ == "__main__":
    main()
