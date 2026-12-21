"""Produce B1.4 nested candidates from fixed-epoch fits blind to both source and test."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.multi_anatomy.stage1_v39.structure.archives import digest, verified
from experiments.multi_anatomy.stage1_v40.global_vertebra.cache import write
from .cache import CHANNELS
from .evaluate import decode, fit_prior
from .model import VolumetricInstances
from .train import MAX_EPOCHS, LR, SEED, WD, check_gradients, load_actor, load_label, loss_on_scene, predict

FIXED_EPOCHS = 30
ARCHITECTURE = "unet3d"


def run(cache, output, chosen_fold):
    manifest = json.loads((cache / "actor_manifest.json").read_text())
    verified(cache / "folds.json", manifest["folds_sha256"])
    labels = json.loads((cache / "supervision_manifest.json").read_text())
    verified(cache / "actor_manifest.json", labels["actor_manifest_sha256"])
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("Nested fitting requires the allocated L4")
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    for fold in json.loads((cache / "folds.json").read_text()):
        if fold["fold"] != chosen_fold:
            continue
        start = time.perf_counter()
        result = output / f"fold-{fold['fold']}"
        result.mkdir(parents=True, exist_ok=True)
        checkpoint = result / "fixed_epoch.pt"
        if checkpoint.exists():
            raise FileExistsError(f"Use a distinct nested fit directory: {result}")
        seen, source, outer = (set(fold[key]) for key in ("fit", "validation", "test"))
        if seen & source or seen & outer or source & outer or len(seen | source | outer) != 44:
            raise ValueError("Nested anatomy exclusions failed")
        seed = SEED + fold["fold"]
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        model = VolumetricInstances(ARCHITECTURE, len(CHANNELS)).to(device)
        train = {}
        for case in fold["fit"]:
            actor = load_actor(cache, case, manifest["cases"])
            train[case] = actor, load_label(cache, case, labels["cases"], actor)
        smoke = check_gradients(model, train, fold, device, seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=3e-5)
        curves = []
        updates = 0
        for epoch in range(1, FIXED_EPOCHS + 1):
            model.train()
            losses = []
            for case in rng.permutation(fold["fit"]):
                optimizer.zero_grad(set_to_none=True)
                objective, components = loss_on_scene(model, *train[case], device, rng, True)
                if not torch.isfinite(objective):
                    raise ValueError("Nonfinite fixed-epoch objective")
                objective.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
                updates += 1
                losses.append([float(objective.detach()), *components])
            row = {"epoch": epoch, "optimizer_updates": updates, "lr": optimizer.param_groups[0]["lr"],
                   "fit_masked_losses": np.mean(losses, axis=0).tolist()}
            curves.append(row)
            write(result / "curves.json", curves)
            print("nested", fold["fold"], epoch, updates, round(row["fit_masked_losses"][0], 5), flush=True)
            scheduler.step()
        # Freeze this one prespecified checkpoint before opening any source/test imaging.
        torch.save({"state_dict": model.state_dict(), "fold": fold["fold"], "epoch": FIXED_EPOCHS,
                    "seed": seed, "updates": updates}, checkpoint)
        checkpoint_hash = digest(checkpoint)
        del train
        prior = fit_prior(cache, fold["fit"])
        receipts = {}
        model.eval()
        for partition in ("validation", "test"):
            base = result / partition
            base.mkdir(exist_ok=True)
            receipts[partition] = {}
            for case in fold[partition]:
                actor = load_actor(cache, case, manifest["cases"])
                pred = predict(model, actor, device)
                decoded = decode(actor, pred, prior)
                path = base / f"{case}.npz"
                np.savez_compressed(
                    path, candidate_levels=decoded["level"], vertex=actor["vertex"], instance=decoded["instance"],
                    centers_mm=decoded["centers_mm"], absolute_levels=decoded["absolute_levels"],
                    foreground=pred["foreground"], boundary=pred["boundary"],
                    admitted_affinities=decoded["kept_edge_count"], anchor_valid=decoded["anchor_valid"],
                )
                receipts[partition][case] = {"candidate_sha256": digest(path),
                                             "actor_sha256": manifest["cases"][case]["actor_sha256"]}
        write(result / "receipt.json", {"architecture": ARCHITECTURE, "fold": fold, "fixed_epoch": FIXED_EPOCHS,
              "initial_seed": seed, "source_and_test_labels_read": False, "checkpoint_selection_reads": 0,
              "checkpoint_sha256": checkpoint_hash, "successful_updates": updates,
              "lr": LR, "weight_decay": WD, "cosine_horizon": MAX_EPOCHS, "geometry_prior": prior,
              "source_hashes": {name: digest(Path(__file__).with_name(name)) for name in
                                ("train.py", "model.py", "evaluate.py", "nested.py")},
              "smoke": smoke, "candidate_files": receipts, "seconds": time.perf_counter() - start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    args = parser.parse_args()
    run(args.cache, args.out, args.fold)
