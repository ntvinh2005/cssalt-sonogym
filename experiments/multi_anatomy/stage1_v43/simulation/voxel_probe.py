"""Compare attention voxel sizes on a fitting-only tracked window."""

import argparse
import json
from pathlib import Path

import torch

from experiments.multi_anatomy.stage1_v39.structure.archives import verified
from ..hybrid.losses import simulation_losses
from ..hybrid.model import SonoFormer, readout
from ..simulation_data.bank import Bank


@torch.inference_mode()
def run(args):
    cfg = json.loads(args.protocol.read_text())
    bank = Bank(args.historical, args.folds, args.data)
    record = json.loads(args.checkpoint.with_name("completed.json").read_text())
    verified(args.checkpoint, record["selected_sha256"])
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    fold = state["fold"]
    if set(state["fit_ids"]) != set(bank.roster(fold, "fit")):
        raise ValueError("Checkpoint fitting ancestry differs")
    case = bank.roster(fold,"fit")[0]
    count = cfg["simulation"]
    index = bank.context_indices(case, bank.frame_count(case)//2, count["local_frames"], count["overview_frames"])
    sample = bank.window(fold,case,index)
    image, origin, basis, lane, target, part, owner = [
        torch.as_tensor(sample[name]) for name in ("image","origin","basis","lane","target","part","owner")
    ]
    results = []
    for size in (cfg["model"]["voxel_mm"], cfg["model"]["training_only_voxel_comparison_mm"]):
        net = SonoFormer(state["arm"], width=state["width"], voxel_mm=size)
        net.load_state_dict(state["model"])
        net.eval()
        result = net(image,origin.float(),basis.float(),view_id=lane)
        row, mass, none = readout(result)
        accepted = (mass >= count["surface_threshold"]) & (mass > none)
        positive = (target >= 0) & (target < 200)
        qualified = target >= 0
        matched = positive & accepted & ((row-target).abs() <= 2)
        serialized = {key: float(value) for key,value in simulation_losses(result,target,part,owner).items()}
        results.append(dict(voxel_mm=size, qualified_accepted=int((qualified&accepted).sum()),
                            same_ray_match_within_1mm=int(matched.sum()), qualified_positive=int(positive.sum()),
                            losses=serialized))
    return dict(source_checkpoint_sha256=record["selected_sha256"], sweep_windows=1, frames=len(index),
                qualified_scope="same fitting-side tracked window, checkpoint held fixed",
                affects_selection=False, comparison=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("historical","folds","data","protocol","checkpoint","output"):
        p.add_argument("--"+name, type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    result = run(args)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
