"""Run the pin-verified A2 Cavalcanti evaluator after V4 selection is sealed."""

import argparse
from pathlib import Path

import torch

from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_model_a_v2 import WideSurfaceUNet
from workflows.multi_anatomy.stage1_model_a_v3 import configuration
from replay import load_direct
from score import checkpoint

PREVIOUS_CODE = "89e51140c52beaf29c452b6d3fad0430a68b10d8885d76c9961d9ff96fa8ebcd"


def evaluation_module(path, external):
    check(path, PREVIOUS_CODE)
    legacy = load_direct("_v3_cavalcanti_locked", path)
    evaluator, tracker, summary = legacy.import_frozen_evaluator(external)
    assert evaluator.TOLERANCES == [.5, 1., 2.] and evaluator.CONFIG["threshold"] == .45
    evaluator.TOLERANCES = [.5, 1., 2., 3., 5.]
    summary.TOLERANCES = evaluator.TOLERANCES
    summary.COUNT_KEYS += [f"{direction}_hits_{mm:g}mm" for mm in (3., 5.)
                           for direction in ("prediction", "reference")]
    summary.METRICS += [f"{metric}_{mm:g}mm" for metric in ("precision", "recall", "f1") for mm in (3., 5.)]
    return legacy, evaluator, tracker, summary


def run(root, prior, out, previous_code, external, data, shard):
    choice = sealed(out/"selection.json")
    arms = ("HISTORICAL", "V3_CONTROL", "A", "B", "C", "D")
    if choice["expanded_arm"]:
        arms += ("FULL",)
    legacy, evaluator, tracker, _ = evaluation_module(previous_code, external)
    from functools import lru_cache

    roster = [r for r in evaluator.manifest().values() if r["partition"] == "heldout"]
    assert len(roster) == 16 and len({r["subject_id"] for r in roster}) == 8
    evaluator.DATA = tracker.DATA = data
    evaluator.verify = tracker.verify = lru_cache(maxsize=64)(evaluator.verify)
    evaluator.digest = tracker.digest = lru_cache(maxsize=64)(evaluator.digest)
    cfg = configuration()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    models, hashes = {}, {}
    for arm in arms:
        file, hashes[arm] = checkpoint(root, prior, out, arm)
        model = WideSurfaceUNet().cuda().eval()
        model.load_state_dict(torch.load(file, map_location="cuda", weights_only=True))
        models[arm] = model
    target = out/"cavalcanti_exploratory"
    bases = {arm: target/arm for arm in arms}
    for base in bases.values():
        path = base/"visualizations"
        path.mkdir(parents=True, exist_ok=True)
        plotly = path/"plotly-2.35.2.min.js"
        if not plotly.exists():
            plotly.symlink_to(external/"visualizations/plotly-2.35.2.min.js")
    assert 0 <= shard < 2
    scored = [legacy.score_scan(row, models, cfg, evaluator, tracker, bases, external, target, hashes)
              for row in roster[shard::2]]
    receipt(target/f"shard-{shard}.json", {"scope": "previously inspected real data, no selection",
            "checkpoint_hashes": hashes, "selection_sha256": file_sha256(out/"selection.json"),
            "threshold": .45, "scans": scored})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "out", "previous_code", "external", "data"):
        parser.add_argument(name, type=Path)
    parser.add_argument("shard", type=int)
    args = parser.parse_args()
    run(**vars(args))
