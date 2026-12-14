"""Construct one anatomy-nested selector pilot from split-local upstream fits."""

import argparse
from pathlib import Path

import numpy as np
import torch

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v17_data import V3
from .stage1_landmark_v81_data import receipt
from .stage1_model_a_v2 import Sample
from .stage1_model_a_v3 import fit, inference


PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v33/protocol.json")
V17 = "stage1-model-b-v17-20261211"


def split_routes(split, groups, seed):
    if set(split["fit"]) | set(split["inner"]) != set(split["outer_fit"]):
        raise ValueError("Outer fitting partition differs from the original definition")
    roles = [set(split[r]) for r in ("fit", "inner", "held")]
    if tuple(map(len, roles)) != (17, 4, 7) or len(set.union(*roles)) != 28:
        raise ValueError("Expected disjoint original 17/4/7 roles")
    design = sorted(roles[0])
    rng = np.random.default_rng(seed)
    excluded = [sorted(x.tolist()) for x in np.array_split(rng.permutation(design), groups)]
    return {
        **{f"nested-{i}": {"fit": sorted(roles[0] - set(group)), "targets": group}
           for i, group in enumerate(excluded)},
        "outer": {"fit": design, "targets": sorted(roles[1] | roles[2])},
    }


def prepare(root, out):
    baseline = root / V17 / "plan.json"
    data = root / V3 / "dataset.json"
    source = sealed(baseline)
    cfg = read_json(PROTOCOL)
    split = source["splits"][cfg["outer_fold"]]
    plan = {"protocol": file_sha256(PROTOCOL), "source_split": file_sha256(baseline),
            "source_data": file_sha256(data), "fold": cfg["outer_fold"], "roles": split,
            "routes": split_routes(split, cfg["nested_groups"], cfg["seed"]),
            "upstream": {"model_a": "Scratch MA3 on original registered image and ray supervision",
                         "model_b": "Scratch J-Long on that route's measured geometry",
                         "model_c": cfg["model_c"]},
            "method_entry": "Split-compatible E0-family pilot; archived E0+S1 is a separate external comparator"}
    lock = out / "plan.json"
    if lock.exists():
        if sealed(lock) != plan:
            raise ValueError("Nested plan differs from the sealed split")
    else:
        receipt(lock, plan)
    return plan


class PublicImages:
    """Inference sees normalized frames and the independently registered poses."""

    def __init__(self, sample):
        self.images = sample.images
        keys = ("frame", "lane", "image_sha256", "origin", "basis")
        self.rays = {key: sample.rays[key] for key in keys}

    def batch(self, index):
        images = torch.from_numpy(np.asarray(self.images[index], dtype=np.float32))
        return images.cuda(), None


def model_a(root, out):
    torch.set_num_threads(1)
    plan = prepare(root, out)
    data = root / V3
    dataset = sealed(data / "dataset.json")
    check(data / "dataset.json", plan["source_data"])
    cfg = read_json(PROTOCOL)
    all_fit = set(plan["roles"]["fit"])
    samples = {sid: Sample(data, sid, dataset) for sid in sorted(all_fit)}
    for route_name, route in plan["routes"].items():
        path = out / route_name
        receipt(path / "plan.json", {"parent": file_sha256(out / "plan.json"), **route})
        splits = {"fit": route["fit"], "selection": [], "calibration": [],
                  "held": route["targets"], "transfer": None}
        trained = fit(root, path, dataset, {}, route_name, "A2", samples, splits,
                      schedule=cfg["model_a_epochs"], threshold=cfg["model_a_threshold"])
        inputs = {}
        for sid in sorted(set(route["fit"] + route["targets"])):
            sample = samples.get(sid)
            if sample is None:
                sample = Sample(data, sid, dataset)
            # Public pose/hash fields only. No ray target or archived model
            # output reaches projection or actor reconstruction.
            inputs[sid] = PublicImages(sample)
        inference(path, route_name, "A2", trained, inputs)
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "model-a", "candidates", "selector"))
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root, args.out)
    elif args.action == "model-a":
        model_a(args.root, args.out)
    elif args.action == "candidates":
        from .stage1_landmark_v33_candidates import fit_and_generate
        fit_and_generate(args.root, args.out, prepare(args.root, args.out), read_json(PROTOCOL))
    else:
        from .stage1_landmark_v33_selector import run
        run(args.root, args.out, prepare(args.root, args.out), read_json(PROTOCOL))


if __name__ == "__main__":
    main()
