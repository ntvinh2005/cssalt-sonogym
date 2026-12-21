"""Check retention of the matched fixed physical surface endpoint on archived scans."""

import argparse
from collections import defaultdict
import json

import numpy as np
from scipy.spatial import cKDTree
import torch

from data import common_args
from depth_candidates import acc, distances, fresh_totals, summarize, write_csv
from score import checkpoint
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_learned_surface import decode
from workflows.multi_anatomy.stage1_model_a_v2 import WideSurfaceUNet


def evaluate(args):
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    v4 = args.v4 / "artifacts/model-a-v4"
    cohort = sealed(v4 / "cohort.json")
    passed = sealed(v4 / "held_pass.json")
    runs = [("V4_A", -1, .45, checkpoint(args.root, args.prior, v4, "A")[0])]
    for path in sorted((args.output / "fits").glob("*/*/complete.json")):
        r = json.loads(path.read_text())
        if (args.method is None or r["method"] in args.method) and (args.fold is None or r["fold"]["fold"] in args.fold):
            runs.append((r["method"], r["fold"]["fold"], r["threshold"], path.parent / "best.pt"))
    held = []
    for group in ("historical_held", "independent_held"):
        for case in sorted(cohort[group])[:4]:
            bank = v4 / "banks/held" / case
            check(bank / "seal.json", passed["cases"][case])
            seal = sealed(bank / "seal.json")
            for name in ("original.npy", "targets_original.npy"):
                check(bank / name, seal["files"][name])
            im = np.load(bank / "original.npy", mmap_mode="r")
            target = np.load(bank / "targets_original.npy", mmap_mode="r")
            indices = np.linspace(0, len(im) - 1, 48, dtype=int)
            held.append((group, case, np.asarray(im[indices], dtype=np.float32),
                         np.asarray(target[indices])))
    records = []
    for method, fold, operating, ckpt in runs:
        model = WideSurfaceUNet().to(device).eval()
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        dense = method == "dense"
        for group, case, images, labels in held:
            outputs = defaultdict(fresh_totals)
            none_count = defaultdict(lambda: np.zeros(2, dtype=np.int64))
            for i in range(0, len(images), 16):
                with torch.inference_mode():
                    x = torch.from_numpy(images[i:i + 16]).to(device)
                    x = x.reshape(-1, 1, 200, 150)
                    logits = model(x)
                    if dense:
                        confidence, rows = logits[:, :-1].sigmoid().max(dim=1)
                        none = torch.zeros_like(confidence)
                    else:
                        rows, confidence, none = decode(logits.softmax(dim=1), 2)
                    rows, confidence, none = (a.cpu().numpy() for a in (rows, confidence, none))
                for y, row, conf, null in zip(labels[i:i + 16], rows, confidence, none, strict=True):
                    columns = np.flatnonzero((y >= 0) & (y < 200))
                    if len(columns) == 0:
                        continue
                    ref = np.column_stack((y[columns], columns)) * .5
                    for name, t in (("real_validation_operating", operating), ("fixed_point45", .45)):
                        admitted = (conf >= t) & (conf > null) & (y >= 0)
                        predicted = np.flatnonzero(admitted)
                        points = np.column_stack((row[predicted], predicted)) * .5
                        a, b = distances(points, ref, cKDTree(ref))
                        acc(outputs[name], a, b, points, 200 * 150 * .25)
                        none_count[name] += (int(np.sum(admitted & (y == 200))), int(np.sum(y == 200)))
            for name, totals in outputs.items():
                counts = none_count[name]
                records.append({"method": method, "fold": fold, "cohort": group, "anatomy": case,
                                "threshold_policy": name, "positive_expected_none": counts[0].item(),
                                "expected_none": counts[1].item(), **summarize(totals)})
        print(f"Simulation retention done {method} fold={fold}", flush=True)
    write_csv(args.output / "simulation_retention.csv", records)


if __name__ == "__main__":
    parser = common_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--method", action="append")
    parser.add_argument("--fold", action="append", type=int)
    evaluate(parser.parse_args())
