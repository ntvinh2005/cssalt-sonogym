"""Exercise the whole V4 rendering and integrity path on one sealed fitting raster."""

import argparse
import os
from pathlib import Path
import torch

from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy.stage1_landmark_v6_data import sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from campaign import SOURCE, write_once
from dataset import generate, integrity


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out", "runtime"):
        cli.add_argument(name,type=Path)
    args = cli.parse_args()
    spot = args.out/"smoke"
    spot.mkdir(exist_ok=True)
    if not (spot/"pilot").exists():
        (spot/"pilot").symlink_to(args.out/"pilot", target_is_directory=True)
    old = sealed(args.root/SOURCE/"fits/final/A2/seal.json")["split"]
    sid = sorted(old["fit"])[1]
    write_once(spot/"cohort.json", {
        "fit_56": [sid], "historical_held": [], "independent_held": [], "conditions": ["BASE", "ENHANCED"],
        "pilot_sha256": file_sha256(spot/"pilot/receipt.json"),
        "source_dataset_sha256": file_sha256(args.root/SOURCE/"dataset.json"),
    })
    with torch.inference_mode():
        generate(args.root, spot, args.runtime, "fit", 0)
    integrity(spot,"fit")
    record = sealed(spot/"fit_pass.json")
    assert record["anatomies"] == 1 and record["frame_count"] >= 480
    receipt(args.out/"provenance/bank_smoke.json", {k:v for k,v in record.items() if k != "cases"})


if __name__ == "__main__":
    main()
