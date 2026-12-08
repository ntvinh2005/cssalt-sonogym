"""Verify and package the sealed V13.2 maps and native Chromium receipts."""

import argparse
from pathlib import Path

from experiments.multi_anatomy.stage1_model_b_v13_1.package_review import package


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    package(parser.parse_args().out, "13_2", dependencies=(
        "experiments/multi_anatomy/stage1_model_b_v13_1/package_review.py",
        "workflows/multi_anatomy/stage1_landmark_v131_review.py",
        "workflows/multi_anatomy/stage1_landmark_v131_viewer.js",
        "tests/stage1_model_b_v131_browser.mjs",
    ))
