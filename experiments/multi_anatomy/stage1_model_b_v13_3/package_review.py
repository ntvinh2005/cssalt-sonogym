"""Verify and package the V13.3 measured maps, diagnostics, and Chromium receipts."""

import argparse
from pathlib import Path

from experiments.multi_anatomy.stage1_model_b_v13_1.package_review import package


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    package(parser.parse_args().out, "13_3", dependencies=(
        "docs/research/PHASE1_MODEL_B_V13_3_FAILURE_CASES.md",
        "experiments/multi_anatomy/stage1_model_b_v13_1/package_review.py",
        "workflows/multi_anatomy/stage1_landmark_v131_review.py",
        "workflows/multi_anatomy/stage1_landmark_v131_viewer.js",
        "workflows/multi_anatomy/stage1_landmark_v132_review.py",
        "workflows/multi_anatomy/stage1_landmark_v132_viewer.js",
        "tests/stage1_model_b_v131_browser.mjs",
    ))
