"""Matched image-only ablation with the 20 mm input channel removed."""
import argparse
from pathlib import Path

import fit_verifier as base


class LocalContextData(base.Data):
    def input(self, indices, mode):
        _, patch = super().input(indices, "image")
        patch[:, 1] = 0
        return None, patch


class LocalContextVerifier(base.Verifier):
    def __init__(self, mode):
        super().__init__("image")
        self.mode = mode

    def forward(self, scalar, image):
        return self.output(self.images(image)).flatten()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--samples", type=int, default=8192)
    parser.add_argument("--validation-samples", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=4027)
    parser.add_argument("--folds", type=int, nargs="+")
    base.Data = LocalContextData
    base.Verifier = LocalContextVerifier
    base.METHODS = ("image_small",)
    base.run(parser.parse_args())


if __name__ == "__main__":
    main()
