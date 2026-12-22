"""One serialized GPU lane, resuming only missing fold stages."""

from .common import *
from . import prepare, baseline, train
import sys


def main():
    runtime("pipeline")
    f = int(sys.argv[1])
    prepare.main(f)
    if not (ROOT / "baseline" / str(f) / "complete.json").exists():
        baseline.main(f)
    assert (CODE / "verification.json").exists(), "Mask fitting verification required"
    train.main(f)


if __name__ == "__main__":
    main()
