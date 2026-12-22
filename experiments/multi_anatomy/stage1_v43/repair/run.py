"""Run the locked recovery recipes with isolated simulator and real fit outputs."""
import argparse
from importlib import import_module
from pathlib import Path
import sys


def run_real(loss_module, command):
    from ..real import train

    parser = argparse.ArgumentParser(description="Re-fit only mixed F using the audited repair")
    for key in ("v4", "v40", "external", "data", "historical", "anatomy-folds", "simulator-artifacts",
                "initial", "initial-receipt", "roles", "protocol", "output", "context"):
        parser.add_argument("--"+key, required=True, type=Path)
    args = parser.parse_args(command)
    args.action = "fit"
    args.train_only = False
    args.pilot = False
    args.folds = None
    train.ARMS = ("mixed_f",)
    train.simulation_losses = loss_module.simulation_losses
    train.run(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=("anchor","balanced"))
    parser.add_argument("phase", choices=("fit","score","real"))
    parsed, command = parser.parse_known_args()
    loss_module = import_module(f".losses_{parsed.recipe}", package=__package__)
    if parsed.phase == "real":
        run_real(loss_module, command)
        return
    target = import_module("..simulation."+("train" if parsed.phase == "fit" else "score"), package=__package__)
    target.losses = loss_module
    sys.argv[1:] = command
    target.main()


if __name__ == "__main__":
    main()
