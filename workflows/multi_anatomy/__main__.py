"""Inventory, stage and convert patient packages for SonoGym."""

import argparse
import json
from pathlib import Path

from .source import verify_archive


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="mode", required=True)
    verify = commands.add_parser("verify-source")
    verify.add_argument("--record", required=True)
    for item in ("archive","metadata","output"):
        verify.add_argument(f"--{item}", type=Path,required=True)
    index = commands.add_parser("catalog")
    for item in ("receipt","humans","ssm","output"):
        index.add_argument(f"--{item}", type=Path,required=True)
    index.add_argument("--prior-manifest",type=Path,action="append",default=[])
    stage = commands.add_parser("stage")
    for item in ("receipt","split","cache"):
        stage.add_argument(f"--{item}", type=Path,required=True)
    stage.add_argument("--case", nargs="+",required=True)
    build = commands.add_parser("convert")
    build.add_argument("--source",type=Path,required=True)
    build.add_argument("--output",type=Path,required=True)
    build.add_argument("--skin-anchor-world-m",type=float,nargs=3,default=(.02,-.255,.935))
    check = commands.add_parser("verify-package")
    check.add_argument("--package",type=Path,required=True)
    args = cli.parse_args()
    if args.mode == "verify-source":
        print(json.dumps(verify_archive(args.archive,args.metadata,args.record,args.output),indent=2))
    elif args.mode == "catalog":
        from .catalog import run
        run(args.receipt,args.humans,args.ssm,args.prior_manifest,args.output)
    elif args.mode == "stage":
        from .catalog import stage
        stage(args.receipt,args.split,args.cache,args.case)
    else:
        from .convert import convert,verify_package
        if args.mode == "convert":
            manifest = convert(args.source,args.output,args.skin_anchor_world_m)
        else:
            manifest = verify_package(args.package)
        print(manifest["case_id"],manifest["conversion_seconds"],manifest["process_peak_rss_kib"])


if __name__ == "__main__":
    main()
