"""Verify V13.2 source lineage and expose archived measured inputs."""

import argparse
from pathlib import Path

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v131_data import scenes as measured_scenes

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v13_2/protocol.json")


def archive(root):
    return root/"stage1-model-b-v13-1-20261207"


def verify(root, out):
    old = archive(root)
    v13 = root/"stage1-model-b-v13-20261207"
    src = sealed(old/"source_manifest.json")
    for path, digest in src["source_sha256"].items():
        check(Path(path), digest)
    names = ("source_manifest", "fitting_actor", "fitting_statistics", "v12_reconciled",
             "selection", "actor_freeze", "retrospective")
    for name in names:
        check(old/f"{name}.json", (old/f"{name}.sha256").read_text().split()[0])
    selection = sealed(old/"selection.json")
    manifest = sealed(old/"actor_freeze.json")
    check(old/"selection.json", manifest["selection_sha256"])
    for name, digest in selection["inputs"].items():
        check(old/f"{name}.json", digest)
    for sid, digest in manifest["actors"].items():
        check(old/"actor"/f"{sid}.json", digest)
    if set(manifest["actors"]) != set(src["roles"]["calibration"]+src["roles"]["retrospective"]):
        raise ValueError("Actor freeze and anatomy roles disagree")
    fitting = sealed(old/"fitting_actor.json")
    check(Path(fitting["checkpoint"]), fitting["checkpoint_sha256"])
    for sid, digest in fitting["predictions"].items():
        check(old/"fitting_actor"/f"{sid}.npz", digest)
    files = [old/f"{name}.json" for name in names]
    for name in ("fitting_statistics", "selection", "source_manifest", "actor_freeze"):
        path = v13/f"{name}.json"
        check(path, (path.with_suffix(".sha256")).read_text().split()[0])
        files.append(path)
    files.extend((PROTOCOL, Path("experiments/multi_anatomy/stage1_scaled_surface/raster.json")))
    receipt(out/"source_manifest.json", {"roles":src["roles"],
        "sha256":{str(p):file_sha256(p) for p in files},
        "R2_fitting":"Unavailable frozen membership. The archived J0 transfer is used for anchor statistics.",
        "retrospective":"Development exposed. Content opened only after the V13.2 actor freeze."})
    print("Verified V12/V13/V13.1 hashes, data roles and source chain", flush=True)


def scenes(root, role):
    yield from measured_scenes(root, archive(root), role)


def archived_case(root, sid):
    path = archive(root)/"actor"/f"{sid}.json"
    check(path, sealed(archive(root)/"actor_freeze.json")["actors"][sid])
    return sealed(path)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    verify(args.root,args.out)
