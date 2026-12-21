"""Bind the frozen random-init real detector by participant roles and checkpoint hash."""

from functools import partial
import json
from pathlib import Path

from experiments.multi_anatomy.stage1_v39.structure.archives import digest, verified


SEED=41017
ARM="dual_role"
PROTOCOL="robot_perpendicular"


def role_key(split):
    return split["test"],split["validation"],tuple(sorted(split["train"]))


def load_simulator_actor(out, device="cuda"):
    # The Slurm environment resolves the exact same V42 model used by Lane A.
    from lane import ARCHIVE_HASH, DualWide

    repo=Path.cwd()
    role_manifest=repo.parent/"cssalt-sonogym-v40/artifacts/stage1-v40/model_a_adaptation/cache/manifest.json"
    verified(role_manifest,ARCHIVE_HASH)
    roster=json.loads(role_manifest.read_text())["folds"]
    reference=next(f for f in roster if f["fold"]==0)
    target=role_key(reference)
    receipts=out/"real"/"fits"/ARM/f"seed_{SEED}"
    matching=[]
    for path in receipts.glob("*/complete.json"):
        card=json.loads(path.read_text())
        if role_key(card["split"])==target:
            matching.append((path,card))
    if len(matching)!=1:
        raise ValueError("Expected one frozen receipt with exactly the canonical human identity tuple")
    receipt,card=matching[0]
    if (card["manifest_sha256"]!=digest(role_manifest) or card["init_sha256"] is not None or
        card["simulation_exposures"]!=0 or card["arm"]!=ARM or card["seed"]!=SEED):
        raise ValueError("The selected dual checkpoint is not the random-init real-only preregistered recipe")
    ckpt=receipt.with_name("best.pt")
    verified(ckpt,card["checkpoint_sha256"])
    actor=DualWide().to(device).eval()
    return actor,partial(actor,protocol=PROTOCOL),card["checkpoint_sha256"],ckpt,receipt
