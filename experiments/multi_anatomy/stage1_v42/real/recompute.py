"""Recompute held physical counts from V42 arrays and recover exact V41 controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from engine import ARCHIVE_HASH, THRESHOLDS, read_scans, write_json
from lane import SEEDS, role_key, roster_check, load_checkpoint, infer
from data import common_args, digest
from score import checkpoint
from workflows.multi_anatomy.stage1_learned_surface import decode

REGIME = {
    "single_balanced": SEEDS, "dual_role": SEEDS, "dual_equal": SEEDS[:1],
    "replay": SEEDS, "replay_kl": SEEDS, "bcdu": SEEDS[:1],
}


def verify_obs(receipt, expected):
    actual = {(x["scan"],x["protocol"],x["frames"]) for x in receipt["outer"]}
    desired = {(x["entry"]["scan"],x["entry"]["protocol"],len(x["indices"])) for x in expected}
    if actual != desired or len(actual) != len(receipt["outer"]):
        raise ValueError("Held frame identity/protocol roster changed")


def verify_fit(args, rows, by_person, arm, seed):
    choices = []
    for row in rows:
        folder = args.output/"fits"/arm/f"seed_{seed}"/f"fold_{row['fold']:02d}"
        card = json.loads((folder/"complete.json").read_text())
        if (card["arm"] != arm or card["seed"] != seed or role_key(card["split"]) != role_key(row) or
            card["manifest_sha256"] != ARCHIVE_HASH or card["real_exposures"] != 6144 or card["updates"] != 384 or
            digest(folder/"best.pt") != card["checkpoint_sha256"] or digest(folder/"predictions.npz") != card["predictions_sha256"]):
            raise ValueError("V42 fit policy/hash differs from its freeze")
        hold = by_person[row["test"]]
        verify_obs(card, hold)
        source = {x["scan"]: x for x in card["outer"]}
        rec = []
        with np.load(folder/"predictions.npz",allow_pickle=False) as raw:
            for s in hold:
                name = s["entry"]["scan"]
                idx = raw[name+"_index"]
                np.testing.assert_array_equal(idx,s["indices"])
                np.testing.assert_array_equal(raw[name+"_native_frames"],s["native_frames"][idx])
                tensors = [torch.as_tensor(raw[name+"_"+key],device="cuda") for key in ("depth","mass","none")]
                counts = s["trace"].evaluate(idx,*tensors)
                np.testing.assert_array_equal(counts,source[name]["counts"])
                rec.append({"scan":name,"protocol":s["entry"]["protocol"],"frames":len(idx),"counts":counts.tolist()})
        choices.append({**card,"outer":rec})
    return choices


def recover_controls(args, rows, by_person):
    v41 = args.v41 / "artifacts/stage1-v41/data_efficiency/fits"
    collected = []
    references = (("common","scratch","v41_scratch_0003"),
                  ("role_specific","scratch","v41_scratch_001"),
                  ("common","replay100","v41_replay"))
    _, frozen_sha = checkpoint(args.root,args.prior,args.v4/"artifacts/model-a-v4","A")
    for schedule, arm, job_name in references:
        archive = {}
        for directory in (v41/schedule/"wide").glob(f"fold*_n7_r0_{arm}"):
            r = json.loads((directory/"complete.json").read_text())
            if role_key(r["split"]) in archive:
                raise ValueError("Archived control role appears twice")
            archive[role_key(r["split"])] = r,directory
        if set(archive) != {role_key(r) for r in rows}:
            raise ValueError("Control identity/split differs from frozen V42 bank")
        for r in rows:
            card, folder = archive[role_key(r)]
            outer = by_person[r["test"]]
            verify_obs(card,outer)
            if (card["schedule"] != schedule or card["seed"] != 41017+r["fold"] or card["fold"] != r["fold"] or
                card["arm"] != arm or card["cache_sha256"] != ARCHIVE_HASH or card["real_exposures"] != 6144 or
                card["updates"] != 384 or digest(folder/"best.pt") != card["checkpoint_sha256"]):
                raise ValueError("Unverified historical scratch checkpoint")
            expected_synth = 6144 if arm == "replay100" else 0
            if card["simulation_exposures"] != expected_synth or card["init_sha256"] != (frozen_sha if expected_synth else None):
                raise ValueError("Historical simulator exposure or initialization differs")
            history_path = folder/"history.json"
            history = json.loads(history_path.read_text())
            rates = [x["learning_rates"] for x in history]
            base_lr = .0003 if schedule=="common" else .001
            expected = base_lr * (1. + np.cos(np.arange(8) * np.pi / 8.)) / 2.
            np.testing.assert_allclose(np.asarray(rates).reshape(-1),expected,rtol=1e-7,atol=1e-10)
            model = load_checkpoint(folder/"best.pt","single_balanced","cuda")
            rec, mismatches, output = [], [], {}
            old = {x["scan"]:x for x in card["outer"]}
            for sweep in outer:
                name = sweep["entry"]["scan"]
                idx,pred = infer(model,sweep,"single_balanced",1)
                counts = sweep["trace"].evaluate(idx,*pred)
                n_expected = np.asarray(old[name]["counts"])
                if not np.array_equal(counts,n_expected):
                    mismatches.append(dict(scan=name,count_delta=(counts-n_expected).tolist()))
                rec.append(dict(scan=name,protocol=sweep["entry"]["protocol"],frames=len(idx),counts=counts.tolist()))
                output[name+"_index"] = idx
                output[name+"_native_frames"] = sweep["native_frames"][idx]
                for key,value in zip(("depth","mass","none"),pred,strict=True):
                    output[name+"_"+key] = value.cpu().numpy()
            loc = args.output/"controls"/job_name/f"fold_{r['fold']:02d}"
            loc.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(loc/"predictions.npz",**output)
            receipt = dict(arm=job_name,folder=str(folder),fold=r["fold"],split=r,seed=41017,
                           selected_epoch=card["selected_epoch"],threshold=card["threshold"],
                           threshold_index=card["threshold_index"],outer=rec,mismatches=mismatches,
                           archive_outer=card["outer"],archive_receipt_sha256=digest(folder/"complete.json"),
                           archive_optimizer_history_sha256=digest(history_path),
                           checkpoint_sha256=card["checkpoint_sha256"],predictions_sha256=digest(loc/"predictions.npz"))
            write_json(loc/"complete.json",receipt)
            collected.append(receipt)
    return collected


@torch.inference_mode()
def zero_shot(args, rows, by_person):
    weights,sha = checkpoint(args.root,args.prior,args.v4/"artifacts/model-a-v4","A")
    model = load_checkpoint(weights,"single_balanced","cuda")
    all_rows=[]
    for row in rows:
        outer_counts=[]
        for sweep in by_person[row["test"]]:
            entry=sweep["entry"]
            ix = sweep["indices"]
            parts = []
            for block in np.array_split(ix,max(1,(len(ix)+31)//32)):
                image = sweep["images"][block].float()[:,None]
                # Preserve V40 controls' frozen=True policy: apply the scanner mask after decoding.
                parts.append(decode(model(image).float().softmax(1),2))
            pred = tuple(torch.cat(x) for x in zip(*parts,strict=True))
            counts = sweep["trace"].evaluate(ix,*pred)
            outer_counts.append(dict(scan=entry["scan"],protocol=entry["protocol"],frames=len(ix),counts=counts.tolist()))
        all_rows.append(dict(arm="frozen_v4_a",fold=row["fold"],split=row,seed=41017,outer=outer_counts,threshold=.45,
                             threshold_index=THRESHOLDS.index(.45),checkpoint_sha256=sha,
                             scope="sealed real and same V42 valid-lattice scorer"))
    return all_rows


def assert_paired(samples):
    index={(s["split"]["test"],s["seed"],s["arm"]): s for s in samples}
    for a,b in (("dual_role","single_balanced"),("dual_equal","single_balanced"),("replay_kl","replay")):
        chosen=[s for s in samples if s["arm"]==a]
        if not chosen:
            continue
        for s in chosen:
            t=index[s["split"]["test"],s["seed"],b]
            for key in ("student_split_sha256","exposures_by_subject_protocol","simulation_trace_sha256","manifest_sha256"):
                if s[key] != t[key]:
                    raise ValueError(f"Matched comparison disagrees on {key}")


def main():
    p = common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--v40",type=Path,required=True)
    p.add_argument("--v41",type=Path,required=True)
    p.add_argument("--native",type=Path,required=True)
    args=p.parse_args()
    here=Path(__file__).resolve()
    write_json(args.output/"scorer_sources.json",
               {p.name:digest(p) for p in (here,here.with_name("lane.py"),here.with_name("runtime.sh"))})
    torch.set_num_threads(2)
    manifest, scans=read_scans(args,"cuda")
    roster_check(manifest,scans)
    rows=manifest["folds"]
    by_person={s:[x for x in scans if x["entry"]["subject"]==s] for s in {r["test"] for r in rows}}
    fits=[card for arm, seeds in REGIME.items() for seed in seeds for card in verify_fit(args,rows,by_person,arm,seed)]
    assert_paired(fits)
    controls=recover_controls(args,rows,by_person)
    zero=zero_shot(args,rows,by_person)
    write_json(args.output/"scored_private.json",fits+controls+zero)
    print(f"sealed {len(fits)} new and {len(controls)} archive Wide scratch/replay fits, plus {len(zero)} held V4 records",flush=True)
    print("Archive Wide observations with a count discrepancy:",sum(bool(x["mismatches"]) for x in controls),flush=True)


if __name__=="__main__":
    main()
