"""Verify checkpoints, split coverage and publication fields for external real fits."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path


ARMS=("official","scratch","imagenet","ultrabones","sonogym","van_assche_unet")


def read(path):
    return json.loads(path.read_text())


def signature(path):
    h=sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()


def audit(args):
    source=args.artifact
    v40=read(args.roster)
    gates=read(source/"native_manifest.json")
    assert signature(args.roster)==gates["adaptation_manifest_sha256"]
    assert len(gates["native"])==len(v40["scans"])==17
    folds={r["fold"]:r for r in v40["folds"]}
    assert set(folds)==set(range(9))
    expected_ids={i:{s["scan"]:s["counts"]["positive_frames"] for s in v40["scans"] if s["subject"]==r["test"]}
                  for i,r in folds.items()}
    source_meta=read(source/"weight-provenance.json")
    original=args.weights/"UltraBones100k/AI_ultrasound_segmentation/models/train_on_1_3_4_5_6_9_10_11_12_13_14/epoch_100.pth"
    assert signature(original)==source_meta["official_checkpoint_sha256"]
    assert signature(args.weights/"resnet34-b627a593.pth")==source_meta["imagenet_sha256"]
    official=signature(source/"official_resnet34_fpn_state.pt")
    assert official==source_meta["state_dict_sha256"] and source_meta["original_and_extracted_forward_match"]
    pre=read(source/"sonogym_pretraining.json")
    assert pre["checkpoint_sha256"]==signature(source/"sonogym_pretraining.pt")
    assert pre["cohort_sha256"]==signature(args.sim_cohort)
    assert pre["exposures"]==1920 and len(pre["history"])==10
    assert pre["history"][-1]["optimizer_attempts"]==240
    assert pre["optimizer_updates"]==237 and len(read(args.sim_cohort)["fit_28"])==28
    origins={"official":official,"scratch":None,"imagenet":source_meta["imagenet_sha256"],
             "ultrabones":official,"sonogym":pre["checkpoint_sha256"],"van_assche_unet":None}
    fit_records=defaultdict(list)
    for arm in ARMS:
        for i,split in folds.items():
            parent=source/"fits"/arm/f"fold_{i:02d}"
            card=read(parent/"fit.json")
            assert card["phase"]==arm and card["fold"]==split
            assert split["test"] not in split["train"] and split["validation"] not in split["train"]
            assert split["test"]!=split["validation"] and len(split["train"])==7
            assert card["initialization_sha256"]==origins[arm]
            with (parent/"held.csv").open(newline="") as f:
                scores=list(csv.DictReader(f))
            expected=expected_ids[i]
            assert len(scores)==len(expected)
            assert {r["scan"]:int(r["frames"]) for r in scores}==expected
            assert all(r["subject"]==split["test"] for r in scores)
            assert card["held_positive_frames"]==sum(expected.values())
            if arm=="official":
                assert card["checkpoint_sha256"]==official and card["threshold"]==.5
                assert card["optimizer_updates"]==card["exposures"]==0
            else:
                assert card["checkpoint_sha256"]==signature(parent/"selected.pt")
                assert card["exposures"]==1536 and card["history"][-1]["optimizer_attempts"]==192
                assert card["optimizer_updates"]==card["history"][-1]["optimizer_updates"]
                assert 1<=card["selected_epoch"]<=8
            fit_records[arm].append(card)
    historical=read(source/"historical_audit.json")
    assert historical["catalog_baselines"]==18 and historical["counts"]["supplied_baselines"]==17
    assert historical["digest_counts"]["metadata_md5_matches"]==17
    assert historical["counts"]["exact_id_matches"]==historical["counts"]["annotated_frames"]==5874
    assert not historical["score_ready"]
    out=dict(verified_trained_checkpoints=45,verified_frozen_fold_receipts=9,outer_folds=9,
             held_scans_per_family=sum(len(x) for x in expected_ids.values()),
             held_positive_frames_per_family=sum(sum(x.values()) for x in expected_ids.values()),
             one_distinct_inner_subject=True,fit_people_per_fold=7,
             baseline_weight_hash_checks=True,simulation_pretrain_weight_hash_check=True,
             simulation_optimizer_updates=pre["optimizer_updates"],simulation_optimizer_attempts=240,
             simulation_image_exposures=pre["exposures"],
             families={arm:dict(fits=0 if arm=="official" else len(cards),outer_folds=len(cards),
                 parameters=cards[0]["parameters"],total_updates=sum(x["optimizer_updates"] for x in cards),
                 total_exposures=sum(x["exposures"] for x in cards),
                 total_fit_and_validation_seconds=sum(x["seconds"] for x in cards))
                       for arm,cards in sorted(fit_records.items())},
             historical_archive={"catalog_baselines":historical["catalog_baselines"],"counts":historical["counts"],
                                 "digest_counts":historical["digest_counts"],
                                 "observed_png_wh":historical["observed_png_wh"],
                                 "physical_mapping_verified":historical["score_ready"]})
    if args.public:
        args.public.mkdir(parents=True,exist_ok=True)
        (args.public/"verification.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
        ledger=args.public/"checkpoint_ledger.csv"
        with ledger.open(newline="") as f:
            rows=list(csv.DictReader(f))
        for row in rows:
            row.pop("evaluated_frames",None)
        with ledger.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("artifact",type=Path)
    p.add_argument("roster",type=Path)
    p.add_argument("weights",type=Path)
    p.add_argument("sim_cohort",type=Path)
    p.add_argument("--public",type=Path)
    print(json.dumps(audit(p.parse_args()),indent=2,sort_keys=True))
