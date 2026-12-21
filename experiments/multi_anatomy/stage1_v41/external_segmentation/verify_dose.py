"""Check low-dose FPN weights, paired data and attempt accounting."""

import argparse
from collections import defaultdict
from pathlib import Path

from verify import read, signature
import json


def audit(args):
    families = ("scratch","imagenet","ultrabones","sonogym")
    sources = read(args.artifact/"weight-provenance.json")
    weights = {"scratch":None,"imagenet":sources["imagenet_sha256"],"ultrabones":sources["state_dict_sha256"],
               "sonogym":read(args.artifact/"sonogym_pretraining.json")["checkpoint_sha256"]}
    roster = read(args.roster)
    folds = {f["fold"]:f for f in roster["folds"]}
    ledger = defaultdict(lambda:dict(fits=0,exposures=0,updates=0,optimizer_attempts=0,seconds=0.))
    for dose in (1,4):
        for mode in families:
            slots = args.artifact/f"dose_{dose}"/"fits"/mode
            assert len(list(slots.glob("*/fit.json")))==9
            for i,native in sorted(folds.items()):
                original = args.a1/"fits/common/wide"/f"fold{i:02d}_n{dose}_r0_scratch"/"complete.json"
                a1 = read(original)
                path = slots/f"fold_{i:02d}"
                z = read(path/"fit.json")
                assert z["phase"]==mode and z["initialization_sha256"]==weights[mode]
                assert z["checkpoint_sha256"]==signature(path/"selected.pt")
                role = z["fold"]
                assert role["a1_subset_sha256"]==signature(original)
                assert a1["split"]["train"]==role["train"] and len(role["train"])==dose
                assert set(role["train"])<=set(native["train"]) and role["test"]==native["test"] and role["validation"]==native["validation"]
                assert role["test"] not in role["train"] and role["validation"] not in role["train"]
                assert z["exposures"]==1536 and z["history"][-1]["optimizer_attempts"]==192
                assert z["held_positive_frames"]==sum(x["counts"]["positive_frames"] for x in roster["scans"] if x["subject"]==native["test"])
                key = f"{mode}_n{dose}"
                ledger[key]["fits"]+=1
                ledger[key]["exposures"]+=z["exposures"]
                ledger[key]["updates"]+=z["optimizer_updates"]
                ledger[key]["optimizer_attempts"]+=z["history"][-1]["optimizer_attempts"]
                ledger[key]["seconds"]+=z["seconds"]
    checks = dict(fits=sum(v["fits"] for v in ledger.values()), held_subject_folds=9,
                  checkpoints_verified=True, identical_a1_run_zero_fitting_sets=True,
                  separate_labeled_validator=True, conditions=ledger)
    args.output.write_text(json.dumps(checks,indent=2,sort_keys=True)+"\n")
    print("Release-safe dose estimates verified",checks["fits"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("artifact","a1","roster","output"):
        p.add_argument("--"+name,type=Path,required=True)
    audit(p.parse_args())


if __name__=="__main__":
    main()
