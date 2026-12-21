"""One fitting subject, no validation annotation, fixed final epoch and fixed operating cutoff."""

import argparse
import json
from pathlib import Path

import torch

from data import common_args, digest
from engine import ARCHIVE_HASH, fit, load_inputs, write_json


def main():
    parser=common_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--v40", type=Path, required=True)
    parser.add_argument("--job", required=True)
    args=parser.parse_args()
    main_output=args.output
    plan=main_output/"plan_common_private.json"
    args.output=args.output.with_name("data_efficiency_no_validation")
    args.schedule="common"
    args.exposure=768
    args.epochs=8
    args.batch_size=16
    args.validate_epochs=set()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device=torch.device("cuda")
    loaded, init=load_inputs(args,device,use_sim=False)
    folds={k["fold"]:k for k in loaded[0]["folds"]}
    chosen=[row for row in json.loads(plan.read_text()) if row["size"]==1 and row["repeat"]==0
            and row["arm"] in {"scratch","pretrained"}]
    by_fold={}
    for row in chosen:
        key=row["fold"],row["arm"]
        assert key not in by_fold and len(row["split"]["train"])==1
        fitted=row["split"]["train"][0]
        assert fitted in folds[row["fold"]]["train"]
        assert row["split"]["test"]==folds[row["fold"]]["test"]
        assert row["split"]["validation"]==folds[row["fold"]]["validation"]
        by_fold[key]=row
    assert len(by_fold)==18
    for i in range(9):
        assert by_fold[i,"scratch"]["split"]==by_fold[i,"pretrained"]["split"]
    write_json(args.output/"plan_private.json",{"reference_plan_sha256":digest(plan),"cache_sha256":ARCHIVE_HASH,
               "epoch":8,"fixed_threshold":.45,"real_exposures":6144,"validation_annotation":False,"memberships":chosen})
    for row in chosen:
        fit(args,dict(row,fixed_final=True),loaded,init,device)


if __name__=="__main__":
    main()
