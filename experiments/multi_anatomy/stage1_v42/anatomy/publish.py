"""Export aggregate results and fit fingerprints without native anatomy identifiers."""

import argparse
import json
from pathlib import Path
import shutil

from experiments.multi_anatomy.stage1_v39.structure.archives import digest
from experiments.multi_anatomy.stage1_v40.sacrum_transition.train import json_out


def publish(run,out):
    out.mkdir(parents=True,exist_ok=True)
    for mode in ("historical","clean","dual_clean","factorial"):
        root=run/mode
        if not root.is_dir():
            continue
        destination=out/mode
        destination.mkdir(exist_ok=True)
        for name in ("reproduction.json","result.json","factorial.json","vs_v34.json","inner_rejection_audit.json"):
            p=root/name
            if p.exists():
                shutil.copyfile(p,destination/name)
        ledger=[]
        for path in sorted(root.glob("fold-*/*/*/fit.json")):
            report=json.loads(path.read_text())
            ckpt=path.with_name("checkpoint.pt")
            if digest(ckpt)!=report["checkpoint_sha256"]:
                raise ValueError("Relation weights changed before release")
            ledger.append({key:report[key] for key in ("seed","checkpoint_sha256","final_epoch","updates","sampled_pairs",
                "open_training_anatomies","eligible_training_anatomies","qualified_pairs","positive_labels")}|{"fit":str(path.parent.relative_to(root))})
        for path in sorted(root.glob("fold-*/centered_pointnet.json")):
            report=json.loads(path.read_text())
            if digest(path.with_suffix(".pt"))!=report["checkpoint_sha256"]:
                raise ValueError("Centered PointNet weights changed before release")
            ledger.append(dict(fit=str(path.relative_to(root)),checkpoint_sha256=report["checkpoint_sha256"],
                               seed=report["seed"],updates=report["updates"],selected_epoch=report["selected_epoch"]))
        if ledger:
            json_out(destination/"fit_accounting.json",dict(fits=len(ledger),checkpoints=ledger))
        for p in sorted(root.glob("*.sha256")):
            shutil.copyfile(p,destination/p.name)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    publish(a.run,a.out)


if __name__=="__main__":
    main()
