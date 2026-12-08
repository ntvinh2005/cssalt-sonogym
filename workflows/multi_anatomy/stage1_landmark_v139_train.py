"""Verify the V12 training observations and run the two matched joint schedules."""

import argparse
from pathlib import Path

import torch

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v11_model import PROTOCOL, V9, train
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v13_data import source

SCHEDULES={"J-Long":"replay","J-Mixed":"append"}


def audit(root,out):
    _,prior,v12=source(root)
    lock=sealed(v12/"selection.json")
    check(v12/"roles.json",lock["roles_sha256"])
    views=sealed(v12/"D16-Hard.json")
    targets=views["target_views"]
    roster=sealed(v12/"roles.json")["roles"]["D16-Core"]
    base=sealed(prior/"split.json")
    if len(roster)!=16 or roster!=base["training"] or roster!=views["original"] or not set(targets)<=set(roster):
        raise ValueError("The sealed D16 parent roster differs")
    if len(set(targets.values()))!=len(targets) or set(targets.values())&set(roster):
        raise ValueError("Hard views must have unique observation identifiers")
    stages={"J0":prior,"JC":v12/"joint/JC","JH":v12/"joint/JH"}
    old={}
    for name,folder in stages.items():
        split=sealed(folder/"split.json")
        config=sealed(folder/"training_inputs.json")
        check(PROTOCOL,split["protocol_sha256"])
        check(folder/"split.json",config["split_sha256"])
        cp=folder/"checkpoints/J1/checkpoint.pt"
        trained=sealed(cp.with_name("training.json"))
        check(cp,trained["checkpoint_sha256"])
        check(folder/"split.json",trained["split_sha256"])
        check(folder/"training_inputs.json",trained["input_sha256"])
        if name=="J0":
            card=sealed(prior/"models.json")["models"]["J1-D16"]
            check(cp,card["sha256"])
            check(cp.with_name("training.json"),card["training_receipt_sha256"])
        else:
            check(cp,lock["checkpoints"][name])
        if (trained["training"]!=roster or split["training"]!=roster or split["initialization"]!=base["initialization"]
                or trained["epochs"]!=36 or trained["seed"]!=61 or trained["updates"]!={"R2":576,"M1":576}
                or trained.get("alternate_views",{})!=(targets if name=="JH" else {})
                or trained.get("updates_per_alternate_view",0)!=(18 if name=="JH" else 0)):
            raise ValueError(f"Archived records do not support the common training roster: {name}")
        old[name]={"receipt":trained,"file":str(cp),"split":split,"inputs":config}
    for key, entry in base["initialization"].items():
        check(Path(entry["path"]),entry["sha256"])
    common=old["JC"]["receipt"]["instance_weight"]
    if old["JH"]["receipt"]["instance_weight"]!=common:
        raise ValueError("The V12 control weights were unmatched")
    observations={}
    for sid in [*roster,*targets.values()]:
        row=old["JH"]["inputs"]["cases"][sid]
        src=v12/"joint/JH"
        for prefix,field in (("actor/fitting","actor_sha256"),("privileged/training","training_target_sha256")):
            file=src/prefix/f"{sid}.npz"
            check(file,row[field])
            if sid in roster:
                if row[field]!=old["JC"]["inputs"]["cases"][sid][field] or row[field]!=old["J0"]["inputs"]["cases"][sid][field]:
                    raise ValueError(f"Original observations differ for {sid}")
            else:
                origin=sealed(v12/"target_inputs/receipts"/f"{sid}.json")
                if row[field]!=origin[field]:
                    raise ValueError(f"Hard observation does not match its original training receipt {sid}")
        array=npz(src/"actor/fitting"/f"{sid}.npz")
        pcs=npz(src/"privileged/training"/f"{sid}.npz")
        semantic=pcs["semantic_target"]
        # Instance supervision is admitted only with qualified identity and part.
        instance=[0,0,0,0]
        for i in range(int(pcs["classes_with_instance_targets"])):
            for part in range(3):
                instance[part]+=int((semantic[pcs[f"points_{i}"]]==part).sum())
        observations[sid]={"measured_points":len(array["xyz_mm"]),
                           "qualified_semantics":[int((semantic==k).sum()) for k in range(4)],
                           "qualified_instance":instance,
                           "hard_positive_pairs":sum(len(pcs[f"positive_{i}"]) for i in range(int(pcs["classes_with_instance_targets"]))),
                           "hard_negative_pairs":sum(len(pcs[f"negative_{i}"]) for i in range(int(pcs["classes_with_instance_targets"]))),
                           "actor_sha256":row["actor_sha256"],"target_sha256":row["training_target_sha256"]}
    archived={k:{**v["receipt"],"file":v["file"]} for k,v in old.items()}
    receipt(out/"training_audit.json",{"parents":roster,"views":targets,"source":str(v12/"joint/JH"),
           "source_split_sha256":file_sha256(v12/"joint/JH/split.json"),
           "source_input_sha256":file_sha256(v12/"joint/JH/training_inputs.json"),
           "archived":archived,"initialization":base["initialization"],"observations":observations,
           "weight":common,"epochs":36,"original_updates":576,"extra_updates":18*len(targets),
           "configs":{str(p):file_sha256(p) for p in (PROTOCOL,V9)},
           "optimizer":{"name":"AdamW","learning_rates":{k:read_json(PROTOCOL)[k] for k in
                         ("semantic_learning_rate","instance_learning_rate")},"weight_decay":read_json(V9)["weight_decay"]}})
    print("Verified D16 plus",len(targets),"qualified V12 observations, additional updates",18*len(targets),flush=True)


def run(out, arm):
    cfg=sealed(out/"training_audit.json")
    source=Path(cfg["source"])
    check(source/"split.json",cfg["source_split_sha256"])
    check(source/"training_inputs.json",cfg["source_input_sha256"])
    for p,h in cfg["configs"].items():
        check(Path(p),h)
    dst=out/"models"/arm
    cp=dst/"J1/checkpoint.pt"
    if cp.with_name("training.sha256").exists():
        check(cp,sealed(cp.with_name("training.json"))["checkpoint_sha256"])
        return
    if not torch.cuda.is_available():
        raise RuntimeError("The approved joint training requires an allocated CUDA device")
    train(source,"J1",torch.device("cuda"),seed=61,checkpoint_dir=dst,
          schedule=SCHEDULES[arm],expected_weight=cfg["weight"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("audit",*SCHEDULES))
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    if a.stage=="audit":
        audit(a.root,a.out)
    else:
        run(a.out,a.stage)
