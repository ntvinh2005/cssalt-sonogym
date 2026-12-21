"""Replay the frozen relation and risk policy on alternate measured observations."""

import json
from pathlib import Path

import joblib
import numpy as np
import torch

from experiments.multi_anatomy.stage1_v39.structure.archives import digest
from experiments.multi_anatomy.stage1_v40.sacrum_transition.train import json_out
from .relations import Relations


def replay(args,fold,bank,hypotheses,choose):
    identity=fold["fold"]
    training=args.policy_bank/f"fold-{identity}"
    destination=args.output/f"fold-{identity}"
    destination.mkdir(parents=True,exist_ok=True)
    lock=json.loads((training/"lock.json").read_text())
    if lock["fold"]!=fold or lock["source_profile"]!="clean":
        raise ValueError("Transfer requires a matching clean fit lock")
    models=[]
    for name,use_embedding in (("geo",False),("joint",True)):
        folder=training/"outer"/name
        fit=json.loads((folder/"fit.json").read_text())
        checkpoint=folder/"checkpoint.pt"
        if fit["fit_ids"]!=fold["fit"] or fit["checkpoint_sha256"]!=digest(checkpoint):
            raise ValueError("Frozen relation lineage changed")
        model=Relations(use_embedding).to(args.device)
        model.load_state_dict(torch.load(checkpoint,map_location=args.device,weights_only=True))
        models.append(model.eval())
    policy_path=training/"risk.joblib"
    if lock["risk"] is not None and digest(policy_path)!=lock["risk"]:
        raise ValueError("Frozen risk model digest mismatch")
    risk=joblib.load(policy_path) if lock["risk"] is not None else None
    threshold=lock["cutoff"] if lock["cutoff"] is not None else np.inf
    geometry=lock["geometry_cutoff"] if lock["geometry_cutoff"] is not None else np.inf
    modes=("local",) if lock["global_rejected_local_fit"] else ("geo","joint","grouping","attachment")
    for case in fold["test"]:
        r=bank.record(case)
        p=hypotheses(r,*models,lock["priors"],args.device)
        cand={"base":p["base"],**p["levels"]}
        names={"risk":choose(risk,p,modes,threshold) if risk is not None else "base",
               "geometric":choose(None,p,("geo","attachment"),geometry),"always":"joint"}
        path=destination/f"{case}.npz"
        np.savez_compressed(path,**cand,**{k:cand[v] for k,v in names.items()})
        json_out(path.with_suffix(".json"),dict(case=case,actor_sha256=r.sha,input_path=str(r.path),
                 candidate_hash=digest(path),selected=names,policy_source_sha256=digest(training/"lock.json")))
