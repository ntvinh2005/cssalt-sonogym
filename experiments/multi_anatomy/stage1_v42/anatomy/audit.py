"""Explain proposal rejection using only inner held source and validation outcomes."""

import json

import numpy as np
import torch

from experiments.multi_anatomy.stage1_v39.structure.archives import digest
from experiments.multi_anatomy.stage1_v40.sacrum_transition.train import json_out
from .relations import Relations


def saved_models(directory,fit,device):
    nets=[]
    for mode in ("geo","joint"):
        target=directory/mode
        receipt=json.loads((target/"fit.json").read_text())
        path=target/"checkpoint.pt"
        if receipt["fit_ids"]!=fit or digest(path)!=receipt["checkpoint_sha256"]:
            raise ValueError("Historic inner audit has changed upstream fitting or model")
        m=Relations(mode=="joint").to(device)
        m.load_state_dict(torch.load(path,map_location=device,weights_only=True))
        nets.append(m.eval())
    return nets


def diagnostic(args,folds,banks,fit_priors,cards,fit_risk,choose,gate,grid,baseline_tags,modes):
    results=[]
    for fold in folds:
        i=fold["fold"]
        p=args.output/f"fold-{i}"
        lock=json.loads((p/"lock.json").read_text())
        if lock["fold"]!=fold:
            raise ValueError("Audit requires the frozen monitored fold")
        global_modes=modes[:-1]
        source=[]
        for j,held in enumerate(lock["inner_groups"]):
            train=sorted(set(fold["fit"])-set(held))
            bank=banks(args,i,f"inner-{j}",train,held)
            train_in=[bank.record(x,training=True) for x in train]
            m=saved_models(p/f"inner-{j}",train,args.device)
            source.extend(cards(args,bank,held,m,fit_priors(train_in)))
        # The outer group files are deliberately excluded from this read.
        bank=banks(args,i,"outer",fold["fit"],fold["validation"]+fold["test"])
        m=saved_models(p/"outer",fold["fit"],args.device)
        calibration=cards(args,bank,fold["validation"],m,lock["priors"])
        local_validation={k:sum(r["proposals"]["local_eligibility"][k] for r in calibration)
                          for k in calibration[0]["proposals"]["local_eligibility"]}
        row=dict(fold=i,scope="inner held source and validation",candidate_stats={},cutoffs=[],
                 local_validation=local_validation)
        for mode in modes:
            row["candidate_stats"][mode]={}
            for label,data in (("source",source),("validation",calibration)):
                vals=[r["outcomes"][mode][0] for r in data]
                row["candidate_stats"][mode][label]=dict(anatomies=len(vals),
                    proposals_with_changes=sum(v["changed_vertices"]>0 for v in vals),
                    changed_vertices=sum(v["changed_vertices"] for v in vals),
                    gained=sum(v["gained"] for v in vals),damaged=sum(v["damaged"] for v in vals))
        for target in (global_modes,("local",)):
            risk=fit_risk(source,target)
            estimates=[]
            if risk is not None:
                for r in calibration:
                    for name in target:
                        if r["outcomes"][name][0]["changed_vertices"]>0:
                            gain,damage=risk.predict(r["proposals"]["features"][name][None])[0].clip(0)
                            estimates.append(float(gain-2*damage))
            for cut in grid:
                selected=[choose(risk,r["proposals"],target,cut) if risk else "base" for r in calibration]
                score=[r["outcomes"][choice] for r,choice in zip(calibration,selected)]
                damage=sum(rr["damaged"] for rr,_ in score)
                prior=sum(rr["prior"] for rr,_ in score)
                flags={}
                for tag in baseline_tags:
                    cards_one=[g[tag] for _,g in score]
                    flags[tag]={"unqualified_anchors":sum(not v["anchor_ok"] for v in cards_one)}
                    for domain in ("lumbar","full"):
                        fields=[c[domain] for c in cards_one]
                        flags[tag][domain]={k:sum(g[k] for g in fields) for k in (
                            "lost","prior_shared","lost_shared","lost_off_support","new","old_supported","new_supported")}
                row["cutoffs"].append(dict(branch="local" if target==("local",) else "global",ridge_fitted=risk is not None,
                       cut=cut if np.isfinite(cut) else None,potential_utility=[min(estimates),max(estimates)] if estimates else None,
                       n_positive_estimates=sum(x>0 for x in estimates),applied=sum(x!="base" for x in selected),
                       gained=sum(rr["gained"] for rr,_ in score),damaged=damage,prior=prior,
                       joint_99_gate=100*damage<=prior,legacy_gate=gate(score),comparators=flags))
        results.append(row)
    json_out(args.output/"inner_rejection_audit.json",dict(outer_predictions_opened=0,folds=results))
