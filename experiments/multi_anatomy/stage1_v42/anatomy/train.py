"""Fit geometry and fragment relation models and seal nested risk decisions."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
import torch
from torch.nn import functional as F

from experiments.multi_anatomy.stage1_v39.structure.archives import arrays,digest,index_for,preservation,score,sealed,verified_arrays
from experiments.multi_anatomy.stage1_v40.sacrum_transition.train import csv_out,json_out
from .decode import candidate,incumbent_attachment,local
from .relations import Relations,fragments,geometry,labeled_pairs

BASELINES=("E0-S1","E0-original","Official-original")
MODES=("geo","joint","grouping","attachment","local")
GRID=(0.,5.,10.,20.,40.,80.,np.inf)
EPOCHS=40
SEED=420200


@dataclass
class Record:
    actor: dict
    frag: object
    path: Path
    sha: str
    target: object
    input_root: Path
    mode: str


def load(root,case,actor_cards,supervision_cards=None,mode="historical",labels_root=None):
    path=root/"actor"/f"{case}.npz"
    wanted=("xyz","part","side","incumbent_levels","membership","vertex","anchor_valid","anchor_xyz_world",
            "anchor_uncertainty_mm","vertex_confidence","vertex_lanes","vertex_observations")
    with np.load(path,allow_pickle=False) as z:
        actor={key:z[key] for key in wanted}
    sha=digest(path)
    if sha!=actor_cards[case]["actor_sha256"]:
        raise ValueError("Immutable actor hash mismatch")
    f=fragments(actor)
    target=None
    if supervision_cards is not None:
        if mode=="clean":
            path_data=labels_root/"supervision"/case/"reference.npz"
            label_card=supervision_cards[case]
            sha_label=label_card["reference_sha256"]
            if label_card["actor_sha256"]!=actor_cards[case]["measured_sha256"]:
                raise ValueError("Clean upstream labels and measurements differ")
        else:
            path_data=root/"supervision"/f"{case}.npz"
            sha_label=supervision_cards[case]["supervision_sha256"]
        if digest(path_data)!=sha_label:
            raise ValueError("Immutable relation target hash mismatch")
        with np.load(path_data,allow_pickle=False) as sup:
            if mode=="clean":
                np.testing.assert_array_equal(sup["vertex"],actor["vertex"])
                owner,part=sup["owner"],sup["part"]
                target=np.where(np.isin(owner,(1,2,3,4,5)) & np.isin(part,(0,1,2)),owner,-1)
            else:
                target=sup["target"]
        if target.shape!=actor["part"].shape:
            raise ValueError("Relation labels and measured fragments are misaligned")
    return Record(actor,f,path,sha,target,root,mode)


class Bank:
    def __init__(self,root,fold,fit,stage,excluded,clean,labels_root):
        self.root=root
        self.mode="clean" if clean else "historical"
        self.labels_root=labels_root
        self.actor=json.loads((root/"actor_manifest.json").read_text())
        self.actor=self.actor.get("cases",self.actor)
        self.labels=json.loads((labels_root/"supervision_manifest.json").read_text())
        self.labels=self.labels.get("cases",self.labels)
        self.members=set(fit)|set(excluded)
        if not self.members<=set(self.actor) or not self.members<=set(self.labels):
            raise ValueError("A frozen anatomy is missing from the candidate bank")
        if clean:
            card=json.loads((root/"ancestry.json").read_text())
            blocked=set(excluded) if stage!="outer" else set()
            protected=blocked|set(fold["test"])|set(fold["validation"])
            roster=set(fold["fit"])
            if (set(card["outer_fit"])!=roster or set(card["outer_test"])!=set(fold["test"]) or
                set(card["validation"])!=set(fold["validation"]) or set(card["excluded_source"])!=blocked or
                set(fit)!=roster-blocked or not card["fit_ancestry_recursively_excludes_test_and_case"]):
                raise ValueError("Bank ancestry does not match the frozen role partition")
            for case in self.members:
                row=self.actor[case]
                if row!=card["cases"][case] or set(row["upstream_fit"]) & (protected|{case}):
                    raise ValueError("Ancestor training includes own, outer or inner held anatomy")
                if self.labels[case]["actor_sha256"]!=row["measured_sha256"]:
                    raise ValueError("Actor and evaluator share different observed point ancestry")

    def record(self,case,training=False):
        if case not in self.members:
            raise ValueError("Unapproved anatomy for current partition")
        return load(self.root,case,self.actor,self.labels if training else None,self.mode,self.labels_root)


def folded_banks(args,fold,stage,fit,excluded):
    clean=args.profile=="clean"
    root=args.cache if not clean else args.cache/f"fold-{fold}"/stage
    return Bank(root,args.folds_by_index[fold],fit,stage,excluded,clean,args.cache)


def fitted_priors(records):
    spacing,gaps=[],[]
    for r in records:
        x=r.actor["xyz"][:,0]
        y=r.target
        ax=measured_anchor(r.actor)
        where={i:np.median(x[y==i]) for i in range(1,6) if (y==i).sum()>=12}
        spacing.extend(where[k+1]-where[k] for k in range(1,5)
                       if k in where and k+1 in where and 12.<=where[k+1]-where[k]<=55.)
        if np.isfinite(ax) and 5 in where and 4.<=ax-where[5]<=65.:
            gaps.append(ax-where[5])
    return float(np.median(gaps)) if gaps else 25.,float(np.median(spacing)) if spacing else 30.


def fit_model(output,records,fit_ids,embeddings,seed,device):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    run=output/("joint" if embeddings else "geo")
    run.mkdir(parents=True,exist_ok=True)
    if (run/"checkpoint.pt").exists():
        resume=json.loads((run/"fit.json").read_text())
        checkpoint=run/"checkpoint.pt"
        if resume["fit_ids"] != fit_ids or resume["seed"] != seed or digest(checkpoint)!=resume["checkpoint_sha256"]:
            raise ValueError("Fit resume provenance mismatch")
        model=Relations(embeddings).to(device)
        model.load_state_dict(torch.load(checkpoint,weights_only=True,map_location=device))
        return model.eval()
    supervised=[]
    positives=np.zeros(2)
    pairs=0
    for r in records:
        edge,y=labeled_pairs(r.frag,r.target)
        if not len(edge):
            continue
        g=geometry(r.frag,edge)
        positives+=y.sum(axis=0)
        pairs+=len(edge)
        supervised.append(tuple(torch.from_numpy(v).to(device) for v in (edge,y,g,r.frag.cloud)))
    if not supervised or (positives==0).any():
        raise ValueError("No qualified positives and hard negatives in this training partition")
    weights=torch.as_tensor((pairs-positives)/positives,dtype=torch.float32,device=device)
    model=Relations(embeddings).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
    logs=[]
    for epoch in range(EPOCHS):
        losses=[]
        for k in rng.permutation(len(supervised)):
            e,y,g,cloud=supervised[k]
            ids=rng.choice(len(e),size=128,replace=len(e)<128)
            opt.zero_grad(set_to_none=True)
            output_=model(g[ids],cloud,e[ids])
            loss=F.binary_cross_entropy_with_logits(output_,y[ids],pos_weight=weights)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite relation loss")
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        logs.append(float(torch.stack(losses).mean()))
    path=run/"checkpoint.pt"
    torch.save(model.state_dict(),path)
    json_out(run/"fit.json",dict(seed=seed,fit_ids=fit_ids,checkpoint_sha256=digest(path),
             final_epoch=EPOCHS,updates=EPOCHS*len(supervised),sampled_pairs=128*EPOCHS*len(supervised),
             open_training_anatomies=len(records),eligible_training_anatomies=len(supervised),
             qualified_pairs=pairs,positive_labels=positives.astype(int).tolist(),loss=logs))
    return model.eval()


@torch.no_grad()
def logits_for(model,f,device):
    edges=np.column_stack(np.triu_indices(len(f.vertices),1))
    result=[]
    for e in np.array_split(edges, max(1,(len(edges)+1023)//1024)):
        result.append(model(torch.from_numpy(geometry(f,e)).to(device),
                            torch.from_numpy(f.cloud).to(device),torch.from_numpy(e).to(device)).cpu().numpy())
    return np.concatenate(result,axis=0)


def measured_anchor(actor):
    ax=np.asarray(actor["anchor_xyz_world"])
    if not bool(actor["anchor_valid"]) or ax.shape!=(3,) or not np.isfinite(ax).all():
        return np.nan
    return float(ax[0])


def reference_levels(actor,mapped,baseline):
    result=baseline.copy()
    measured=np.isin(actor["part"],(0,1,2))
    result[measured]=mapped[measured]
    return result


def hypotheses(r,geometry_net,embedding_net,prior,device):
    actor=r.actor
    base=actor["incumbent_levels"]
    anchor=measured_anchor(actor)
    prior_gap,step=prior
    uncertainty=float(actor["anchor_uncertainty_mm"])
    uv=logits_for(geometry_net,r.frag,device)
    ev=logits_for(embedding_net,r.frag,device)
    geo,geo_margin,_=candidate(r.frag,uv,anchor,prior_gap,step,uncertainty)
    mixed,margin,used=candidate(r.frag,ev,anchor,prior_gap,step,uncertainty)
    attachment=incumbent_attachment(actor,base,anchor,prior_gap,step)
    valid5=(base==5)&np.isin(actor["part"],(0,1,2))
    locked=prior_gap+float(np.median(actor["xyz"][valid5,0])) if valid5.any() and np.isfinite(anchor) else np.nan
    locked_grouping,group_margin,_=candidate(r.frag,ev,locked,prior_gap,step,uncertainty)
    pred={"geo":reference_levels(actor,geo,base),"joint":reference_levels(actor,mixed,base),
          "grouping":reference_levels(actor,locked_grouping,base),"attachment":attachment}
    # A missing physical anchor or unresolved optimizer leaves the incumbent untouched.
    if not np.isfinite(anchor) or used==0:
        pred={method:base.copy() for method in pred}
    if not np.isfinite(locked):
        pred["grouping"]=base.copy()
    local_eligibility={}
    pred["local"]=local(pred["joint"],base,actor,anchor,local_eligibility)
    vectors={}
    for mode,level in pred.items():
        changed=level!=base
        centroid=[]
        for rank in range(1,6):
            use=(level==rank)&np.isin(actor["part"],(0,1,2))
            if use.any():
                centroid.append(float(np.median(actor["xyz"][use,0])))
        spacings=np.diff(centroid)
        disagreement=np.abs(ev-uv).mean() if len(ev) else 0.
        gap_error=abs(anchor-prior_gap-centroid[-1]) if centroid and np.isfinite(anchor) else 100.
        mode_bits=[float(mode==m) for m in MODES]
        vectors[mode]=np.asarray([*mode_bits,len(r.frag.vertices),uncertainty,gap_error,
                float(changed.mean()) if len(changed) else 0.,np.log1p(changed.sum()),
                float((level<=0).mean()) if len(level) else 1.,np.mean(abs(spacings-step)) if len(spacings) else 50.,
                disagreement,geo_margin if mode=="geo" else group_margin if mode=="grouping" else margin,
                float(actor["vertex_confidence"][changed].mean()) if changed.any() else 0.])
    return {"levels":pred,"features":vectors,"base":base,"local_eligibility":local_eligibility}


def refs_for(args,r,case):
    a=r.actor
    ref,card=verified_arrays(args.reference/f"{case}.npz","reference_sha256")
    ix=index_for(a["xyz"],ref)
    if r.mode=="historical":
        np.testing.assert_array_equal(ix,ref["E0_fixed_index"])
        np.testing.assert_array_equal(a["vertex"],ref["E0_vertex_index"])
    lst=args.basemaps[case]
    folder=Path(lst).parents[1].name
    historical={}
    exact_anchor=r.mode=="historical"
    if not exact_anchor and bool(a["anchor_valid"]):
        legacy_xyz, legacy_stamp=verified_arrays(Path(lst).with_suffix(".npz"))
        anchor=legacy_stamp["records"][0].get("anchor")
        if anchor and anchor.get("valid") and anchor.get("anchor_xyz") is not None:
            world=np.asarray(anchor["anchor_xyz"])*np.array([-1.,1.,1.])
            exact_anchor=np.array_equal(world,a["anchor_xyz_world"]) and np.array_equal(legacy_xyz["xyz_mm"],a["xyz"])
    for name in BASELINES:
        prev,_=verified_arrays(args.shared/"sonogym-v32"/"inventory"/folder/case/f"{name}.npz")
        seen,_,correct=score(prev,prev["levels"][0],index_for(prev["xyz_mm"],ref),ref)
        historical[name]=(seen,correct,bool(exact_anchor and args.guards[case][name]["anchor_ok"]))
    return ref,card,ix,historical


def score_actor(actor,level,index,ref):
    if len(level):
        return score(actor,level,index,ref)
    empty=np.zeros(len(index),dtype=bool)
    return empty,(empty,empty,empty),empty


def score_card(context,actor,baseline,current):
    ref,card,index,historical=context
    lum=ref["part"]<3
    seen,fields,truth=score_actor(actor,current,index,ref)
    _,_,old=score_actor(actor,baseline,index,ref)
    gain=int((truth&~old&lum).sum())
    damage=int((old&~truth&lum).sum())
    joint=int((truth&lum).sum())
    assert joint-int((old&lum).sum())==gain-damage
    fpart,flevel,fside=fields
    missing=(lum&~seen).sum()
    part_error=(lum&seen&~fpart).sum()
    side_error=(lum&seen&fpart&~fside).sum()
    level_error=(lum&seen&fpart&fside&~flevel).sum()
    assert int(missing+part_error+side_error+level_error)==int(lum.sum())-joint
    unnumbered=int((seen&lum&(current[index.clip(min=0)]<=0)).sum()) if len(current) else 0
    # Side and anatomical part are the same verified measurements in candidate and control.
    row=dict(cohort=card["cohort"],joint=joint,den=int(lum.sum()),matched=int((seen&lum).sum()),
             full=int(truth.sum()),full_den=len(lum),gained=gain,damaged=damage,retained=int((old&truth&lum).sum()),
             prior=int((old&lum).sum()),changed_vertices=int((current!=baseline).sum()),
             unnumbered=unnumbered,part_errors=int(part_error),side_errors=int(side_error),level_errors=int(level_error),
             compared_part=int((fields[0]&lum).sum()),compared_level=int((fields[1]&lum).sum()),
             compared_side=int((fields[2]&lum).sum()))
    guards={name:preservation(truth,seen,pr,seen_prev,lum,anchor_ok)
            for name,(seen_prev,pr,anchor_ok) in historical.items()}
    return row,guards


def calibrate(model,calibration,choices,require_history=True):
    result=[]
    for cut in GRID:
        picked=[choose(model,r["proposals"],choices,cut) for r in calibration]
        rows=[r["outcomes"][which][0] for r,which in zip(calibration,picked)]
        safe=sum(q["damaged"] for q in rows)*100<=sum(q["prior"] for q in rows)
        if require_history:
            safe &= historical_gate([r["outcomes"][which] for r,which in zip(calibration,picked)])
        altered=sum(q["changed_vertices"]>0 for q in rows)
        net=sum(q["gained"]-q["damaged"] for q in rows)
        if safe and altered and net>0:
            result.append((net,-sum(q["damaged"] for q in rows),cut))
    return max(result)[-1] if result else np.inf


def choose(model,proposals,choices,threshold):
    best=("base",threshold,0)
    for method in choices:
        if np.array_equal(proposals["levels"][method],proposals["base"]):
            continue
        if model is None:
            # The prespecified monotone geometric comparator uses only physical fit and changed extent.
            v=proposals["features"][method]
            value=40.-v[7]-v[11]-2*v[9]-.10*v[5]
        else:
            gain,damage=model.predict(proposals["features"][method][None])[0].clip(0)
            value=gain-2*damage
        changed=int((proposals["levels"][method]!=proposals["base"]).sum())
        if value>best[1] or (value==best[1] and value>threshold and changed<best[2]):
            best=method,value,changed
    return best[0]


def fit_risk(rows,modes):
    features,y=[],[]
    for record in rows:
        for mode in modes:
            row=record["outcomes"][mode][0]
            if row["changed_vertices"]==0:
                continue
            features.append(record["proposals"]["features"][mode])
            y.append([row["gained"],row["damaged"]])
    if not features:
        return None
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(),Ridge(alpha=10.)).fit(features,y)


def cards(args,bank,keys,nets,prior):
    rows=[]
    for case in keys:
        r=bank.record(case)
        generated=hypotheses(r,*nets,prior,args.device)
        context=refs_for(args,r,case)
        outcomes={m:score_card(context,r.actor,generated["base"],v)
                  for m,v in {"base":generated["base"],**generated["levels"]}.items()}
        rows.append(dict(case=case,proposals=generated,outcomes=outcomes))
    return rows


def fit_pair(args,destination,bank,ids,seed):
    seen=[bank.record(k,training=True) for k in ids]
    prior=fitted_priors(seen)
    nets=[fit_model(destination,seen,ids,emb,seed,args.device) for emb in (False,True)]
    return nets,prior


def fold_run(args,fold):
    index=fold["fold"]
    destination=args.output/f"fold-{index}"
    destination.mkdir(parents=True,exist_ok=True)
    inner=[sorted(fold["fit"])[j::4] for j in range(4)]
    test=set(fold["test"])
    oof=[]
    for group,held in enumerate(inner):
        ids=sorted(set(fold["fit"])-set(held))
        bank=folded_banks(args,index,f"inner-{group}",ids,held)
        nets,priors=fit_pair(args,destination/f"inner-{group}",bank,ids,SEED+index)
        oof.extend(cards(args,bank,held,nets,priors))
    global_modes=MODES[:-1]
    global_risk=fit_risk(oof,global_modes)
    risk=global_risk
    fit=sorted(fold["fit"])
    bank=folded_banks(args,index,"outer",fit,fold["validation"]+fold["test"])
    nets,prior=fit_pair(args,destination/"outer",bank,fit,SEED+index)
    valid=cards(args,bank,fold["validation"],nets,prior)
    diagnostic=None
    if args.profile=="clean":
        from .pointnet import fit as fit_pointnet, infer as pointnet_infer

        diagnostic=fit_pointnet(bank,fold,args.device,destination)
    cutoff=calibrate(risk,valid,global_modes) if risk is not None else np.inf
    use_local=not np.isfinite(cutoff)
    modes=("local",) if use_local else global_modes
    local_risk=fit_risk(oof,("local",)) if use_local else None
    if use_local:
        risk=local_risk
        if risk is not None:
            cutoff=calibrate(risk,valid,modes)
    relaxed_cut=np.inf
    relaxed_modes=modes
    relaxed_risk=None
    if args.profile=="clean":
        relaxed_modes=global_modes
        relaxed_risk=global_risk
        if relaxed_risk is not None:
            relaxed_cut=calibrate(relaxed_risk,valid,relaxed_modes,require_history=False)
        if not np.isfinite(relaxed_cut):
            relaxed_modes=("local",)
            relaxed_risk=local_risk if use_local else fit_risk(oof,relaxed_modes)
            if relaxed_risk is not None:
                relaxed_cut=calibrate(relaxed_risk,valid,relaxed_modes,require_history=False)
    geom_cutoff=calibrate(None,valid,("geo","attachment"))
    if risk is not None:
        import joblib
        joblib.dump(risk,destination/"risk.joblib")
    record=dict(fold=fold,inner_groups=inner,priors=prior,validation_changed={m:sum(r["outcomes"][m][0]["changed_vertices"]>0 for r in valid) for m in MODES},
                cutoff=cutoff if np.isfinite(cutoff) else None,global_rejected_local_fit=use_local,
                geometry_cutoff=geom_cutoff if np.isfinite(geom_cutoff) else None,
                risk=digest(destination/"risk.joblib") if risk is not None else None,
                local_validation={k:sum(r["proposals"]["local_eligibility"][k] for r in valid) for k in valid[0]["proposals"]["local_eligibility"]},
                source_profile=args.profile,retention_only_diagnostic_cutoff=relaxed_cut if np.isfinite(relaxed_cut) else None)
    json_out(destination/"lock.json",record)
    for case in sorted(test):
        r=bank.record(case)
        pred=hypotheses(r,*nets,prior,args.device)
        names={"always":"joint","geometric":choose(None,pred,("geo","attachment"),geom_cutoff),
               "risk":choose(risk,pred,modes,cutoff) if risk is not None else "base"}
        if args.profile=="clean":
            names["risk_retention_only_diagnostic"]=choose(relaxed_risk,pred,relaxed_modes,relaxed_cut) if relaxed_risk is not None else "base"
        maps={"base":pred["base"],**pred["levels"]}
        if diagnostic is not None:
            maps["pointnet"]=pointnet_infer(diagnostic,r.actor,args.device)
        numpy_path=destination/f"{case}.npz"
        np.savez_compressed(numpy_path,**maps,**{key:maps[name] for key,name in names.items()})
        json_out(destination/f"{case}.json",dict(case=case,actor_sha256=r.sha,input_path=str(r.path),
                 candidate_hash=digest(numpy_path),selected=names,generated=len(pred["levels"]),
                 changed_candidates=sum(bool(np.any(a!=pred["base"])) for a in pred["levels"].values())))


def historical_gate(rows):
    config=json.loads(Path("experiments/multi_anatomy/stage1_model_b_v32/protocol.json").read_text())
    pct=config["preservation_percent"]
    for old_name in BASELINES:
        by_cohort={}
        for row,guards in rows:
            g=guards[old_name]
            old=g["old_lumbar"]
            j,den=row["joint"],row["den"]
            if not g["anchor_ok"] or 100*old>=config["catastrophe_percent"]*den>100*j:
                return False
            if 100*old>=config["strong_percent"]*den and 100*(old-j)>config["strong_loss_pp"]*den:
                return False
            by_cohort.setdefault(row["cohort"],[]).append(g)
        for cohort,group in by_cohort.items():
            for scope in ("lumbar","full"):
                r=[a[scope] for a in group]
                def total(field):
                    return sum(q[field] for q in r)
                off=total("lost_off_support")
                if 100*total("lost_shared")>(100-pct)*total("prior_shared"):
                    return False
                if 100*(total("lost_shared")+off)>(100-pct)*(total("prior_shared")+off):
                    return False
                if total("new_supported")<total("old_supported"):
                    return False
                if cohort!="D28" and total("new")-total("lost") < -config["historical_loss"]:
                    return False
    return True


def stats(items):
    counts=("joint","den","matched","full","full_den","gained","damaged","retained","prior",
            "changed_vertices","unnumbered","compared_part","compared_level","compared_side",
            "part_errors","side_errors","level_errors")
    total={k:sum(row[k] for row,_ in items) for k in counts}
    prior=np.array([r["prior"] for r,_ in items])
    value=np.array([r["joint"] for r,_ in items])
    den=np.array([r["den"] for r,_ in items])
    delta=(value-prior)/den
    loo=(delta.sum()-delta)/max(1,len(delta)-1)
    rng=np.random.default_rng(420841)
    resample=rng.integers(0,len(items),size=(10000,len(items)))
    low,high=np.quantile(delta[resample].mean(axis=1),(.025,.975))
    null=(rng.choice((-1,1),size=(10000,len(items)))*delta).mean(axis=1)
    p=(1+sum(abs(null)>=abs(delta.mean())-1e-12))/10001
    return dict(**total,net=total["gained"]-total["damaged"],retention=1-total["damaged"]/max(1,total["prior"]),
                macro=float((value/den).mean()),macro_delta=float(delta.mean()),ci=[float(low),float(high)],
                leave_one_out=[float(loo.min()),float(loo.max())],p_two_sided=float(p),
                worst_count_delta=int((value-prior).min()),below_20=int((5*value<den).sum()),
                missing=total["den"]-total["matched"],legacy_gate=historical_gate(items))


def score_phase(args,folds,reproduce_only=False):
    rows, guards, overlap=[],{},[]
    pointnet=json.loads((args.pointnet/"actor_seal.json").read_text()) if args.profile=="historical" else None
    for fold in folds:
        f=fold["fold"]
        directory=args.output/f"fold-{f}"
        bank=folded_banks(args,f,"outer",fold["fit"],fold["validation"]+fold["test"])
        for case in fold["test"]:
            r=bank.record(case)
            baseline=r.actor["incumbent_levels"]
            maps={"base":baseline}
            if not reproduce_only:
                hold=directory/f"{case}.npz"
                receipt=json.loads(hold.with_suffix(".json").read_text())
                if receipt["actor_sha256"]!=r.sha or receipt["candidate_hash"]!=digest(hold):
                    raise ValueError("Held weights or observations have changed between inference and scoring")
                maps=arrays(hold)
                np.testing.assert_array_equal(maps["base"],baseline)
            if pointnet is not None:
                check=pointnet[case]["centered"]
                v40path=args.v40_cache/"actor"/f"{case}.npz"
                predpath=Path(check["path"])
                if digest(v40path)!=check["actor_sha256"] or digest(predpath)!=check["prediction_sha256"]:
                    raise ValueError("Frozen PointNet archive changed")
                with np.load(v40path,allow_pickle=False) as a:
                    np.testing.assert_array_equal(a["xyz"],r.actor["xyz"])
                    for key in ("part","side","vertex"):
                        if key in a.files:
                            np.testing.assert_array_equal(a[key],r.actor[key])
                maps["pointnet"]=arrays(predpath)["clean"]
            context=refs_for(args,r,case)
            if "pointnet" in maps:
                ref,_,idx,_ = context
                _,_,correct=score_actor(r.actor,baseline,idx,ref)
                _,_,alt=score_actor(r.actor,maps["pointnet"],idx,ref)
                lum=ref["part"]<3
                gain=int((~correct&alt&lum).sum())
                harm=int((correct&~alt&lum).sum())
                overlap.append((gain,harm))
            for arm,pred in maps.items():
                row,pres=score_card(context,r.actor,baseline,pred)
                rows.append(dict(case=case,fold=f,arm=arm,**row))
                guards.setdefault(arm,[]).append((row,pres))
    summary={arm:stats(v) for arm,v in guards.items()}
    if not all(v["den"]==28138 and v["full_den"]==82788 for v in summary.values()):
        raise ValueError("The fixed comparison denominator changed")
    if args.profile=="historical":
        if summary["base"]["joint"]!=23272 or summary["pointnet"]["joint"]!=20113:
            raise ValueError("V34 and PointNet control counts do not reproduce")
    title="reproduction" if reproduce_only else "result"
    csv_out(args.output/(title+"_cases.csv"),rows)
    json_out(args.output/(title+".json"),dict(profile=args.profile,protocol_sha256=digest(args.protocol),arms=summary,
              pointnet_diagnostic=dict(unique_correct=sum(z[0] for z in overlap),damage=sum(z[1] for z in overlap),
                                       case_net_wins=sum(x>y for x,y in overlap),
                                       binwise_oracle=summary["base"]["joint"]+sum(z[0] for z in overlap))))
    print({arm:(z["joint"],z["gained"],z["damaged"]) for arm,z in summary.items()},flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("reproduce","fit","score","transfer","audit"))
    parser.add_argument("--profile",choices=("historical","clean"),required=True)
    for k in ("protocol","cache","output","v40_cache","pointnet","reference","shared","folds"):
        parser.add_argument("--"+k.replace("_","-"),dest=k,type=Path,required=True)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--policy-bank",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    p=json.loads(args.protocol.read_text())
    requested=p["anatomy"]
    if (requested["relation_epochs"]!=EPOCHS or requested["relation_seed_base"]!=SEED or
        requested["risk_ridge"]!=10 or tuple(requested["risk_cutoffs"][:-1])!=GRID[:-1]):
        raise ValueError("Executed recipe differs from V42 pinned protocol")
    if digest(args.folds)!=p["manifests"]["anatomy_outer_v40"]:
        raise ValueError("Frozen anatomy manifest digest mismatch")
    folds=json.loads(args.folds.read_text())
    args.folds_by_index={f["fold"]:f for f in folds}
    union=sum([a["test"] for a in folds],[])
    assert len(folds)==5 and len(union)==len(set(union))==44
    for r in folds:
        assert set(r["test"]+r["fit"]+r["validation"])==set(union)
        assert len(r["test"]+r["fit"]+r["validation"])==44
    archived=args.shared/"sonogym-v34"/"repair"
    if digest(archived/"actor_seal.json")!=p["manifests"]["historical_v34_actors"]:
        raise ValueError("Frozen V34 actor inventory digest mismatch")
    args.basemaps=sealed(archived/"actor_seal.json")["maps"]
    args.guards=sealed(archived/"actual_preservation.json")
    if set(args.basemaps)!=set(union):
        raise ValueError("Cases do not match the immutable domain")
    args.output.mkdir(parents=True,exist_ok=True)
    if args.phase=="fit":
        for fold in folds:
            print("V42 fragment fold",fold["fold"],flush=True)
            fold_run(args,fold)
    elif args.phase=="audit":
        from .audit import diagnostic

        diagnostic(args,folds,folded_banks,fitted_priors,cards,fit_risk,choose,historical_gate,GRID,BASELINES,MODES)
    elif args.phase=="transfer":
        if args.profile!="clean" or args.policy_bank is None or args.output==args.policy_bank:
            raise ValueError("Transfer requires new output and a frozen clean policy source")
        from .transfer import replay

        for fold in folds:
            bank=folded_banks(args,fold["fold"],"outer",fold["fit"],fold["validation"]+fold["test"])
            replay(args,fold,bank,hypotheses,choose)
    else:
        score_phase(args,folds,reproduce_only=args.phase=="reproduce")


if __name__=="__main__":
    main()
