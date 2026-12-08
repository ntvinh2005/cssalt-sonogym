"""Number JH-R2 with the archived measured V13.5-A candidate and ranking path."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import json_value, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v13_data import reference_data
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v131_run import case_context, cluster_score, qualified_anchor
from .stage1_landmark_v134a_evaluate import paired_targets, perfect_mask, score, summary
from .stage1_landmark_v134a_rules import propagate
from .stage1_landmark_v134b_data import fold_members
from .stage1_landmark_v134b_priors import level_counts, overview, per_arm, read_cache
from .stage1_landmark_v134b_rules import Numbering
from .stage1_landmark_v134b_run import config, scores_from_counts, label_map
from .stage1_landmark_v135a_rank import differences, fit, raw_order, scale_for, with_utilities
from .stage1_landmark_v135a_run import scene_pool
from .stage1_landmark_v138_graph import ARM, cohorts, items

METHOD = "S5-K50"
POLICIES = ((0.,"cautious"),(.25,"cautious"),(.75,"cautious"))


def archived_actor(folder,sid):
    freeze=sealed(folder/"actor_freeze.json")
    check(folder/"configuration.json",freeze["configuration_sha256"])
    path=folder/"actor"/f"{sid}.json"
    check(path,freeze["actors"][sid])
    return sealed(path)


def release(root,version):
    return root/f"stage1-model-b-v13-{version}-20261208"


def head_choice(root,index,arm="JH",method=METHOD):
    setup=sealed(release(root,"5a")/f"fold-{index}"/"configuration.json")
    selected=setup["choices"][arm][method]
    return setup["heads"][arm][method][selected["key"]], selected["confidence"]


def measured(out,sid,representation=ARM):
    folder=out/"graph"/sid
    a=sealed(folder/"actor.json")
    check(folder/"descriptors.json",a["descriptors_sha256"])
    return sealed(folder/"descriptors.json")[representation]


def training_records(out,archive,ids,representation=ARM):
    source=read_cache(archive,ids,with_reference=True)
    records={}
    for sid,(_,ref) in source.items():
        local=sealed(out/"graph"/sid/"evaluation.json")["fitting"]
        records[sid]=({representation:measured(out,sid,representation)},{**ref,**local})
    return records


def priors(records,representation=ARM):
    return per_arm(records,representation,overview(records),config()[0])


def cached_pools(folder, ids, out, fitted, representation=ARM):
    path=folder/"pools.json"
    if path.with_suffix(".sha256").exists():
        data=sealed(path)
        if data["prior"]!=json_value(fitted) or set(data["pools"])!=set(ids):
            raise ValueError("Cached numbering priors or anatomy scope differ")
        return data["pools"]
    pools={}
    for sid in ids:
        n,pool=scene_pool(measured(out,sid,representation),fitted,config())
        pools[sid]=pool
        n.clear()
    receipt(path,{"prior":fitted,"pools":pools})
    return sealed(path)["pools"]


def fitting_head(records,pools,penalty,representation=ARM):
    prefs={sid:{"real":[differences(with_utilities(pools[sid],r,representation),cap=96)]}
           for sid,(_,r) in records.items()}
    return fit(prefs,penalty,0.)


def scope(root, out, role, index):
    archive, inventory, groups=cohorts(root)
    if role=="D28":
        split=inventory["folds"][index]
        return archive,split["fit"],split["validation"],out/f"fold-{index}",f"fold-{index}"
    return archive,groups["D28"],groups[role],out/"historical"/role,f"locked/{role}"


def direct_heads(root,index):
    if index is not None:
        return head_choice(root,index)
    choices=[head_choice(root,i) for i in range(4)]
    head={**choices[0][0],
          "coefficients":np.mean([v[0]["coefficients"] for v in choices],axis=0).tolist()}
    votes=Counter(v[1] for v in choices)
    return head,min(votes,key=lambda v:(-votes[v],v))


def predominant_policy(root,out,index,representation=ARM):
    if index is None:
        choices=[sealed(out/f"fold-{i}/S2/configuration.json")["policy"] for i in range(4)]
        votes=Counter(tuple(x) for x in choices)
        return min(votes,key=lambda k:(-votes[k],k)),[]
    archive,inventory,_=cohorts(root)
    fitting=inventory["folds"][index]["fit"]
    archived=config()[3]
    penalty=float(head_choice(root,index,"JH","S2")[0]["penalty"])
    splits=fold_members(fitting,inventory["groups"],archived["fold_seed"]+index+1,archived["inner_folds"])
    totals={p:[] for p in POLICIES}
    for j,split in enumerate(splits):
        fit_ids,valid=split["fit"],split["validation"]
        records=training_records(out,archive,fit_ids,representation)
        prior=priors(records,representation)
        folder=out/f"fold-{index}/inner-{j}"
        pool=cached_pools(folder,fit_ids+valid,out,prior,representation)
        head=fitting_head(records,pool,penalty,representation)
        margin=scale_for([pool[s] for s in fit_ids],head)
        predictions={}
        for sid in valid:
            n=Numbering(measured(out,sid,representation),prior,*config())
            ranking=raw_order(pool[sid],head)
            predictions[sid]=[label_map(n.apply(ranking,[],fraction*margin,kind))
                              for fraction,kind in POLICIES]
            n.clear()
        receipt(folder/"actor.json",{"predictions":predictions,"fit":fit_ids,"validation":valid,
                                     "head":head,"margin":margin})
        for sid,preds in sealed(folder/"actor.json")["predictions"].items():
            counts=sealed(out/"graph"/sid/"evaluation.json")["fitting"]["counts"][representation]
            q=read_cache(archive,[sid],with_reference=True)[sid][1]["qualified_targets"]
            for policy,pred in zip(POLICIES,preds,strict=True):
                c,a=scores_from_counts(pred,counts)
                totals[policy].append((c,a,q))
    def key(values):
        return (sum(a>0 for c,a,q in values),-sum(c<.20*q for c,a,q in values),
                np.mean([c/q for c,a,q in values]))
    chosen=max(POLICIES,key=lambda p:key(totals[p]))
    return chosen,[{"policy":p,"outcomes":totals[p]} for p in POLICIES]


def generate(root,out,role,index,method, *, representation=ARM):
    archive,fit_ids,valid,folder,previous=scope(root,out,role,index)
    if set(fit_ids)&set(valid):
        raise ValueError("Anatomy leakage")
    base_folder=folder
    folder=folder/method
    if (folder/"evaluation.sha256").exists():
        return
    if method=="S2" and representation==ARM:
        gate=sealed(out/"transfer_decision.json")
        if not gate["refit"]:
            raise PermissionError("The transfer decision did not justify a local measured-only refit")
        prior=sealed(base_folder/"transfer/configuration.json")["prior"] if role=="D28" else priors(
               training_records(out,archive,fit_ids,representation))
        records=training_records(out,archive,fit_ids,representation)
    else:
        records=training_records(out,archive,fit_ids,representation)
        prior=priors(records,representation)
    pool=cached_pools(base_folder,fit_ids+valid,out,prior,representation)
    if method=="S2":
        penalty=float(head_choice(root,index,"JH","S2")[0]["penalty"]) if index is not None else Counter(
                      float(head_choice(root,i,"JH","S2")[0]["penalty"]) for i in range(4)).most_common(1)[0][0]
        head=fitting_head(records,pool,penalty,representation)
        policy,trials=predominant_policy(root,out,index,representation)
    else:
        head,conf=direct_heads(root,index)
        frac,kind=conf.split("/")
        policy,trials=(float(frac),kind),[]
    unit=scale_for([pool[s] for s in fit_ids],head)
    receipt(folder/"configuration.json",{"method":method,"representation":representation,"fit":fit_ids,"validation":valid,"prior":prior,
                                            "head":head,"policy":policy,"inner_trials":trials,"margin_unit":unit,
                                            "source":previous})
    hashes={}
    for sid in valid:
        n=Numbering(measured(out,sid,representation),prior,*config())
        ranking=raw_order(pool[sid],head)
        _,alignments=n.candidates("local")
        prediction=n.apply(ranking,alignments,float(policy[0])*unit,policy[1])
        complete=[propagate(h,n.by_id,n.prior,n.cfg,n.extent,True) for h in ranking]
        path=folder/"actor"/f"{sid}.json"
        receipt(path,{"numbering":prediction,"raw":[h["labels"] for h in ranking],"propagated":complete})
        hashes[sid]=file_sha256(path)
        n.clear()
    receipt(folder/"actor_freeze.json",{"actors":hashes,"configuration_sha256":file_sha256(folder/"configuration.json")})
    results={}
    old_folder=release(root,"6b")/previous
    existing=sealed(old_folder/"evaluation.json")["cases"]
    for sid,row,scene,clouds,args in items(root,archive,role,valid):
        actor=archived_actor(folder,sid)
        g=out/"graph"/sid
        check(g/"prediction.npz",sealed(g/"actor.json")["prediction_sha256"])
        cloud=npz(g/"prediction.npz")
        ref=reference_data(args)
        oracle=perfect_mask(cloud,ref)
        check(g/"perfect.npz",sealed(g/"evaluation.json")["oracle"]["sha256"])
        with np.load(g/"perfect.npz",allow_pickle=False) as stored:
            np.testing.assert_array_equal(stored["vertex_index"],oracle.indices)
            np.testing.assert_array_equal(stored["oracle_correct_mask"],oracle.mask)
        xyz,_=case_context((sid,row,scene,clouds,args),config()[1])
        edge=qualified_anchor(xyz,ref,config()[1])
        result=score(cloud,actor["numbering"],ref,cluster_score(cloud,ref),edge,oracle)
        new=maps(cloud,actor["numbering"])[0]
        actual=oracle.target&(new==ref["owner"])
        original=archived_actor(old_folder,sid)
        transitions={}
        arrays={"vertex_index":oracle.indices,"target":oracle.target,"owner":np.where(oracle.target,ref["owner"],0),
                representation:new,"membership":cloud["membership"]}
        for a in ("JH","R2"):
            old=maps(clouds[a],original[a]["rules"]["E0"])[0]
            before=oracle.target&(old==ref["owner"])
            if before.sum()!=existing[sid][a]["scores"]["E0"]["domains"]["target_semantic"]["correct"]:
                raise ValueError("Archived comparison differs at original indices")
            transitions[a]={"preserved":int(np.sum(before&actual)),"damaged":int(np.sum(before&~actual)),
                            "gained":int(np.sum(actual&~before))}
            arrays[a]=old
        counts={str(i):v for i,v in level_counts(cloud,ref).items()}
        correct=lambda h:scores_from_counts(h,counts)[0]
        results[sid]={"score":result,"transitions":transitions,"predicted_anchor":actor["numbering"]["anchor"],
                      "pool":max(map(correct,actor["raw"]),default=0),
                      "propagated_pool":max(map(correct,actor["propagated"]),default=0),
                      "raw_top":correct(actor["raw"][0]) if actor["raw"] else 0,
                      "count_candidates":len(actor["raw"])}
        dest=folder/"evaluator"/f"{sid}.npz"
        dest.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest,**arrays)
        print("Measured numbering",role,sid,method,int(actual.sum()),flush=True)
    if set(results)!=set(valid):
        raise ValueError("Unexpected numbered anatomy set")
    receipt(folder/"evaluation.json",{"cases":results,"actor_freeze":file_sha256(folder/"actor_freeze.json")})


def combine(root,out,method):
    old=sealed(release(root,"6b")/"development.json")["cases"]
    records={}
    for i in range(4):
        data=sealed(out/f"fold-{i}/{method}/evaluation.json")["cases"]
        if records.keys()&data.keys():
            raise ValueError("Overlapping outer predictions")
        records.update(data)
    derived={s:r["score"] for s,r in records.items()}
    result=summary(derived)
    if result["domains"]["target_semantic"]["qualified"]!=34023:
        raise ValueError("D28 target denominator changed")
    baselines={a:{s:r[a]["scores"]["E0"] for s,r in old.items()} for a in ("R2","JH")}
    paired={a:paired_targets(derived,m,draws=10000,seed=6138) for a,m in baselines.items()}
    damages={a:sum(r["transitions"][a]["damaged"] for r in records.values()) for a in baselines}
    return records,result,paired,damages


def decision(root,out,method):
    records,result,paired,damages=combine(root,out,method)
    target=result["domains"]["target_semantic"]
    old=sealed(release(root,"6b")/"development.json")["summaries"]["R2"]["E0"]["summary"]
    base=old["domains"]["target_semantic"]
    pass_preservation=(damages["R2"]<=.01*base["correct"] and
                       all(result["structures"][k]>=old["structures"][k] for k in ("numbered_50","numbered_75")) and
                       all(result["reliability"][k]<=old["reliability"][k] for k in ("below_20","complete_abstention")))
    flags=result["engineering"]["pass"]
    sufficient=(target["correct"]>base["correct"] and pass_preservation and flags and
                target["overall_accuracy_anatomy_macro"]>base["overall_accuracy_anatomy_macro"])
    receipt(out/("transfer_decision.json" if method=="transfer" else "refit_decision.json"),
            {"summary":result,"paired":paired,"damage":damages,"preservation_pass":pass_preservation,
             "engineering_pass":flags,"refit":not sufficient if method=="transfer" else False,
             "method":method,"promote":sufficient})
    print("D28",method,target["correct"],target["assigned"],damages,sufficient,flush=True)


def history(root,out):
    gate=sealed(out/"transfer_decision.json")
    optional=["S2"] if gate["refit"] else []
    if optional:
        path=out/"refit_decision.json"
        if not path.exists():
            decision(root,out,"S2")
    receipt(out/"historical_lock.json",{"methods":["transfer",*optional],
                "transfer_decision_sha256":file_sha256(out/"transfer_decision.json"),
                "refit_decision_sha256":file_sha256(out/"refit_decision.json") if optional else None})
    for role in ("calibration","retrospective"):
        for method in ["transfer",*optional]:
            generate(root,out,role,None,method)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("fold","decision","historical"))
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--method",choices=("transfer","S2"),default="transfer")
    p.add_argument("--index",type=int,choices=range(4))
    a=p.parse_args()
    if a.mode=="fold":
        generate(a.root,a.out,"D28",a.index,a.method)
    elif a.mode=="decision":
        decision(a.root,a.out,a.method)
    else:
        history(a.root,a.out)
