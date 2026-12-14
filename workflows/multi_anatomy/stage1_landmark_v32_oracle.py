"""Fixed-domain masks and exact whole-map preservation-constrained selection."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v29_evaluate import reference
from .stage1_landmark_v29_metrics import compare_fixed, diagnostics, fields
from .stage1_landmark_v30_evaluate import fixed_cluster_level
from .stage1_landmark_v31_evaluate import fixed_index, native_lumbar
from .stage1_landmark_v81_data import emit,receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v32_inventory import MODES,ORIGINAL

BASELINES=("E0-S1","E0-original","Official-original")
SCOPES=("full","lumbar")


def scores_against(good,seen,old,old_seen,lumbar):
    common=seen&old_seen
    result={}
    for scope,take in zip(SCOPES,(np.ones_like(lumbar),lumbar),strict=True):
        shared=take&common
        result[scope]={"prior_shared":int((old&shared).sum()),
            "lost_shared":int((old&~good&shared).sum()),
            "lost_off_support":int((old&take&~seen).sum()),
            "old_supported":int((old_seen&take).sum()),"new_supported":int((seen&take).sum()),
            "new":int((good&~old&take).sum()),"lost":int((old&~good&take).sum())}
    return result


def pin_reference(v17,sid,fold,xyz,archive,index):
    fitting=sealed(v17/"fitting"/f"{fold}.json")["selected"]
    # D0 and A2 use separate observed vertices and separately sealed native masks.
    for k in ("E0",fitting):
        if len(xyz)==len(archive[f"{k}_vertex_index"]) and np.array_equal(index,archive[f"{k}_fixed_index"]):
            return k
    raise ValueError(f"No archived correspondences for the complete measured cloud {sid}")


def score_case(root,out,v17,plan,fold,sid,cfg,*,repairs=False):
    archive,pin=reference(v17,sid)
    lum=archive["part"]<3
    origin=out/("repair-scores" if repairs else "scores")/fold/f"{sid}.json"
    folders=[out/"inventory"/fold/sid]
    if repairs:
        folders.append(out/"repairs"/fold/sid)
    selected=[]
    for folder in folders:
        for p in sorted(folder.glob("*.npz")):
            card=sealed(p.with_suffix(".json"))
            check(p,card["sha256"])
            z=npz(p)
            selected.append((z,card))
    if not selected:
        raise ValueError("Missing sealed inventory")
    baselines={}
    for z,c in selected:
        if c["mode"] not in BASELINES:
            continue
        idx=fixed_index(z["xyz_mm"],archive)
        pred=fields(z["part"],z["levels"][0],z["side"])
        seen,_,_,_,_,good=compare_fixed(idx,pred,archive)
        baselines[c["mode"]]=(good,seen,c["records"][0]["anchor"])
    from run_stage1_confirmation import read_json
    from .stage1_landmark_v131_run import qualified_anchor
    from .stage1_landmark_v131_run import ORIGINAL as V13
    from .stage1_landmark_v29_geometry import AXIS
    outputs={}; masks={}
    palette = (0,1,2,3)
    for z,c in selected:
        mode=c["mode"]
        idx=fixed_index(z["xyz_mm"],archive)
        native=pin_reference(v17,sid,fold,z["xyz_mm"],archive,idx)
        owner=archive[f"{native}_reference_level"]
        part=archive[f"{native}_reference_part"]
        qualified=native_lumbar(owner,part)
        ref_anchor=qualified_anchor(z["xyz_mm"]*AXIS,{"sacrum":part==3},read_json(V13))
        score,_,_=diagnostics(idx,fields(z["part"],z["levels"][0],z["side"]),z["membership"],archive)
        cluster=fixed_cluster_level({"semantic":z["part"],"level":z["levels"][0],
                                    "membership":z["membership"]},z["side"],archive,idx)
        results=[]; packed=[]
        for level,rec in zip(z["levels"],c["records"],strict=True):
            seen,_,_,ok,_,good=compare_fixed(idx,fields(z["part"],level,z["side"]),archive)
            packed.append(np.packbits(good))
            anchor=rec["anchor"]
            current_error=abs(anchor["s"]-ref_anchor["s"]) if anchor and anchor["valid"] and ref_anchor["valid"] else None
            preservation={}
            for b,(old,observed,old_anchor) in baselines.items():
                old_error=abs(old_anchor["s"]-ref_anchor["s"]) if old_anchor and old_anchor["valid"] and ref_anchor["valid"] else None
                same_anchor=bool(anchor and old_anchor and anchor["s"]==old_anchor["s"] and anchor["valid"]==old_anchor["valid"])
                disputed=old_error is not None and (current_error is None or current_error>old_error+cfg["anchor_loss_mm"])
                anchor_ok=same_anchor or not disputed and (anchor is not None and anchor["valid"] or not old_anchor or not old_anchor["valid"])
                preservation[b]={**scores_against(good,seen,old,observed,lum),
                    "anchor_ok":bool(anchor_ok),"old_lumbar":int((old&lum).sum()),"old_full":int(old.sum())}
            results.append({"id":rec["id"],"mode":mode,"eligible":rec["eligible"],"rank":rec["rank"],
                "is_S2":rec.get("is_S2",False),"lumbar":int((lum&good).sum()),"full":int(good.sum()),
                "level":int((ok[:,1]&lum).sum()),"native":int((qualified&(level==owner)).sum()),
                "native_den":int(qualified.sum()),"preserve":preservation,"selected_anchor_error_mm":current_error})
        masks[mode]=np.stack(packed)
        masks[f"{mode}_support"]=np.packbits(idx>=0)
        instance=None
        semantic=None
        if repairs and mode in ("E3-S1","B1","B2","B3"):
            from .stage1_landmark_v17_data import measured
            from .stage1_landmark_v31_evaluate import shape_metrics
            directory=Path(c["source"]["source"])
            stamp=sealed(directory/"actor.json")
            check(directory/"prediction.npz",stamp["sha256"])
            pred=npz(directory/"prediction.npz")
            raw,_,_=measured(Path(stamp["reconstruction_dir"]))
            q={"owner":owner,"part":part,"side":archive[f"{native}_reference_side"],"qualified":qualified}
            instance=shape_metrics(pred,q,raw,z["membership"])
            pp=np.argmax(pred["probability"],axis=1)
            alternatives=np.argsort(-pred["probability"],axis=1,kind="stable")[:,:2]
            semantic={"alternative_recall":int((qualified&np.any(alternatives==part[:,None],axis=1)&(pp!=part)).sum()),
                      "qualified_lumbar":int(qualified.sum()),"sacrum_to_lumbar_membership":int(((part==3)&(z["membership"]>=0)).sum()),
                      "wrong_lumbar_top1":int((qualified&(pp!=part)).sum()),"excluded_lumbar":int((qualified&(z["membership"]<0)).sum()),
                      "confusion":[[int(((part==u)&(z["part"]==v)).sum()) for v in palette] for u in palette]}
        outputs[mode]={"components":{k:score[k] for k in ("matched","part","side","part_side","perfect_level",
                                 "clustered","side_errors")},"cluster":cluster,"map_rows":results,
                                 "diagnostics":c.get("diagnostics"),"instance":instance,"semantic":semantic,"reference_arm":native}
    h=emit(origin.with_suffix(".npz"),**masks)
    receipt(origin,{"sha256":h,"reference":pin,"case":sid,"fold":fold,"cohort":plan["cases"][sid]["cohort"],
                    "den":int(lum.sum()),"full_den":len(lum),"modes":outputs})
    print("fixed",fold,sid,len(selected),flush=True)


def map_rows(scene,mode_filter=lambda m,c:True):
    return [(mode,x) for mode,v in scene["modes"].items() for x in v["map_rows"] if mode_filter(mode,x)]


def permitted(x,baselines,den,cfg):
    for b in baselines:
        s=x["preserve"][b]; n=s["old_lumbar"]; j=x["lumbar"]
        if not s["anchor_ok"] or (100*n>=cfg["catastrophe_percent"]*den>100*j):
            return False
        if 100*n>=cfg["strong_percent"]*den and 100*(n-j)>cfg["strong_loss_pp"]*den:
            return False
    return True


def preservation_oracle(scenes, baselines, cfg):
    """Select exactly one candidate per case with integer preservation inequalities."""
    records=[]; groups=defaultdict(list)
    for s in scenes:
        for _,x in map_rows(s):
            if permitted(x,baselines,s["den"],cfg):
                groups[s["case"]].append(len(records))
                records.append((s,x))
        if not groups[s["case"]]:
            return {"status":"infeasible","case_without_eligible_candidate":s["case"],"correct":None}
    bounds=[]
    for indices in groups.values():
        bounds.append(([(i,1) for i in indices],1,1))
    for b in baselines:
        for cohort in sorted({s["cohort"] for s in scenes}):
            group=[(i,x) for i,(s,x) in enumerate(records) if s["cohort"]==cohort]
            for scope in SCOPES:
                values=[(i,x["preserve"][b][scope]) for i,x in group]
                pct=cfg["preservation_percent"]
                for total in (False,True):
                    # The second inequality also charges prior-correct bins removed from support.
                    bounds.append(([(i,100*(v["lost_shared"]+(v["lost_off_support"] if total else 0))-
                                      (100-pct)*(v["prior_shared"]+(v["lost_off_support"] if total else 0)))
                                     for i,v in values],-np.inf,0))
                bounds.append(([(i,v["new_supported"]-v["old_supported"]) for i,v in values],0,np.inf))
                if cohort!="D28":
                    bounds.append(([(i,v["new"]-v["lost"]) for i,v in values],-cfg["historical_loss"],np.inf))
    A=lil_matrix((len(bounds),len(records)),dtype=float)
    bounds_lower=[]; bounds_upper=[]
    for k,(terms,lo,hi) in enumerate(bounds):
        for j,v in terms:
            A[k,j]=v
        bounds_lower.append(lo);bounds_upper.append(hi)
    result=milp(-np.array([x["lumbar"] for s,x in records],float),integrality=np.ones(len(records)),
            bounds=Bounds(0,1),constraints=LinearConstraint(A.tocsr(),bounds_lower,bounds_upper),
            options={"time_limit":cfg["milp_time_seconds"],"mip_rel_gap":0.})
    answer={"status":{0:"optimal",1:"limit",2:"infeasible"}.get(result.status,"solver_error"),
            "message":result.message,"eligible":len(records),"correct":None,
            "dual_bound": -float(result.mip_dual_bound) if getattr(result,"mip_dual_bound",None) is not None else None}
    if result.x is not None:
        value=(result.x>.5).astype(int)
        used=[r for r,k in zip(records,value,strict=True) if k]
        ax=A.tocsr()@value
        if len(used)!=len(scenes) or np.any(ax<np.array(bounds_lower)-1e-7) or np.any(ax>np.array(bounds_upper)+1e-7):
            raise ValueError("Unverified MILP incumbent")
        answer["correct"]=sum(x["lumbar"] for s,x in used)
        answer["witness"]=[{"case":s["case"],"mode":x["mode"],"id":x["id"],
                            "correct":x["lumbar"],"preserve":x["preserve"]} for s,x in used]
    return answer


def scene_summary(s,modes,original_only=False):
    allowed=[m for m in modes if m in s["modes"]]
    v=[s["modes"][m] for m in allowed]
    candidates=[]
    for m,row in zip(allowed,v,strict=True):
        candidates.extend(row["map_rows"][:1] if original_only and m=="Official-S1" else row["map_rows"])
    return {"case":s["case"],"cohort":s["cohort"],"den":s["den"],
      **{k:max(a["components"][k] for a in v) for k in ("matched","part","side","part_side","perfect_level")},
      "fixed_cluster":max(max(r["cluster"],r["map_rows"][0]["lumbar"]) if not original_only or m!="Official-S1"
                      else r["map_rows"][0]["lumbar"] for m,r in zip(allowed,v,strict=True)),
      "emitted":max(r["map_rows"][0]["lumbar"] for r in v),
      "candidate":max(r["lumbar"] for r in candidates),
      "eligible":max(r["lumbar"] for r in candidates if r["eligible"]),
      "count":len(candidates)}


def summarize(out,scenes,cfg,stage):
    target=out/("round1" if stage=="round1" else "results")
    target.mkdir(exist_ok=True)
    assert len(scenes)==44
    assert sum(x["den"] for x in scenes)==cfg["denominators"]["all"]
    assert sum(x["full_den"] for x in scenes)==cfg["denominators"]["full"]
    for bucket in ("D28","calibration","retrospective"):
        assert sum(x["den"] for x in scenes if x["cohort"]==bucket)==cfg["denominators"][bucket]
    headline=[]
    for label,modes,repro in (("V31 inventoried scope",MODES,True),("Verified V32 inventory",tuple(scenes[0]["modes"]),False)):
        selected=[scene_summary(x,modes,repro) for x in scenes]
        row={k:sum(x[k] for x in selected) for k in selected[0] if k not in ("case","cohort")}
        if repro:
            expected={"matched":27966,"part":27022,"side":26974,"perfect_level":26748,
                      "fixed_cluster":26394,"candidate":25927,"emitted":24617}
            if any(row[k]!=v for k,v in expected.items()):
                raise ValueError(("Published baseline scope differs",row,expected))
        headline.append({"inventory":label,**row})
        write_csv(target/(("v31" if repro else "expanded")+"_capacity.csv"),selected)
    constraints={"+".join(b):preservation_oracle(scenes,b,cfg) for b in
                 [(x,) for x in BASELINES]+[BASELINES]}
    receipt(target/"preservation_oracle.json",constraints)
    write_csv(target/"capacity.csv",headline)
    print(headline,{k:(v["status"],v["correct"]) for k,v in constraints.items()},flush=True)
    return headline,constraints
