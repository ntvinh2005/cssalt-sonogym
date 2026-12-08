"""Leave an anatomy out of fitting priors and perturb only measured descriptors."""

import argparse
from pathlib import Path

import numpy as np

from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v131_run import changes, cluster_score
from .stage1_landmark_v132_data import scenes
from .stage1_landmark_v132_evaluate import aggregate, measure
from .stage1_landmark_v132_rules import correction, solve
from .stage1_landmark_v132_run import context, frozen, infer, score_case


def exclude(fit, old_stats, sid):
    """Re-estimate spacing and offsets on the other fitting anatomies."""
    subset = [r for key,r in old_stats["anatomies"].items() if key!=sid]
    spacing=[s for r in subset for s in r["adjacent_spacing_mm"] if 10<s<60]
    gaps=[r["centers"]["5"]-r["sacrum_edge_mm"] for r in subset
          if "5" in r["centers"] and r["sacrum_edge_mm"] is not None]
    ds=[[] for _ in range(3)]
    for r in subset:
        for level,parts in r["family_medians"].items():
            if len(parts)>1:
                for part,value in parts.items():
                    ds[int(part)].append(value-r["centers"][level])
    middle=float(np.median(gaps))
    prior={"gap":middle, "gap_sd":max(5.,float(1.4826*np.median(abs(np.asarray(gaps)-middle)))),
           "spacing":float(np.median(spacing)),"offset":[float(np.median(values)) for values in ds]}
    bias={}
    for arm,entry in fit["bias"].items():
        cases=[x for x in entry["leave_one_anatomy_out"] if x["anatomy"]!=sid]
        signed=np.array([x["raw_error_mm"] for x in cases])
        left=[]
        for i,row in enumerate(cases):
            left.append({**row,"corrected_error_mm":signed[i]-np.median(np.delete(signed,i))})
        bias[arm]={**entry,"bias_mm":float(np.median(signed)),"leave_one_anatomy_out":left}
    return {**fit,"prior":prior,"bias":bias}


def remove(result,ids):
    return {**result,"clusters":[r for r in result["clusters"] if r["id"] not in ids]}


def perturb(data,prior,cfg,margin):
    rows,anchor=data["rows"],data["anchor"]
    baseline=infer(data,prior,cfg,"B4",margin)
    by_id={r["id"]:r for r in rows}
    observed=baseline["positions"]
    middle=observed[len(observed)//2] if len(observed)>2 else None
    removals={}
    assigned={r["id"] for r in baseline["clusters"] if r["level"] is not None}
    for part,name in enumerate(("TP","SAP","SP")):
        available=[r for r in rows if r["part"]==part and r["id"] in assigned]
        best=max(available,key=lambda r:r["reliability"],default=None)
        if best:
            removals[f"one_{name}"]={best["id"]}
    if middle:
        after=sorted((abs(r["s_common"]-middle["center"]),r["id"]) for r in rows)
        full={i for d,i in after if d<=.35*prior["spacing"]}
        removals["several_tracks_at_one_level"]={i for i in full if by_id[i]["part"] in (0,1)}
        removals["all_tracks_at_one_level"]=full
    if observed:
        for name,index in (("caudal",0),("cranial",-1)):
            center=observed[index]["center"]
            removals[f"missing_{name}"]={r["id"] for r in rows if abs(r["s_common"]-center)<=.36*prior["spacing"]}
    removals["unilateral"]={r["id"] for r in rows if r["geometric_side"]=="B"}
    removals["correlated_TP_loss"]={r["id"] for r in rows if r["part"]==0}
    result={}
    for name,ids in removals.items():
        if ids:
            remain=[r for r in rows if r["id"] not in ids]
            result[name]=changes(remove(baseline,ids),solve(remain,anchor,prior,cfg,"B4",margin=margin))
    r = max((by_id[i] for i in assigned),key=lambda r:r["reliability"],default=None)
    if r:
        shadow={**r,"id":max(by_id)+1}
        result["duplicate"]=changes(baseline,solve(rows+[shadow],anchor,prior,cfg,"B4",margin=margin))
    if observed:
        outside=[r for r in rows if r["s_common"]<observed[0]["center"]-.55*prior["spacing"] or
                 r["s_common"]>observed[-1]["center"]+.55*prior["spacing"]]
        for name, extremum in (("extra_caudal",min),("extra_cranial",max)):
            if outside:
                candidate=extremum(outside,key=lambda r:r["s_common"])
                appropriate=(candidate["s_common"]<observed[0]["center"] if name=="extra_caudal" else
                             candidate["s_common"]>observed[-1]["center"])
                if appropriate:
                    before=solve([r for r in rows if r is not candidate],anchor,prior,cfg,"B4",margin=margin)
                    result[name]=changes(before,baseline)
    for delta in (-8,-4,4,8,round(-prior["spacing"])):
        if anchor.get("valid"):
            moved={**anchor,"s":anchor["s"]+delta,"interval":[u+delta for u in anchor["interval"]]}
            result[f"anchor_{delta:+}mm"]=changes(baseline,solve(rows,moved,prior,cfg,"B4",margin=margin))
    if len(observed)>3:
        threshold=observed[2]["center"]
        changed=[{**r,"s_common":r["s_common"]+5.,"median":np.asarray(r["median"])+[5,0,0],
                  "quantiles":np.asarray(r["quantiles"])+[5,0,0]}
                 if r["s_common"]>=threshold else r for r in rows]
        result["vary_spacing_descriptor_only"]=changes(baseline,solve(changed,anchor,prior,cfg,"B4",margin=margin))
    return result


def diagnose(root,out):
    lock,(cfg,original,fit,old)=frozen(root,out)
    robustness={}
    records={}
    for role in ("fitting","calibration"):
        robustness[role]={}
        for item in scenes(root,role):
            sid=item[0]
            state=exclude(fit,old,sid) if role=="fitting" else fit
            prior=state["prior"]
            arm="J0" if role=="fitting" and lock["arm"]=="R2" else lock["arm"]
            prepared=context(item,root,cfg,original,state,fitting=role=="fitting")[arm]
            robustness[role][sid]=perturb(prepared,prior,cfg,lock["margin"])
            if role=="fitting":
                _,_,ref,reference=score_case(item,original)
                actor=item[3][arm]
                base=cluster_score(actor,ref)
                records[sid]={rule:measure(actor,infer(prepared,prior,cfg,rule,lock["margin"]),ref,base,reference)
                              for rule in ("B0","B4")}
            print("Development robustness",role,sid,flush=True)
    receipt(out/"robustness.json",robustness)
    receipt(out/"fitting_leave_one_out.json",{"cases":records,
            "summary":{k:aggregate([r[k] for r in records.values()]) for k in ("B0","B4")},
            "arm":lock["arm"],"R2_fitting_transfer":"J0 if selected representation is R2"})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    diagnose(args.root,args.out)
