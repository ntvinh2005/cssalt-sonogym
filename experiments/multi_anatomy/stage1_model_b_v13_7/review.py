"""Publish paired actor and evaluator views of frozen local repairs."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v9_review import PREFIX
from workflows.multi_anatomy.stage1_landmark_v101_review import index
from workflows.multi_anatomy.stage1_landmark_v131_review import actor_views, render_case
from workflows.multi_anatomy.stage1_landmark_v134a_review import ordinal_metadata, oracle_mask
from workflows.multi_anatomy.stage1_landmark_v134a_run import oracle_numbering
from workflows.multi_anatomy.stage1_landmark_v134b_review import anchor_views, layers, review_page
from workflows.multi_anatomy.stage1_landmark_v134b_data import development, historical
from workflows.multi_anatomy.stage1_landmark_v136_run import archive_actor
from workflows.multi_anatomy.stage1_landmark_v137_run import CASES, releases
from workflows.multi_anatomy.stage1_multilane_review import encode

SCRIPT = """
addInstanceColorOption('v137Repair','Local repair · orange changed · green preserved');
const previousRepairAppearance = v7Appearance;
v7Appearance = function(layer, mode) {
  const ordinary = previousRepairAppearance(layer, mode);
  if (mode !== 'v137Repair' || !ordinary) return ordinary;
  const repair = decode(currentMap.labeling.bins.local_repair, Uint8Array);
  return i => repair[i] === 1 ? [.99,.56,.17] : repair[i] === 2 ? [.36,.80,.56] : grayV8;
};
"""


def metadata(pred, result, original, corrected, origin, locations, labels):
    value=ordinal_metadata(pred,result,original,corrected,origin,locations,labels)
    baseline=result.get("repair_base",{})
    edited=result.get("repair_changed",[])
    changed=np.isin(pred["membership"],edited)
    kept=np.isin(pred["membership"],[int(i) for i,level in baseline.items() if level])
    value["bins"]["local_repair"]=encode(np.where(changed,1,np.where(kept,2,0)),"u1")
    return value


def publish(root,out):
    v134,_,_,_=releases(root)
    lock=sealed(out/"selection.json")
    chosen={"arm":"R2","method":lock["selection"]["R2"]}
    roster=sealed(v134/"inventory.json")["folds"]
    page=review_page().replace("V13.4-B","V13.7").replace("window.addEventListener('resize',draw);rebuild();",
                                  SCRIPT+"\nwindow.addEventListener('resize',draw);rebuild();")
    shown={"L0","L1","L2","L3","L4"}
    builder=partial(actor_views,required={"H0","T1"},export_rules=shown,shown=shown,
                    metadata_fn=metadata,map_fn=layers,anchor_fn=anchor_views)
    manifest={}
    def render(folder,source,role,items):
        evaluated=sealed(folder/"evaluation.json")["cases"]
        for item in items:
            sid=item[0]
            old=archive_actor(source,sid)
            repaired=archive_actor(folder,sid)
            diagnostics={}
            masks={}
            record={a:{"rules":v["rules"]} for a,v in old.items()}
            for a,case in repaired.items():
                evaluated_arm=evaluated[sid][a]
                base=case["stages"]["emitted"]["base"]
                path=Path(evaluated_arm["oracle"]["path"])
                check(path,evaluated_arm["oracle"]["sha256"])
                masks[a]=oracle_mask(path,item[2]["vertex_index"])
                pool=evaluated_arm["stages"]["emitted"]["options"]["single"]
                winner=max(pool,key=lambda v:(v["correct"],-v["damage"]))
                best=base if winner["id"]=="no-op" else case["stages"]["emitted"]["single"][winner["id"]]["labels"]
                with np.load(path,allow_pickle=False) as f:
                    m=item[3][a]["membership"]
                    perfect={i:int(f["oracle_level"][np.flatnonzero(m==i)[0]]) for i in np.unique(m) if i>=0}
                diagnostics[a]={name:{"numbering":oracle_numbering(case["rules"]["L0"],{int(i):l for i,l in labels.items()}),
                                       "reference_membership":False}
                                for name,labels in (("Perfect",perfect),("Single local repair",best))}
                for arm,value in case["rules"].items():
                    selected=case["selected"].get(arm)
                    record[a]["rules"][arm]={**value,"repair_base":base,
                                             "repair_changed":[int(i) for i in selected["changed"]] if selected else []}
            actor=out/"actor"/f"{sid}.json"
            receipt(actor,record)
            manifest[sid]=render_case(out,role,item,chosen,file_sha256(actor),diagnostics,page,
                                       actor_builder=builder,offline_context={"oracle_conditioned":masks},
                                       version="V13.7")
    for i,fold in enumerate(roster):
        target=out/f"{'trained-' if lock['models'] else ''}fold-{i}"
        ids=[s for s in fold["validation"] if s in CASES]
        if ids:
            render(target,v134/f"fold-{i}",f"development out of fold {i}",
                   (item for item,_ in development(root,v134,ids)))
    suffix="-trained" if lock["models"] else ""
    render(out/"historical"/f"retrospective{suffix}",v134/"locked"/"retrospective","retrospective",
           (item for item in historical(root,v134,"retrospective") if item[0] in CASES))
    target=out/"review"
    indexes={name:index(target/name,manifest,name=="evaluator",prefix=PREFIX,version="V13.7")
             for name in ("actor","evaluator")}
    receipt(target/"review_manifest.json",{"sessions":manifest,"indexes":indexes,
                                          "selection_sha256":file_sha256(out/"selection.json")})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    publish(a.root,a.out)
