"""Publish the measured development and historical maps with the existing indexed viewer."""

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
from workflows.multi_anatomy.stage1_landmark_v134b_data import development, historical
from workflows.multi_anatomy.stage1_landmark_v134b_review import anchor_views, layers, review_page


def publish(root,source,out):
    selection=sealed(out/"locked/configuration.json")["selection"]
    roster=sealed(source/"inventory.json")["folds"]
    result={}
    page=review_page().replace("V13.4-B","V13.5-A")
    selected=selection["method"]
    show={"H0","T1","T4","T4 statistical","T5","S0","S2","S1-K50","S5-K50","S6-K50",selected,selected+" best"}
    builder=partial(actor_views,required={"H0","T1","T4"},export_rules={"H0",selected},shown=show,
                    metadata_fn=ordinal_metadata,map_fn=layers,anchor_fn=anchor_views)
    (out/"actor").mkdir(exist_ok=True)

    def review(folder, earlier, role, items):
        stage=sealed(folder/"actor_freeze.json")
        earlier_stage=sealed(earlier/"actor_freeze.json")
        scores=sealed(folder/"evaluation.json")["cases"]
        check(folder/"configuration.json",stage["configuration_sha256"])
        for item in items:
            sid=item[0]
            here=folder/"actor"/f"{sid}.json"
            previous=earlier/"actor"/f"{sid}.json"
            check(here,stage["actors"][sid])
            check(previous,earlier_stage["actors"][sid])
            full=sealed(previous)
            trial=sealed(here)
            joined={arm:{"rules": row["rules"]} for arm,row in (full|trial).items()}
            path=out/"actor"/f"{sid}.json"
            receipt(path,joined)
            oracles,masks={},{}
            for arm,record in scores[sid].items():
                p=folder/"evaluator"/sid/f"{arm}.npz"
                check(p,record["exact_mask"]["sha256"])
                masks[arm]=oracle_mask(p,item[2]["vertex_index"])
                with np.load(p,allow_pickle=False) as scan:
                    membership=item[3][arm]["membership"]
                    labels=scan["oracle_level"]
                    levels={int(cid):int(labels[np.flatnonzero(membership==cid)[0]]) for cid in np.unique(membership)
                            if cid>=0}
                base=joined[arm]["rules"]["S0"]
                pool={int(i):v for i,v in record["domain_analysis"]["0"]["pool_best_labels"].items()}
                oracles[arm]={name:{"numbering":oracle_numbering(base,labels),"reference_membership":False}
                              for name,labels in (("Pool",pool),("Perfect",levels))}
            result[sid]=render_case(out,role,item,selection,file_sha256(path),oracles,page,actor_builder=builder,
                         offline_context={"oracle_conditioned":masks},version="V13.5-A")

    for i,fold in enumerate(roster):
        review(out/f"fold-{i}",source/f"fold-{i}",f"development out of fold {i}",
               (item for item,_ in development(root,source,fold["validation"])))
    for role in ("calibration","retrospective"):
        review(out/"locked"/role,source/"locked"/role,role,historical(root,source,role))
    review_root=out/"review"
    hashes={mode:index(review_root/mode,result,mode=="evaluator",prefix=PREFIX,version="V13.5-A")
            for mode in ("actor","evaluator")}
    receipt(review_root/"review_manifest.json",{"sessions":result,"indexes":hashes})
    print("Verified measured review",len(result),sum(r["vertices"] for r in result.values()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("root","source","out"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    publish(args.root,args.source,args.out)
