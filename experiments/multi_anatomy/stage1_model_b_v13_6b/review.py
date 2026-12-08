"""Export exact-index review maps for the frozen diagnostic cases."""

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
from workflows.multi_anatomy.stage1_landmark_v136_run import archive_actor
from workflows.multi_anatomy.stage1_landmark_v136b_run import CASES_DEV, CASES_HIST


def publish(source,out):
    lock=sealed(out/"locked/configuration.json")
    selection=lock["selection"]
    roster=sealed(source/"inventory.json")["folds"]
    page=review_page().replace("V13.4-B","V13.6-B")
    shown={"H0","T1","E0","E1","E2","E3","E4","E5"}
    builder=partial(actor_views,required={"H0","T1"},export_rules={"E0","E3","E4","E5"},
                    shown=shown,metadata_fn=ordinal_metadata,map_fn=layers,anchor_fn=anchor_views)
    (out/"actor").mkdir(exist_ok=True)
    manifest={}
    def run(folder,prior,role,items):
        evaluations=sealed(folder/"evaluation.json")["cases"]
        for item in items:
            sid=item[0]
            previous=archive_actor(prior,sid)
            ranked=archive_actor(folder,sid)
            merged=previous|ranked
            path=out/"actor"/f"{sid}.json"
            receipt(path,{a:{"rules":v["rules"]} for a,v in merged.items()})
            mask_dict,diagnostics={},{}
            for a,stats in evaluations[sid].items():
                p=folder/"evaluator"/sid/f"{a}.npz"
                check(p,stats["oracle"]["sha256"])
                mask_dict[a]=oracle_mask(p,item[2]["vertex_index"])
                with np.load(p,allow_pickle=False) as mask:
                    labels=mask["oracle_level"]
                    member=item[3][a]["membership"]
                    winning={int(cid):int(labels[np.flatnonzero(member==cid)[0]]) for cid in np.unique(member)
                             if cid>=0}
                diagnostics[a]={"Perfect":{"numbering":oracle_numbering(merged[a]["rules"]["E0"],winning),
                                          "reference_membership":False}}
            manifest[sid]=render_case(out,role,item,selection,file_sha256(path),diagnostics,page,actor_builder=builder,
                        offline_context={"oracle_conditioned":mask_dict},version="V13.6-B")
    for i,fold in enumerate(roster):
        name=f"fold-{i}"
        ids=[s for s in fold["validation"] if s in CASES_DEV]
        if ids:
            run(out/name,source/name,f"development out of fold {i}",
                (item for item,_ in development(source.parent,source,ids)))
    historical_cases=(item for item in historical(source.parent,source,"retrospective") if item[0] in CASES_HIST)
    run(out/"locked/retrospective",source/"locked/retrospective","retrospective",historical_cases)
    root=out/"review"
    indexes={m:index(root/m,manifest,m=="evaluator",prefix=PREFIX,version="V13.6-B")
             for m in ("actor","evaluator")}
    receipt(root/"review_manifest.json",{"sessions":manifest,"indexes":indexes,
                                        "locked_sha256":file_sha256(out/"locked/configuration.json")})
    print("Verified measured diagnostic review",len(manifest),sum(v["vertices"] for v in manifest.values()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    publish(a.source,a.out)
