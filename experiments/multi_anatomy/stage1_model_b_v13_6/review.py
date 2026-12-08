"""Export exact-index measured maps in the existing actor and evaluator viewers."""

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


def publish(source,out):
    lock=sealed(out/"locked/configuration.json")
    selection={"method":lock["method"],"arm":"R2"}
    roster=sealed(source/"inventory.json")["folds"]
    page=review_page().replace("V13.4-B","V13.6")
    builder=partial(actor_views,required={"H0","T1"},export_rules={"H0","G0","G2",selection["method"]},
                    shown={"H0","T1","G0","G1","G2","G3","G4","G2 best","G4 best"},
                    metadata_fn=ordinal_metadata,map_fn=layers,anchor_fn=anchor_views)
    (out/"actor").mkdir(exist_ok=True)
    review={}
    permitted=sealed(out/"retrain_gate.json")["authorized"]
    def review_cases(folder,prior,role,items,extra=None):
        evaluations=sealed(folder/"evaluation.json")["cases"]
        for item in items:
            sid=item[0]
            previous=archive_actor(prior,sid)
            added=archive_actor(folder,sid)
            merged=previous|added
            if extra is not None:
                merged["R2"]=archive_actor(extra,sid)["R2"]
            path=out/"actor"/f"{sid}.json"
            receipt(path,{arm:{"rules":block["rules"]} for arm,block in merged.items()})
            masks,diagnostics={},{}
            for arm,data in evaluations[sid].items():
                mask=folder/"evaluator"/sid/f"{arm}.npz"
                check(mask,data["oracle_mask"]["sha256"])
                masks[arm]=oracle_mask(mask,item[2]["vertex_index"])
                with np.load(mask,allow_pickle=False) as owned:
                    labels=owned["oracle_level"]
                    membership=item[3][arm]["membership"]
                    best={int(cid):int(labels[np.flatnonzero(membership==cid)[0]]) for cid in np.unique(membership)
                          if cid>=0}
                candidate={int(k):v for k,v in data["pools"]["expanded"]["raw_map"].items()}
                base=merged[arm]["rules"]["G0"]
                diagnostics[arm]={name:{"numbering":oracle_numbering(base,levels),"reference_membership":False}
                                  for name,levels in (("Pool",candidate),("Perfect",best))}
            review[sid]=render_case(out,role,item,selection,file_sha256(path),diagnostics,page,actor_builder=builder,
                                   offline_context={"oracle_conditioned":masks},version="V13.6")
    for i,fold in enumerate(roster):
        f=f"fold-{i}"
        review_cases(out/"frozen"/f,source/f,f"development out of fold {i}",
                     (item for item,_ in development(source.parent,source,fold["validation"])),
                     out/"retrained"/f if permitted else None)
    for role in ("calibration","retrospective"):
        review_cases(out/"locked"/role,source/"locked"/role,role,historical(source.parent,source,role))
    root=out/"review"
    indexes={m:index(root/m,review,m=="evaluator",prefix=PREFIX,version="V13.6")
             for m in ("actor","evaluator")}
    receipt(root/"review_manifest.json",{"sessions":review,"indexes":indexes,
                                        "locked_sha256":file_sha256(out/"locked/configuration.json")})
    print("Verified measured review",len(review),sum(r["vertices"] for r in review.values()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    publish(a.source,a.out)
