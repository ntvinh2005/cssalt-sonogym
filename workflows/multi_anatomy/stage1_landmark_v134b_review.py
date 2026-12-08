"""Render independent actor and evaluator views from frozen measured clouds."""

import argparse
from functools import partial
from pathlib import Path
import re

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v101_review import index
from .stage1_landmark_v131_review import actor_views, render_case
from .stage1_landmark_v132_review import numerical_layers
from .stage1_landmark_v134a_review import ordinal_metadata, oracle_mask, template
from .stage1_landmark_v134a_run import oracle_numbering
from .stage1_landmark_v134b_data import ARMS, development, historical
from .stage1_landmark_v9_review import PREFIX


def anchor_views(methods):
    candidate=methods["T1"]
    return candidate["anchor_candidates"][1],candidate["anchor"]


def layers(predicted, result, name):
    return numerical_layers(predicted, result, name.replace(" best", "/best"))


def review_page():
    page=template().replace("V13.4-A","V13.4-B").replace("item.v7.views[arm+'/B0']", "item.v7.views[arm+'/H0']")
    # Populate the existing menu from the actual methods carried by this anatomy.
    page,count=re.subn(r"options\(methodMenu, \[\s*\['Anchor','V13\.1 · Anchor correction'\].*?\n\]\);",
        "options(methodMenu, [...new Set(Object.values(data).flatMap(scene => "
        "Object.keys(scene.v7.views).map(key => key.split('/')[1])))].map(name => [name, name]));",
        page,flags=re.S)
    if count!=1:
        raise ValueError("The archived viewer method menu contract has changed")
    return page


def render(root,out):
    lock=sealed(out/"locked/configuration.json")
    groups=sealed(out/"inventory.json")["folds"]
    result={}
    page=review_page()
    exports={"H0","T1",lock["method"]}
    show=exports|{"F0","T0","T2","T3","T4","T4 statistical","T5","T5 best","C4 archived","B5 archived"}
    builder=partial(actor_views, required={"H0","T1",lock["method"]}, export_rules=exports, shown=show,
                    metadata_fn=ordinal_metadata,map_fn=layers,anchor_fn=anchor_views)
    parent=out/"actor"
    parent.mkdir(exist_ok=True)

    def import_review(source, role, items):
        freeze=sealed(source/"actor_freeze.json")
        evidence=sealed(source/"evaluation.json")
        check(source/"configuration.json",freeze["configuration_sha256"])
        check(source/"actor_freeze.json",evidence["actors_sha256"])
        for item in items:
            sid=item[0]
            if sid in result:
                raise ValueError("Duplicate review anatomy")
            original=source/"actor"/f"{sid}.json"
            check(original,freeze["actors"][sid])
            target=parent/original.name
            for src,dst in ((original,target),(original.with_suffix(".sha256"),target.with_suffix(".sha256"))):
                if not dst.exists():
                    dst.hardlink_to(src)
            check(target,freeze["actors"][sid])
            payload=sealed(original)
            diagnostics={}
            masks={}
            for arm, record in evidence["cases"][sid].items():
                source_mask=source/"evaluator"/sid/f"{arm}.npz"
                check(source_mask,record["oracle_mask"]["sha256"])
                masks[arm]=oracle_mask(source_mask,item[2]["vertex_index"])
                pool=record["pool"]["after"]["best"]
                pool_levels={int(k):v for k,v in pool["labels"].items()}
                base=payload[arm]["rules"]["T1"]
                membership=item[3][arm]["membership"]
                with np.load(source_mask, allow_pickle=False) as oracle:
                    labels=oracle["oracle_level"]
                    perfect={int(k):int(labels[np.flatnonzero(membership==k)[0]]) for k in np.unique(membership)
                             if k>=0}
                diagnostics[arm]={name:{"numbering":oracle_numbering(base,levels),"reference_membership":False}
                                  for name,levels in (("Pool",pool_levels),("Perfect",perfect))}
            result[sid]=render_case(out,role,item,lock,freeze["actors"][sid],diagnostics,page,
                actor_builder=builder,offline_context={"oracle_conditioned":masks},version="V13.4-B")

    for number,group in enumerate(groups):
        import_review(out/f"fold-{number}",f"development out of fold {number}",
                      (item for item,_ in development(root,out,group["validation"])))
    for role in ("calibration","retrospective"):
        import_review(out/"locked"/role,role,historical(root,out,role))
    return result


def publish(root,out):
    rows=render(root,out)
    review=out/"review"
    indexes={name:index(review/name,rows,name=="evaluator",prefix=PREFIX,version="V13.4-B")
             for name in ("actor","evaluator")}
    receipt(review/"review_manifest.json",{"sessions":rows,"indexes":indexes,
        "locked_sha256":file_sha256(out/"locked/configuration.json")})
    print("Published measured review",len(rows),sum(r["vertices"] for r in rows.values()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    publish(args.root,args.out)
