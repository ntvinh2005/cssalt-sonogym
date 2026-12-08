"""Export the measured diagnostic maps through the existing viewer."""

import argparse
from functools import partial
from pathlib import Path

from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v92_evaluate import npz
from workflows.multi_anatomy.stage1_landmark_v9_review import PREFIX
from workflows.multi_anatomy.stage1_landmark_v101_review import index
from workflows.multi_anatomy.stage1_landmark_v131_review import actor_views, render_case
from workflows.multi_anatomy.stage1_landmark_v134a_review import ordinal_metadata, oracle_mask
from workflows.multi_anatomy.stage1_landmark_v134b_review import layers, review_page
from workflows.multi_anatomy.stage1_landmark_v138_graph import ARM, DIAGNOSTIC, cohorts, items
from workflows.multi_anatomy.stage1_landmark_v138_run import archived_actor, release


def anchor(methods):
    value=next(iter(methods.values()))
    return value["anchor_candidates"][-1],value["anchor"]


def publish(root,out):
    source,inv,groups=cohorts(root)
    lock=sealed(out/"historical_lock.json")
    current=lock["methods"]
    selection={"arm":ARM,"method":"S2" if "S2" in current else "transfer"}
    arms=("JH","R2",ARM)
    page=review_page().replace("V13.4-B","V13.8").replace(
        "[['A0','A0'],['J0','J0'],['JH','JH'],['R2','R2']]",str([[a,a] for a in arms])).replace(
        "item.v7.views[arm+'/H0']","item.v7.views[arm+'/G0']")
    switching="atlas.atlasMethod.value = item.v7.views[candidate] ? candidate : key;"
    page=page.replace(switching,
        "atlas.atlasMethod.value = [candidate, key, ...Object.keys(item.v7.views).filter("
        "k => k.startsWith(clusterArm.value + '/'))].find(k => item.v7.views[k]);")
    if "'JH-R2'" not in page:
        raise ValueError("The cached viewer clustering menu has changed")
    builder=partial(actor_views,required=set(),export_rules=set(current)|{"G0"},shown=set(current)|{"G0"},
                    metadata_fn=ordinal_metadata,map_fn=layers,anchor_fn=anchor,arms=arms)
    manifest={}
    for role,ids in groups.items():
        valid=set(ids)&set(DIAGNOSTIC)
        if not valid:
            continue
        for item in items(root,source,role,valid):
            sid,row,scene,cloud,args=item
            if role=="D28":
                i=next(i for i,f in enumerate(inv["folds"]) if sid in f["validation"])
                core=out/f"fold-{i}"
                origin=release(root,"6b")/f"fold-{i}"
            else:
                core=out/"historical"/role
                origin=release(root,"6b")/"locked"/role
            previous=archived_actor(origin,sid)
            rules={a:{"rules":{"G0":previous[a]["rules"]["E0"]}} for a in ("JH","R2")}
            rules[ARM]={"rules":{m:archived_actor(core/m,sid)["numbering"] for m in current}}
            path=out/"actor"/f"{sid}.json"
            receipt(path,rules)
            graph=out/"graph"/sid
            a=sealed(graph/"actor.json")
            check(graph/"prediction.npz",a["prediction_sha256"])
            new=npz(graph/"prediction.npz")
            mask=oracle_mask(graph/"perfect.npz",scene["vertex_index"])
            review=(sid,row,scene,cloud|{ARM:new},args)
            manifest[sid]=render_case(out,role,review,selection,file_sha256(path),{},page,actor_builder=builder,
                         offline_context={"oracle_conditioned":{ARM:mask}},version="V13.8",
                         arms=arms,baseline_arm="JH/G0")
    if set(manifest)!=set(DIAGNOSTIC):
        raise ValueError("Incomplete diagnostic export")
    review=out/"review"
    indexes={m:index(review/m,manifest,m=="evaluator",prefix=PREFIX,version="V13.8")
             for m in ("actor","evaluator")}
    receipt(review/"review_manifest.json",{"sessions":manifest,"indexes":indexes,
                                            "lock_sha256":file_sha256(out/"historical_lock.json")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    publish(a.root,a.out)
