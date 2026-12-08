"""Publish exact measured diagnostic maps with the archived actor/evaluator viewer."""

import argparse
from functools import partial
from pathlib import Path

from run_stage1_confirmation import file_sha256
from experiments.multi_anatomy.stage1_model_b_v13_8.review import anchor
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v92_evaluate import npz
from workflows.multi_anatomy.stage1_landmark_v9_review import PREFIX
from workflows.multi_anatomy.stage1_landmark_v101_review import index
from workflows.multi_anatomy.stage1_landmark_v131_review import actor_views, render_case
from workflows.multi_anatomy.stage1_landmark_v134a_review import ordinal_metadata, oracle_mask
from workflows.multi_anatomy.stage1_landmark_v134b_review import layers, review_page
from workflows.multi_anatomy.stage1_landmark_v138_graph import cohorts, items
from workflows.multi_anatomy.stage1_landmark_v138_run import archived_actor, release
from workflows.multi_anatomy.stage1_landmark_v139_run import ARMS, DIAGNOSTIC


def publish(root,out):
    archive,inv,groups=cohorts(root)
    lock=sealed(out/"selection.json")
    selection={"arm":lock["strongest_J_Mixed"],"method":"S2"}
    arms=("JH","R2",*ARMS)
    page=review_page().replace("V13.4-B","V13.9").replace(
        "[['A0','A0'],['J0','J0'],['JH','JH'],['R2','R2']]",str([[a,a] for a in arms])).replace(
        "item.v7.views[arm+'/H0']","item.v7.views[arm+'/G0']").replace(
        "atlas.atlasMethod.value = item.v7.views[candidate] ? candidate : key;",
        "atlas.atlasMethod.value = [candidate,key,...Object.keys(item.v7.views).filter("
        "k => k.startsWith(clusterArm.value + '/'))].find(k => item.v7.views[k]);")
    builder=partial(actor_views,required=set(),export_rules={"S2","G0"},shown={"S2","G0"},
                    metadata_fn=ordinal_metadata,map_fn=layers,anchor_fn=anchor,arms=arms)
    manifest={}
    for role,ids in groups.items():
        review_ids=set(ids)&set(DIAGNOSTIC)
        if not review_ids:
            continue
        for sid,row,scene,cloud,args in items(root,archive,role,review_ids):
            if role=="D28":
                i=next(i for i,f in enumerate(inv["folds"]) if sid in f["validation"])
                folder=f"fold-{i}"
                prior=release(root,"6b")/folder
            else:
                folder=f"historical/{role}"
                prior=release(root,"6b")/f"locked/{role}"
            old=archived_actor(prior,sid)
            rules={a:{"rules":{"G0":old[a]["rules"]["E0"]}} for a in ("JH","R2")}
            masks={}
            for arm in ARMS:
                base=out/arm
                sealed_graph=sealed(base/"graph"/sid/"actor.json")
                actor=base/"graph"/sid/"prediction.npz"
                check(actor,sealed_graph["prediction_sha256"])
                cloud[arm]=npz(actor)
                rules[arm]={"rules":{"S2":archived_actor(base/folder/"S2",sid)["numbering"]}}
                masks[arm]=oracle_mask(base/"graph"/sid/"perfect.npz",scene["vertex_index"])
            file=out/"actor"/f"{sid}.json"
            receipt(file,rules)
            manifest[sid]=render_case(out,role,(sid,row,scene,cloud,args),selection,file_sha256(file),{},page,
                         actor_builder=builder,offline_context={"oracle_conditioned":masks},version="V13.9",
                         arms=arms,baseline_arm="R2/G0")
    if set(manifest)!=set(DIAGNOSTIC):
        raise ValueError("Incomplete diagnostic viewer set")
    review=out/"review"
    indexes={m:index(review/m,manifest,m=="evaluator",prefix=PREFIX,version="V13.9")
             for m in ("actor","evaluator")}
    receipt(review/"review_manifest.json",{"sessions":manifest,"indexes":indexes,
                                            "selection_sha256":file_sha256(out/"selection.json")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    publish(a.root,a.out)
