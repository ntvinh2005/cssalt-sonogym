"""Export and package the measured ranking comparisons."""

import argparse
from collections import Counter
from functools import partial
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from run_stage1_confirmation import file_sha256
from experiments.multi_anatomy.stage1_model_b_v13_1.package_review import sha256_stream
from experiments.multi_anatomy.stage1_model_b_v13_6b.package import verify_viewer
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v92_evaluate import npz
from workflows.multi_anatomy.stage1_landmark_v9_review import PREFIX
from workflows.multi_anatomy.stage1_landmark_v101_review import index
from workflows.multi_anatomy.stage1_landmark_v131_review import actor_views, render_case
from workflows.multi_anatomy.stage1_landmark_v134a_review import ordinal_metadata, oracle_mask
from workflows.multi_anatomy.stage1_landmark_v134b_review import layers, review_page
from workflows.multi_anatomy.stage1_landmark_v138_graph import cohorts, items
from workflows.multi_anatomy.stage1_landmark_v143 import ARM, ARMS, DIAGNOSTIC, directories, frozen_actor
from .replay_review import publish_replay

VERSION = "V14.3"


def publish(root,out):
    archive,inv,groups = cohorts(root)
    selected = {"arm":ARM,"method":"C0"}
    page = review_page().replace("V13.4-B",VERSION).replace(
        "[['A0','A0'],['J0','J0'],['JH','JH'],['R2','R2']]",str([[ARM,ARM]])).replace(
        "item.v7.views[arm+'/H0']","item.v7.views[arm+'/C0']")
    def anchor(methods):
        base = methods["C0"]
        return base["anchor_candidates"][1],base["anchor"]
    def metadata(pred,result,original,_,origin,locations,labels):
        return ordinal_metadata(pred,result,original,result["anchor"],origin,locations,labels)
    builder = partial(actor_views,required=set(ARMS),export_rules=set(ARMS),shown=set(ARMS),
                      metadata_fn=metadata,map_fn=layers,anchor_fn=anchor,arms=(ARM,))
    review = out/"review"
    sessions = {}
    for role,ids in groups.items():
        requested = sorted(set(ids)&set(DIAGNOSTIC))
        if not requested:
            continue
        for sid,row,scene,cloud,args in items(root,archive,role,requested):
            fold = next((i for i,f in enumerate(inv["folds"]) if sid in f["validation"]),None)
            dest = out/(f"fold-{fold}" if role=="D28" else role)
            actor = frozen_actor(dest,sealed(dest/"actor_freeze.json"),sid)
            path = out/"actor"/f"{sid}.json"
            receipt(path,{ARM:{"rules":{a:r["numbering"] for a,r in actor["arms"].items()}}})
            base,_,_ = directories(root,role,fold)
            pred = base/"graph"/sid/"prediction.npz"
            check(pred,actor["prediction_sha256"])
            mask = oracle_mask(pred.with_name("perfect.npz"),scene["vertex_index"])
            sessions[sid] = render_case(out,role,(sid,row,scene,cloud|{ARM:npz(pred)},args),selected,
                            file_sha256(path),{},page,actor_builder=builder,
                            offline_context={"oracle_conditioned":{ARM:mask}},version=VERSION,
                            arms=(ARM,),baseline_arm=ARM+"/C0")
            verify_viewer(review,sid,sessions[sid])
    if set(sessions)!=set(DIAGNOSTIC):
        raise ValueError("Measured diagnostic set incomplete")
    indexes = {m:index(review/m,sessions,m=="evaluator",prefix=PREFIX,version=VERSION) for m in ("actor","evaluator")}
    receipt(review/"review_manifest.json",{"sessions":sessions,"indexes":indexes,
                                           "development_sha256":file_sha256(out/"development.json")})


def package(out):
    repo = Path(__file__).resolve().parents[3]
    manifest = sealed(out/"review/review_manifest.json")
    check(out/"development.json",manifest["development_sha256"])
    for sid,row in manifest["sessions"].items():
        for name,digest in (row["maps_sha256"]|row["view_sha256"]).items():
            check(out/"review"/name,digest)
        verify_viewer(out/"review",sid,row)
        counts=Counter(Path(name).suffix for name in row["maps_sha256"])
        if any(counts[suffix]!=len(ARMS) for suffix in (".csv",".npz",".ply")):
            raise ValueError(f"Missing a diagnostic map on {sid}")
    for mode,name in (("actor","index_actor.html"),("evaluator","index.html")):
        check(out/"review"/mode/name,manifest["indexes"][mode])
    for sid,row in sealed(out/"review/replay_manifest.json").items():
        for mode,digest in row.items():
            check(out/"review"/"replay"/sid/f"{mode}.html",digest)
    sources = {}
    for root,patterns in (
        (out,("*.json","*.sha256","*.txt","*.csv","*.log","*.psv","fold-*/**/*",
              "calibration/**/*","retrospective/**/*","review/**/*","replay/**/*","failed-*/**/*")),
        (repo,("docs/research/PHASE1_MODEL_B_V14_[34]_REPORT.md","experiments/multi_anatomy/stage1_model_b_v14_3_v14_4/*",
               "workflows/multi_anatomy/stage1_landmark_v14[34].py","tests/test_stage1_landmark_v143.py")),
    ):
        for pattern in patterns:
            sources.update({p.relative_to(root).as_posix():p for p in root.glob(pattern) if p.is_file()
                            and not p.name.startswith(("MODEL_B_V14_3_V14_4_REVIEW","package-"))})
    hashes = {name:file_sha256(p) for name,p in sorted(sources.items())}
    final = out/"MODEL_B_V14_3_V14_4_REVIEW.zip"
    temp = final.with_suffix(".pending.zip")
    with ZipFile(temp,"w",ZIP_DEFLATED,compresslevel=3) as z:
        for name,p in sorted(sources.items()):
            z.write(p,name)
        z.writestr("SHA256SUMS","".join(f"{h}  {k}\n" for k,h in hashes.items()))
    with ZipFile(temp) as z:
        for name,h in hashes.items():
            with z.open(name) as f:
                if sha256_stream(f)!=h:
                    raise ValueError(f"ZIP member verification failed for {name}")
    temp.replace(final)
    final.with_suffix(".zip.sha256").write_text(f"{file_sha256(final)}  {final.name}\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("viewer","package"))
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    if a.stage=="viewer":
        publish(a.root,a.out)
        publish_replay(a.out)
    else:
        package(a.out)
