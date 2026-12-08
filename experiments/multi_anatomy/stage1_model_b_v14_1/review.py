"""Publish matched measured diagnostic views with the existing viewer."""

import argparse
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
from workflows.multi_anatomy.stage1_landmark_v141 import ARM, DIAGNOSTIC, directories

VERSION = "V14.1"


def publish(root,out):
    archive, inv, groups = cohorts(root)
    lock = sealed(out/"development.json")
    caudal = sealed(out/"caudal/selection.json")["evaluated"]
    arms = [*lock["arms"],*caudal]
    selected = {"arm":ARM,"method":"A0"}
    page = review_page().replace("V13.4-B",VERSION).replace(
        "[['A0','A0'],['J0','J0'],['JH','JH'],['R2','R2']]",str([[ARM,ARM]])).replace(
        "item.v7.views[arm+'/H0']","item.v7.views[arm+'/A0']")
    def anchor(methods):
        base = methods["A0"]
        return base["anchor_candidates"][-1], base["anchor"]
    def metadata(pred,result,original,_,origin,locations,labels):
        return ordinal_metadata(pred,result,original,result["anchor"],origin,locations,labels)
    builder = partial(actor_views,required=set(arms),export_rules=set(arms),shown=set(arms),
                      metadata_fn=metadata,map_fn=layers,anchor_fn=anchor,arms=(ARM,))
    review = out/"review"
    sessions = {}
    for role, ids in groups.items():
        requested = sorted(set(ids)&set(DIAGNOSTIC))
        if not requested:
            continue
        for sid,row,scene,cloud,args in items(root,archive,role,requested):
            fold = next((i for i,f in enumerate(inv["folds"]) if sid in f["validation"]),None)
            folder = out/(f"fold-{fold}" if role == "D28" else role)
            actor_path = folder/"actor"/f"{sid}.json"
            check(actor_path,sealed(folder/"actor_freeze.json")["actors"][sid])
            source = sealed(actor_path)
            methods = {a:r["numbering"] for a,r in source["arms"].items()}
            if "A3" in arms and role=="D28":
                alt = folder/"combined"/"actor"/f"{sid}.json"
                check(alt,sealed(folder/"combined"/"actor_freeze.json")["actors"][sid])
                methods["A3"] = sealed(alt)["arms"]["A3"]["numbering"]
            for policy in caudal:
                extra = out/"caudal"/policy/folder.name
                p = extra/"actor"/f"{sid}.json"
                check(p,sealed(extra/"actor_freeze.json")["actors"][sid])
                methods[policy] = sealed(p)["arms"][policy]["numbering"]
            path = out/"actor"/f"{sid}.json"
            receipt(path,{ARM:{"rules":methods}})
            base, _, _ = directories(root,role,fold)
            pred = base/"graph"/sid/"prediction.npz"
            check(pred,source["prediction_sha256"])
            mask = oracle_mask(pred.with_name("perfect.npz"),scene["vertex_index"])
            sessions[sid] = render_case(out,role,(sid,row,scene,cloud|{ARM:npz(pred)},args),selected,
                            file_sha256(path),{},page,actor_builder=builder,
                            offline_context={"oracle_conditioned":{ARM:mask}},version=VERSION,
                            arms=(ARM,),baseline_arm=ARM+"/A0")
            verify_viewer(review,sid,sessions[sid])
    if set(sessions)!=set(DIAGNOSTIC):
        raise ValueError("Incomplete measured diagnostic set")
    indexes = {m:index(review/m,sessions,m=="evaluator",prefix=PREFIX,version=VERSION) for m in ("actor","evaluator")}
    receipt(review/"review_manifest.json",{"sessions":sessions,"indexes":indexes,
                                           "development_sha256":file_sha256(out/"development.json"),
                                           "caudal_sha256":file_sha256(out/"caudal/selection.json")})


def package(out):
    repo = Path(__file__).resolve().parents[3]
    manifest = sealed(out/"review/review_manifest.json")
    check(out/"development.json",manifest["development_sha256"])
    check(out/"caudal/selection.json",manifest["caudal_sha256"])
    for sid,row in manifest["sessions"].items():
        for name,digest in (row["maps_sha256"]|row["view_sha256"]).items():
            check(out/"review"/name,digest)
        verify_viewer(out/"review",sid,row)
    for mode,name in (("actor","index_actor.html"),("evaluator","index.html")):
        check(out/"review"/mode/name,manifest["indexes"][mode])
    sources = {}
    for root,patterns in (
        (out, ("*.json","*.sha256","*.txt","*.csv","*.log","*.psv","fold-*/**/*","calibration/**/*",
               "retrospective/**/*","caudal/**/*","review/**/*","failed-*/**/*")),
        (repo,("docs/research/PHASE1_MODEL_B_V14_1*.md","experiments/multi_anatomy/stage1_model_b_v14_1/*",
               "workflows/multi_anatomy/stage1_landmark_v141*.py","workflows/multi_anatomy/stage1_landmark_v71.py",
               "workflows/multi_anatomy/stage1_landmark_v13_rules.py","workflows/multi_anatomy/stage1_landmark_v134a_ordinal.py",
               "workflows/multi_anatomy/stage1_landmark_v134b_rules.py","tests/test_stage1_landmark_v141.py")),
    ):
        for pattern in patterns:
            sources.update({p.relative_to(root).as_posix():p for p in root.glob(pattern) if p.is_file()
                            and not p.name.startswith(("MODEL_B_V14_1_REVIEW","package-"))})
    hashes = {name:file_sha256(p) for name,p in sorted(sources.items())}
    final = out/"MODEL_B_V14_1_REVIEW.zip"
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
    else:
        package(a.out)
