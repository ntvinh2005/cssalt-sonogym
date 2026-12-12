"""Publish V17 geometry and labels through the existing offline Pipeline Replay."""

import os
from pathlib import Path
from shutil import copy2,copytree,ignore_patterns
from zipfile import ZIP_DEFLATED,ZIP_STORED,ZipFile

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v17_data import V3
from .stage1_model_a_v3_review import js,measured_payload,packed,read_js
from .stage1_multilane_clouds import read_cloud

NAMES={"E3":"B3","E4":"B4","E5":"B5","E5-control":"B5-control"}
LABELS={"E0":"Archived champion","E1":"V3 A2 + archived Model B","V2":"Model A V2 comparison",
        "B3":"V17 A2-trained Model B + frozen numbering",
        "B4":"V17 mixed Model B + frozen numbering","B5":"V17 selected Model B + adapted numbering",
        "B5-control":"Archived Model B + adapted numbering"}


def viewer(root,out):
    plan=sealed(out/"plan.json")
    source=root/V3/"review"/"viewer"
    review=out/"review"/"viewer"
    review.mkdir(parents=True,exist_ok=True)
    for k in ("cases","isaac-sim"):
        if not (review/k).exists():
            copytree(source/k,review/k,copy_function=os.link,
                     ignore=ignore_patterns("E3.js","E3-evaluation.js","E4.js","E4-evaluation.js"))
    for path in source.iterdir():
        if path.is_file() and path.name!="configurations.js":
            copy2(path,review/path.name)
    availability={}
    for sid in sorted(plan["cases"]):
        folder=review/"cases"/sid
        template=read_js(folder/"case.js","SONO_CASE")
        eval_file=out/"evaluation"/f"{sid}.json"
        score=sealed(eval_file)
        check(eval_file.with_suffix(".npz"),score["reference_sha256"])
        evaluator=npz(eval_file.with_suffix(".npz"))
        availability[sid]=["E0","E1","V2"]
        for method,variant in NAMES.items():
            if method not in score["arms"]:
                continue
            d=out/"pipeline"/method/sid
            card=sealed(d/"actor.json")
            check(d/"actor.json",score["arms"][method]["actor_sha256"])
            check(d/"prediction.npz",card["sha256"])
            pred=npz(d/"prediction.npz")
            # The downstream-only control inherits auxiliary arrays from E1.
            # Its viewer variant shows the V17 actor and the A1 fallback.
            pred={key:value for key,value in pred.items() if not key.startswith("R2_")}
            cloud=Path(card["reconstruction_dir"])
            raw=read_cloud(cloud/"A_raw.npz")
            np.testing.assert_array_equal(pred["vertex_index"],evaluator[f"{method}_vertex_index"])
            data,reference=measured_payload(template,card,pred,raw,
                {k:evaluator[f"{method}_{k}"] for k in ("reference_part","reference_level")},
                score["arms"][method],variant)
            data["methods"]["P2"]["side"]=packed(pred["side"],"i1")
            data["graphDetails"]={"edges":card["edges"],"probability":card["probabilities"]["learned"],
                                  "sacrumCandidates":card["anchors"],"checkpoint":card["model_b"]}
            reference["part"]=packed(evaluator[f"{method}_reference_part"],"i1")
            reference["side"]=packed(evaluator[f"{method}_reference_side"],"i1")
            js(folder/f"{variant}.js","SONO_CASE",data)
            js(folder/f"{variant}-evaluation.js","SONO_EVALUATION",reference)
            availability[sid].append(variant)
    js(review/"configurations.js","SONO_CONFIGS",{"labels":LABELS,"cases":availability,
                    "methods":{"P2":["P2 final map","Actor numbering"],"A1":["A1 fallback","Candidate baseline"]}})
    (out/"review"/"START_HERE.md").write_text(
        "# Model B V17 review\n\nExtract the complete ZIP and open **viewer/index.html**. "
        "The **Reconstruction** selector compares the archived champion, V3 with archived Model B, "
        "V17 A2-trained and mixed Model B, and the fitting-selected V17 model with adapted numbering. "
        "The adapted archived Model B control is available on historical anatomies. "
        "Use **Graph** in Clusters or Number for the measured E2 edges. "
        "The **Reference** control loads a separate evaluator layer. "
        "The predictions folder contains source-indexed XYZ, embeddings, semantic predictions, candidate maps, "
        "depth detections, signed probabilities, and actor provenance.\n")
    receipt(out/"review"/"manifest.json",{"anatomies":availability,"source":str(source),
             "configuration_manifest":file_sha256(review/"configurations.js"),
             "frontend_sha256":{n:file_sha256(review/n) for n in (
                 "index.html","viewer.js","viewer.css","scan-display.js","scan-calibration.js","fusion.js")}})
    print("Exported V17 viewer",len(availability),"cases",flush=True)


def package(root,out):
    review=out/"review"
    items={}
    for name in ("review","fits","fitting","targets","adaptation","evaluation","pipeline","results","observation_update"):
        for p in (out/name).rglob("*"):
            if p.is_file():
                base=review if p.is_relative_to(review/"viewer") else out
                items[str(p.relative_to(base))]=p
    seal=sealed(out/"plan.json")
    all_clouds={}
    for arm in ("E0","E1","E3","E4","E5","E5-control"):
        for sid in seal["cases"]:
            case=(root/V3 if arm in ("E0","E1") else out)/"pipeline"/arm/sid
            if not (case/"actor.json").exists():
                continue
            card=sealed(case/"actor.json")
            if arm in ("E0","E1"):
                for name in ("actor.json","actor.sha256","prediction.npz"):
                    items[f"baseline/{arm}/{sid}/{name}"]=case/name
            folder=Path(card["reconstruction_dir"])
            cloud=f"{'Archived' if arm=='E0' else 'V3-A2'}/{sid}"
            if all_clouds.setdefault(cloud,folder)!=folder:
                raise ValueError("A single reconstruction provenance points to different cloud paths")
    for cloud,folder in all_clouds.items():
        for name in ("A_raw.npz","A_fused.npz","columns.npz","actor.json","actor.sha256","inference.json"):
            if (folder/name).exists():
                items[f"reconstruction/{cloud}/{name}"]=folder/name
    for path in out.iterdir():
        if path.is_file() and path.suffix in (".json",".csv",".sha256",".log") and not path.name.startswith("MODEL_B"):
            items[path.name]=path
    items["START_HERE.md"]=out/"review"/"START_HERE.md"
    for pattern in ("PHASE1_MODEL_B_V17*","PHASE1_MODEL_A_V3_REPORT.md"):
        for p in Path("docs/research").glob(pattern):
            items[str(p)]=p
    for p in Path("experiments/multi_anatomy/stage1_model_b_v17").glob("*"):
        if p.is_file():
            items[str(p)]=p
    output=out/"MODEL_B_V17_END_TO_END_REVIEW.zip"
    pending=output.with_suffix(".writing")
    hashes="".join(f"{file_sha256(p)}  {key}\n" for key,p in sorted(items.items()))
    with ZipFile(pending,"w",ZIP_DEFLATED,compresslevel=3) as archive:
        for key,p in sorted(items.items()):
            archive.write(p,key,compress_type=ZIP_STORED if p.suffix in (".webp",".png",".npz",".pt") else ZIP_DEFLATED)
        archive.writestr("SHA256SUMS",hashes)
    with ZipFile(pending) as archive:
        error=archive.testzip()
        if error:
            raise ValueError(error)
    pending.replace(output)
    digest=file_sha256(output)
    output.with_suffix(".zip.sha256").write_text(f"{digest}  {output.name}\n")
    print(digest,output,flush=True)


if __name__=="__main__":
    import sys
    root,out,action=sys.argv[1:]
    {"viewer":viewer,"package":package}[action](Path(root),Path(out))
