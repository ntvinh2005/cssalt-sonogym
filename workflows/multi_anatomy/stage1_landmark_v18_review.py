"""Reuse the existing replay payloads and expose V18 evidence and reference receipts."""

import argparse
from base64 import b64decode
import os
from pathlib import Path
from shutil import copy2,copytree,ignore_patterns
from zipfile import ZIP_DEFLATED,ZIP_STORED,ZipFile

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v18 import PROTOCOL,REPRESENTATIONS,inputs
from .stage1_model_a_v3_review import js,read_js

UI=Path("workflows/multi_anatomy/pipeline_replay")
RELEASE="MODEL_B_V18_ABSOLUTE_IDENTITY_REVIEW.zip"
ROUTES={"E0":"R0","E1":"R1","V17-frozen":"R2","B5":"R3","V18":"R2"}
LABELS={"E0":"Archived champion","E1":"V3 A2 + archived Model B","V2":"Model A V2 comparison",
        "V17-frozen":"V17 + frozen numbering","B5":"V17 E5 diagnostic","V18":"V18 · V0 fallback"}


def evidence_card(a):
    selected=a["selected"]
    rows={r["identity"]:r for r in a["candidates"]}
    current=rows[selected]
    compare=[p for p in a["pairs"] if selected in (p["left"],p["right"])]
    def other(p):
        return p["right"] if selected==p["left"] else p["left"]
    def margin(p,k):
        return (None if not p or p["margins"][k] is None else
                p["margins"][k]*(1 if selected==p["right"] else -1))
    pair=max(compare,key=lambda p:(p["exact"],rows[other(p)].get("score",-np.inf),-other(p)),default=None)
    other_id=other(pair) if pair else None
    alt=rows.get(other_id,{})
    anchors=a["anchor"]["archived"]
    return {"selected":selected,"selectedScore":current.get("score"),
            "selectedReason":(current["decision"] or {}).get("reason","archived selection"),
            "alternative":other_id,"alternativeScore":alt.get("score"),
            "alternativeReason":(alt.get("decision") or {}).get("reason","archived candidate"),
            "reason":"V0 carried forward. The predeclared evidence gate closed.",
            "groups":len(a["groups"]),"exact":pair["exact"] if pair else None,
            "shared":pair["shared_fraction"] if pair else None,
            "shift":(pair["shift"] if selected==pair["left"] else -pair["shift"]) if pair else None,
            "legal":len(a["selected_translations"]),
            "admitted":sum(bool(t["anchors"]) for t in a["selected_translations"]),
            "sacrum":next((r["s"] for r in anchors if r.get("valid")),None),
            "sacrumMargin":margin(pair,"Sacrum-stable"),"C1":a["c1"]["reason"],
            "lanes":len(a["c1"].get("lane_centers",[])),"C1Margin":margin(pair,"C1"),
            "combinedMargin":margin(pair,"Combined")}


def viewer(root,out):
    protocol,v17,plan=inputs(root,PROTOCOL)
    experiment=sealed(out/"diagnostic.json")
    check(PROTOCOL,experiment["protocol_sha256"])
    if experiment["gate_family"]:
        raise ValueError("A new V18 actor would require a separate verification and viewer audit")
    v=out/"review"/"viewer"
    source=v17/"review"/"viewer"
    v.mkdir(parents=True,exist_ok=True)
    for name in ("cases","isaac-sim"):
        if not (v/name).exists():
            copytree(source/name,v/name,copy_function=os.link,ignore=ignore_patterns("B5-control*.js"))
    for name in ("scan-calibration.js","index-data.js","audit.json","isaac-render.html"):
        if (source/name).exists():
            copy2(source/name,v/name)
    for name in ("index.html","viewer.js","viewer.css","scan-display.js","fusion.js"):
        copy2(UI/name,v/name)
    page=v/"index.html"
    content=page.read_text().replace("<!-- review-configurations -->",'<script defer src="configurations.js"></script>')
    page.write_text(content)
    receipts={}
    routes={}
    cases={}
    for sid in sorted(plan["cases"]):
        evaluation=sealed(out/"evaluator"/f"{sid}.json")
        raw={rep:sealed(out/"actor"/rep/f"{sid}.json") for rep in REPRESENTATIONS}
        actor={}
        evaluator={}
        folder=v/"cases"/sid
        underlying="B3" if raw["R2"]["arm"]=="E3" else "B4"
        routes[sid]={"V17-frozen":underlying,"V18":underlying}
        cases[sid]=list(LABELS)
        source_cases={}
        for rep,variant in (("R0","E0"),("R1","E1"),("R2",underlying),("R3","B5")):
            record=raw[rep]
            data=read_js(folder/f"{variant}.js","SONO_CASE")
            path=Path(record["folder"])
            info=sealed(path/"actor.json")
            check(path/"actor.json",record["source_sha256"])
            check(path/"prediction.npz",info["sha256"])
            pred=npz(path/"prediction.npz")
            np.testing.assert_array_equal(np.frombuffer(b64decode(data["vertex"]),dtype="<u4"),pred["vertex_index"])
            np.testing.assert_array_equal(np.frombuffer(b64decode(data["xyz"]),dtype="<f4").reshape(-1,3),pred["xyz_mm"])
            np.testing.assert_array_equal(np.frombuffer(b64decode(data["methods"]["P2"]["values"]),dtype="u1"),pred["level"])
            actor[rep]=evidence_card(record)
            m=evaluation["arms"][rep]["metrics"]
            evaluator[rep]={"candidate":m["oracle_selected"],"correct":m["O2"],"qualified":m["qualified"]}
            source_cases[variant]=file_sha256(folder/f"{variant}.js")
        js(folder/"absolute-actor.js","SONO_ABSOLUTE_ACTOR",actor)
        js(folder/"absolute-evaluator.js","SONO_ABSOLUTE_EVALUATOR",evaluator)
        receipts[sid]={"actor":file_sha256(folder/"absolute-actor.js"),
                       "evaluator":file_sha256(folder/"absolute-evaluator.js"),
                       "measured_variants":source_cases,"R2_variant":underlying}
    js(v/"configurations.js","SONO_CONFIGS",{"labels":LABELS,"cases":cases,"routes":routes,
       "identity":ROUTES,"methods":{"P2":["P2 final map","Actor numbering"],"A1":["A1 fallback","Candidate baseline"]}})
    guide=("# Model B V18 absolute identity review\n\nOpen **viewer/index.html** after extracting the full ZIP. "
           "The Reconstruction selector includes the archived champion, V3 A2 with archived Model B, V17 frozen numbering, "
           "V17 E5 diagnostic and V18 V0 fallback. Use Absolute identity evidence to inspect the same-structure measured alternative, "
           "available landmark support and reason for abstention. The Reference button exposes the evaluator-only candidate-oracle summary. "
           "V18 reused the sealed V17 prediction on the R2 geometry because the discrimination gate did not pass.\n")
    (out/"review"/"START_HERE.md").write_text(guide)
    (v/"START_HERE.md").write_text(guide)
    receipt(out/"review"/"manifest.json",{"cases":receipts,"config_sha256":file_sha256(v/"configurations.js"),
                                           "protocol_sha256":file_sha256(PROTOCOL),"source":str(source)})
    print("Verified V18 viewer exact vertex indices, geometry and emitted levels",len(receipts),flush=True)


def package(out):
    items={}
    for name in ("actor","evaluator","verification","replay","results","review"):
        for p in (out/name).rglob("*"):
            if p.is_file():
                base=out/"review" if p.is_relative_to(out/"review"/"viewer") else out
                items[str(p.relative_to(base))]=p
    for p in out.iterdir():
        if p.is_file() and p.suffix in (".log",".json",".sha256",".psv") and not p.name.startswith("MODEL_B"):
            items[p.name]=p
    items["START_HERE.md"]=out/"review"/"START_HERE.md"
    for p in (*Path("docs/research").glob("PHASE1_MODEL_B_V18*"),*PROTOCOL.parent.iterdir()):
        if p.is_file():
            items[str(p)]=p
    dest=out/RELEASE
    work=dest.with_suffix(".writing")
    checks="".join(f"{file_sha256(p)}  {key}\n" for key,p in sorted(items.items()))
    with ZipFile(work,"w",ZIP_DEFLATED,compresslevel=3) as archive:
        for key,p in sorted(items.items()):
            archive.write(p,key,compress_type=ZIP_STORED if p.suffix in (".webp",".png") else ZIP_DEFLATED)
        archive.writestr("SHA256SUMS",checks)
    with ZipFile(work) as archive:
        failed=archive.testzip()
        if failed:
            raise ValueError(f"Review ZIP failed CRC validation for {failed}")
    work.replace(dest)
    digest=file_sha256(dest)
    dest.with_suffix(".zip.sha256").write_text(f"{digest}  {dest.name}\n")
    print(digest,dest,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("action",choices=("viewer","package"))
    args=cli.parse_args()
    if args.action=="viewer":
        viewer(args.root,args.out)
    else:
        package(args.out)
