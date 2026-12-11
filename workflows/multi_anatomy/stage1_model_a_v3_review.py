"""Export V3 on the existing calibrated Pipeline Replay interface."""

from base64 import b64decode, b64encode
from pathlib import Path
from shutil import copy2, copytree
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile
import json
import os

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v92_evaluate import npz
from .stage1_multilane_clouds import read_cloud


REPLAY="stage1-pipeline-replay-bmode-20261211"
V2="stage1-model-a-v2-20261211"
UI=Path("workflows/multi_anatomy/pipeline_replay")
LABELS={"E0":"Archived Model A + P2","V2":"Model A V2","E1":"V3 scratch",
        "E3":"V3 fine-tuned","E4":"V3 additive"}


def js(path,name,value):
    path.write_text(f"window.{name}="+json.dumps(value,separators=(",",":"),allow_nan=False)+";\n")


def read_js(path,name):
    return json.loads(path.read_text().strip().removeprefix(f"window.{name}=").removesuffix(";"))


def packed(array,dtype):
    return b64encode(np.array(array,dtype=dtype,order="C").tobytes()).decode("ascii")


def measured_payload(template,actor,measured,raw,ref,metrics,variant):
    xyz=measured["xyz_mm"]
    level=measured["level"]
    native=metrics["native"]["numbering"]
    a1=maps(measured,actor["baseline_numbering"])[0]
    _ref=(ref["reference_level"]>0)&np.isin(ref["reference_part"],(0,1,2))
    np.testing.assert_equal(int(_ref.sum()),native["qualified"])
    np.testing.assert_equal(int((_ref&(level==ref["reference_level"])).sum()),native["correct"])
    methods={}
    representations={"J-Long":{"membership":packed(measured["membership"],"<i4"),
                              "semantic":packed(measured["semantic"],"u1")}}
    def add(key,guess,rep,anchor):
        methods[key]={"values":packed(guess,"u1"),"representation":rep,
                      "anchor":anchor["anchor_xyz"] if anchor.get("valid") else None,
                      "correct":int((_ref&(guess==ref["reference_level"])).sum()),
                      "qualified":int(_ref.sum()),"assigned":int((_ref&(guess>0)).sum())}
    add("P2",level,"J-Long",actor["numbering"]["anchor"])
    add("A1",a1,"J-Long",actor["baseline_numbering"]["anchor"])
    if "R2_membership" in measured:
        representations["R2"]={"membership":packed(measured["R2_membership"],"<i4"),
                               "semantic":packed(measured["R2_semantic"],"u1")}
        add("R2",measured["R2_level"],"R2",actor["official_numbering"]["anchor"])
    if variant=="E0":
        np.testing.assert_array_equal(np.frombuffer(b64decode(template["xyz"]),dtype="<f4").reshape(-1,3),xyz)
        np.testing.assert_array_equal(np.frombuffer(b64decode(template["vertex"]),dtype="<u4"),measured["vertex_index"])
        representations.update(template["representations"])
        for name in ("R2","H0","C1","M0"):
            if name in template["methods"]:
                methods[name]=dict(template["methods"][name])
                legacy=np.frombuffer(b64decode(methods[name]["values"]),dtype="u1")
                methods[name].update(correct=int((_ref&(legacy==ref["reference_level"])).sum()),
                                    qualified=int(_ref.sum()),assigned=int((_ref&(legacy>0)).sum()))
    order=np.argsort(raw["frame"],kind="stable")
    sequence=raw["frame"][order]
    frames=[{**f,"start":int(np.searchsorted(sequence,f["sequence"],side="left")),
                   "end":int(np.searchsorted(sequence,f["sequence"],side="right"))} for f in template["frames"]]
    np.testing.assert_equal(sum(f["end"]-f["start"] for f in frames),len(sequence))
    vertices={int(c):np.median(xyz[measured["membership"]==c],axis=0) for c in np.unique(measured["membership"]) if c>=0}
    graph=np.array([[vertices[i],vertices[j]] for i,j in actor["edges"]],dtype=np.float32)
    result={**{k:template[k] for k in ("id","cohort","stage","lanes","columns","perSheet")},
            "variant":variant,"frames":frames,"pointCount":len(xyz),"rawCount":len(order),
            "xyz":packed(xyz,"<f4"),"vertex":packed(measured["vertex_index"],"<u4"),
            "rawXYZ":packed(raw["xyz_mm"][order],"<f4"),"rawVoxel":packed(measured["raw_to_fused"][order],"<u4"),
            "rawRow":packed(raw["pixel_row"][order],"<u2"),"rawCol":packed(raw["pixel_col"][order],"<u2"),
            "rawScore":packed(raw["score"][order],"<f4"),"methods":methods,"representations":representations,
            "graph":packed(graph,"<f4")}
    if variant=="E4":
        result["additionsFrom"]=metrics["additions_from"]
    reference={"id":template["id"],"variant":variant,"owner":packed(np.where(_ref,ref["reference_level"],0),"u1")}
    return result,reference


def viewer(root,out):
    original=root/REPLAY/"viewer"
    v2=root/V2
    review=out/"review"/"viewer"
    review.mkdir(parents=True,exist_ok=True)
    for name in ("cases","isaac-sim"):
        target=review/name
        if not target.exists():
            copytree(original/name,target,copy_function=os.link)
    for name in ("index-data.js","scan-calibration.js","audit.json","isaac-render.html"):
        copy2(original/name,review/name)
    for name in ("viewer.js","viewer.css","scan-display.js","fusion.js","START_HERE.md"):
        copy2(UI/name,review/name)
    page=(UI/"index.html").read_text().replace("<!-- review-configurations -->","<script defer src=\"configurations.js\"></script>")
    (review/"index.html").write_text(page)
    availability={}
    routes=sealed(out/"detector_lock.json")["routes"]
    for sid in sorted(routes):
        folder=review/"cases"/sid
        template=read_js(original/"cases"/sid/"case.js","SONO_CASE")
        availability[sid]=[]
        for variant in LABELS:
            if variant!="V2" and variant not in routes[sid]:
                continue
            a="E1" if variant=="V2" else variant
            source=v2 if variant=="V2" else out
            card=sealed(source/"evaluation"/f"{sid}.json")
            p=source/"evaluation"/f"{sid}.npz"
            check(p,card["reference_sha256"])
            evaluator=npz(p)
            actor_path=source/"pipeline"/a/sid
            actor=sealed(actor_path/"actor.json")
            check(actor_path/"prediction.npz",actor["sha256"])
            measured=npz(actor_path/"prediction.npz")
            np.testing.assert_array_equal(evaluator[f"{a}_vertex_index"],measured["vertex_index"])
            raw=read_cloud(Path(actor["reconstruction_dir"])/"A_raw.npz")
            metrics=card["e2e"][a]
            if variant=="E4":
                metrics["additions_from"]=sealed(Path(actor["reconstruction_dir"])/"actor.json")["baseline_fused"]
            payload,ref=measured_payload(template,actor,measured,raw,
                          {key:evaluator[f"{a}_{key}"] for key in ("reference_level","reference_part")},metrics,variant)
            js(folder/f"{variant}.js","SONO_CASE",payload)
            js(folder/f"{variant}-evaluation.js","SONO_EVALUATION",ref)
            availability[sid].append(variant)
    js(review/"configurations.js","SONO_CONFIGS",{"labels":LABELS,"cases":availability,
                                               "methods":{"P2":["V16.4 P2","Frozen actor numbering"]}})
    (out/"review"/"START_HERE.md").write_text(
        "# Model A V3 replay review\n\nOpen **viewer/index.html** after extracting the full ZIP. "
        "Use **Reconstruction** to choose archived P2, V2, V3 scratch, available fine-tuning or gated additive output. "
        "The case selector includes all 44 anatomies. Scan reuses the original calibrated B-mode frames with the selected "
        "model's measured returns. Number defaults to V16.4 P2. The Reference button loads a separate evaluator payload.\n")
    print("Exported calibrated replay configurations",len(availability),
          {k:sum(k in items for items in availability.values()) for k in LABELS},flush=True)


def package(root,out):
    review=out/"review"
    items={}
    for name in ("review","evaluation","fits","folds"):
        for p in (out/name).rglob("*"):
            if p.is_file():
                items[str(p.relative_to(out))]=p
    for sid,values in sealed(out/"detector_lock.json")["routes"].items():
        for arm in (*values,"V2"):
            actual="E1" if arm=="V2" else arm
            case=(root/V2 if arm=="V2" else out)/"pipeline"/actual/sid
            for name in ("prediction.npz","actor.json","actor.sha256"):
                items[f"predictions/{arm}/{sid}/{name}"]=case/name
            rec=Path(sealed(case/"actor.json")["reconstruction_dir"])
            for name in ("A_raw.npz","A_fused.npz","columns.npz","actor.json","actor.sha256","inference.json"):
                if (rec/name).exists():
                    items[f"reconstructions/{arm}/{sid}/{name}"]=rec/name
    for p in out.iterdir():
        if p.is_file() and p.suffix in (".json",".log",".sha256",".csv") and not p.name.startswith("MODEL_A_V3"):
            items[p.name]=p
    items["START_HERE.md"]=out/"review"/"START_HERE.md"
    for p in Path("experiments/multi_anatomy/stage1_model_a_v3").iterdir():
        if p.is_file():
            items[str(p)]=p
    for p in sorted(Path("docs/research").glob("PHASE1_MODEL_A_V3*")):
        items[str(p)]=p
    output=out/"MODEL_A_V3_END_TO_END_REVIEW.zip"
    pending=output.with_suffix(".writing")
    hashes="".join(f"{file_sha256(p)}  {name}\n" for name,p in sorted(items.items()))
    with ZipFile(pending,"w",ZIP_DEFLATED,compresslevel=3) as archive:
        for name,p in sorted(items.items()):
            mode=ZIP_STORED if p.suffix in (".webp",".npz",".png",".pt") else ZIP_DEFLATED
            archive.write(p,name,compress_type=mode)
        archive.writestr("SHA256SUMS",hashes)
    with ZipFile(pending) as archive:
        problem=archive.testzip()
        if problem:
            raise ValueError(problem)
    pending.replace(output)
    digest=file_sha256(output)
    output.with_suffix(".zip.sha256").write_text(f"{digest}  {output.name}\n")
    print(digest,output,flush=True)


if __name__=="__main__":
    import sys
    action,root,out=sys.argv[1:]
    {"viewer":viewer,"package":package}[action](Path(root),Path(out))
