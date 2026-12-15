"""Export measured V35 events and anatomy repairs into the existing Replay."""

import argparse
from pathlib import Path
from shutil import copy2,copytree

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v20_review import package
from .stage1_landmark_v25_review import link_or_copy
from .stage1_landmark_v29_evaluate import reference
from .stage1_landmark_v31_evaluate import fixed_index
from .stage1_landmark_v33_review import image_png
from .stage1_landmark_v34_review import decoded,evaluation
from .stage1_landmark_v81_data import json_value,receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_a_v3_review import UI,js,packed,read_js
from .stage1_model_c_v35_capture import PROTOCOL,V17
from .stage1_model_c_v35_train import relative

RELEASE="MODEL_C_V35_LEARNED_ANATOMICAL_EVENT_COUNTING_REVIEW.zip"
VARIANT="V35-Repair"


def scan_export(out,viewer,case,mode):
    source=out/"dataset"/case/mode
    card=sealed(source/"observations.json")
    check(source/"observations.npz",card["arrays"])
    scan=npz(source/"observations.npz")
    folder=viewer/"v35"/case/mode
    folder.mkdir(parents=True,exist_ok=True)
    loc=out/"results/actor"/case/mode/"map.json"
    pred=out/"models/C4-Relative/predictions"/case/mode/"native.npz"
    actuator=sealed(loc) if loc.is_file() else {}
    if pred.is_file():
        signature=sealed(pred.with_suffix(".json"))
        check(pred,signature["arrays"])
        if signature["scan"]!=card["arrays"]:
            raise ValueError("Replay Model C predictions use a different measured sequence")
        prediction=npz(pred)
    else:
        prediction={}
    labels=[]
    if actuator:
        check(loc.with_suffix(".npz"),actuator["arrays"])
        if actuator["scan"]!=card["arrays"]:
            raise ValueError("Replay repair uses a different measured sequence")
        labels=npz(loc.with_suffix(".npz"))["events"].tolist()
    track_frame={f:t for t in actuator.get("tracks",[]) for f in t["frames"]}
    rows=[]
    n=len(scan["position"])
    for i,im in enumerate(scan["ultrasound"]):
        file=folder/f"{i}.png"
        image_png(im,file)
        position=scan["position"][i]
        previous=max(0,i-1)
        transform=relative(scan["position"],scan["rotation"],np.array([previous]),np.array([i]))[0]
        frame_track=track_frame.get(i)
        links=[]
        if prediction and labels and labels[i]==1:
            associated=prediction["association"][i]
            candidates=[int(j) for j in np.argsort(-associated) if j!=i and labels[j]==1 and associated[j]>0][:5]
            links=[dict(frame=j,association=float(associated[j]),
                        relation=prediction["relation"][i,j].tolist(),
                        distance=float(np.linalg.norm(position-scan["position"][j]))) for j in candidates]
        rows.append(dict(image=str(file.relative_to(viewer)),frame=int(scan["frame"][i]),lane=int(scan["lane"][i]),
                         pose=position.tolist(),relative_translation=(transform[:3]*85).tolist(),
                         relative_rotation_deg=float(np.degrees(np.arccos(np.clip((np.trace(transform[3:].reshape(3,3))-1)/2,-1,1)))),
                         probability=prediction["probability"][i].tolist() if prediction else None,
                         event=labels[i] if labels else None,track=frame_track,links=links))
    actor=folder/"actor.js"
    js(actor,"SONO_V35_SEQUENCE",json_value(dict(frames=rows,relationships=actuator.get("relationships",[]),
                                                 anchor=actuator.get("anchor"),changes=len(actuator.get("claim",{})))))
    t=source/"supervision.json"
    evaluator=None
    if t.is_file():
        target=sealed(t)
        check(t.with_suffix(".npz"),target["arrays"])
        ref=npz(t.with_suffix(".npz"))
        evaluator=folder/"evaluator.js"
        js(evaluator,"SONO_V35_REFERENCE",json_value(dict(events=ref["event"].tolist(),ordinal=ref["ordinal"].tolist(),
                             traces=target["reference_event_windows"],complete=target["summary"]["complete"])))
    return dict(actor=str(actor.relative_to(viewer)),
                evaluator=None if evaluator is None else str(evaluator.relative_to(viewer)),frames=n)


def map_export(root,out,viewer,case,config):
    folder=viewer/"cases"/case
    base=read_js(folder/"V34-Repair.js","SONO_CASE")
    old=read_js(folder/"V34-Repair-evaluation.js","SONO_EVALUATION")
    truth,_=reference(root/V17,case)
    options={"V35-V34":base["methods"]["V34-Emit"]}
    body={"V35-V34":old["jointIdentity"]["V34-Emit"]}
    panels={"V35-V34":base["representationAudit"]["arms"]["V34-Emit"]}
    for loc in sorted((out/"results/actor"/case).glob("*/map.npz")):
        signature=sealed(loc.with_suffix(".json"))
        check(loc,signature["arrays"])
        z=npz(loc)
        np.testing.assert_array_equal(decoded(base["vertex"],"<u4"),z["vertex"])
        index=fixed_index(z["xyz_mm"],truth)
        fixed={"fixed_index":index,"fixed_part":truth["part"],"vertex_index":z["vertex"]}
        for subset in ("unrestricted","safeguarded"):
            method=f"V35-{loc.parent.name}-{subset}"
            config["methods"][method]=[f"{loc.parent.name} {subset}","V35"]
            options[method]={**options["V35-V34"],"values":packed(z[subset],"u1"),
                             "measuredAssigned":int((z[subset]>0).sum())}
            body[method]=evaluation(z,z[subset],z["side"],truth,index,fixed,method)
            panels[method]={**panels["V35-V34"],"selectedSource":"C4 measured event support"}
    default=next((k for k in ("V35-sweep-safeguarded","V35-direct-safeguarded") if k in options),"V35-V34")
    js(folder/f"{VARIANT}.js","SONO_CASE",json_value({**base,"variant":VARIANT,"methods":options,
        "defaultMethod":default,"representationAudit":{**base["representationAudit"],"arms":panels}}))
    js(folder/f"{VARIANT}-evaluation.js","SONO_EVALUATION",json_value({**old,"variant":VARIANT,"jointIdentity":body}))
    config["routes"][case][VARIANT]=VARIANT
    config["cases"][case].append(VARIANT)


def viewer(root,out):
    previous=out.parent/"sonogym-v34/review/viewer"
    location=out/"review/viewer"
    location.mkdir(parents=True,exist_ok=True)
    for item in previous.iterdir():
        if item.is_dir():
            if not (location/item.name).exists():
                copytree(item,location/item.name,copy_function=link_or_copy)
        else:
            copy2(item,location/item.name)
    cfg=read_js(previous/"configurations.js","SONO_CONFIGS")
    cfg["labels"][VARIANT]="V35 · C4 numbering evidence"
    cfg["methods"]["V35-V34"]=["V34 incumbent","V35"]
    data={}
    rows=sealed(out/"dataset/dataset.json")["records"]
    for r in rows:
        if r["role"]=="fit" or not r["valid"]:
            continue
        case,mode=r["case"],r["arm"]
        data.setdefault(case,{})[mode]=scan_export(out,location,case,mode)
    for case in data:
        if (out/"results/actor"/case).exists():
            map_export(root,out,location,case,cfg)
    js(location/"configurations.js","SONO_CONFIGS",cfg)
    js(location/"v35-index.js","SONO_V35_INDEX",json_value(data))
    html=(previous/"index.html").read_text()
    hook='<select id="method"></select>'
    if hook not in html:
        raise ValueError("Expected Replay selector")
    html=html.replace(hook,hook+'<button type="button" id="v35-open">V35 event tracks</button>',1)
    html=html.replace("</body>",(UI/"v35-events.html").read_text()+"</body>")
    (location/"index.html").write_text(html)
    copy2(UI/"v35-events.js",location/"v35-events.js")
    text=("# V35 offline review\n\nOpen **viewer/index.html** after extraction. "
          "Use **V35 event tracks** for registered B-mode, gap evidence and count hypotheses. "
          "Enable the reference toggle to load the separate evaluator data. "
          "Choose **V35 · C4 numbering evidence** to compare measured maps.\n")
    (out/"review/START_HERE.md").write_text(text)
    (location/"START_HERE.md").write_text(text)
    if (out/"dataset/annotation_panel.png").is_file():
        copy2(out/"dataset/annotation_panel.png",out/"review/annotation_panel.png")
    receipt(out/"review/manifest.json",dict(observations=data,configuration=file_sha256(location/"configurations.js")))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("action",choices=("viewer","package"))
    a=p.parse_args()
    if a.action=="viewer":
        viewer(a.root,a.out)
    else:
        for stage in ("acquisition",):
            src=a.out/stage/"capture_plan.json"
            records=sealed(src)
            target=a.out/"release_receipts"
            target.mkdir(parents=True,exist_ok=True)
            receipt(target/"capture_plan.json",records)
            for e in records["entries"]:
                phase="preflight" if e["case"] in records["preflight_cases"] else "full"
                base=a.out/stage/phase/e["case"]/e["arm"]
                dest=target/e["case"]/e["arm"]
                dest.mkdir(parents=True,exist_ok=True)
                plan=a.out/stage/"plans"/e["case"]/e["arm"]/"protocol.yaml"
                check(plan,e["protocol"])
                copy2(plan,dest/"protocol.yaml")
                copy2(plan.with_suffix(".sha256"),dest/"protocol.sha256")
                for f in ("summary.json","raster_commands.jsonl","exit_code.txt",
                          "public/frames.jsonl","public/direct_poses.jsonl"):
                    if (base/f).is_file():
                        copy2(base/f,dest/Path(f).name)
        package(a.out,RELEASE,PROTOCOL,"PHASE1_MODEL_C_V35*",
                extra=("audit","audit_surfaces","dataset","models","release_receipts"))


if __name__=="__main__":
    main()
