"""Publish executed V34 scans and sealed repairs through the offline Replay."""

import argparse
import csv
import json
from pathlib import Path
from shutil import copy2, copytree

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v20_review import package
from .stage1_landmark_v25_review import link_or_copy
from .stage1_landmark_v29_evaluate import reference
from .stage1_landmark_v29_metrics import compare_fixed,diagnostics,fields
from .stage1_landmark_v29_review import overlay
from .stage1_landmark_v31_evaluate import fixed_index
from .stage1_landmark_v33_nested import V17
from .stage1_landmark_v33_review import image_png
from .stage1_landmark_v34_counting import sequential, spatial
from .stage1_landmark_v34_repair import read_map
from .stage1_landmark_v81_data import json_value,receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_a_v3_review import UI,js,packed,read_js

RELEASE = "MODEL_B_V34_ANATOMICAL_REPAIR_AND_SPATIAL_COUNTING_REVIEW.zip"
PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v34/protocol.json")
VARIANT = "V34-Repair"


def decoded(value,dtype):
    from base64 import b64decode
    return np.frombuffer(b64decode(value),dtype=dtype)


def add_repairs(root,out,viewer,config):
    repair = sealed(out/"repair/actor_seal.json")
    config["labels"][VARIANT]="V34 · Baseline-anchored repair"
    config["methods"]["V34-Baseline"]=["Exact E0 + S1","V34"]
    config["methods"]["V34-Emit"]=["V34 actor repair","V34"]
    proof = {}
    for case,p in repair["maps"].items():
        path = Path(p).with_suffix(".npz")
        z, card = read_map(path)
        folder = viewer/"cases"/case
        base = read_js(folder/"V32-E0.js","SONO_CASE")
        old = read_js(folder/"V32-E0-evaluation.js","SONO_EVALUATION")
        rep = base["methods"]["V32Emit"]["representation"]
        np.testing.assert_array_equal(decoded(base["vertex"],"<u4"),z["vertex"])
        np.testing.assert_array_equal(decoded(base["representations"][rep]["membership"],"<i4"),z["membership"])
        np.testing.assert_array_equal(decoded(base["representations"][rep]["semantic"],"u1"),z["part"])
        np.testing.assert_array_equal(decoded(base["methods"]["V32Emit"]["side"],"i1"),z["side"])
        truth,_ = reference(root/V17,case)
        idx = fixed_index(z["xyz_mm"],truth)
        options = {"V34-Baseline":base["methods"]["V32Emit"],
                   "V34-Emit":{**base["methods"]["V32Emit"],"values":packed(z["levels"][0],"u1"),
                               "measuredAssigned":int((z["levels"][0]>0).sum())}}
        evaluations = {"V34-Baseline":old["jointIdentity"]["V32Emit"]}
        old_levels = decoded(options["V34-Baseline"]["values"],"u1")
        fixed = {"fixed_index":idx,"fixed_part":truth["part"],"vertex_index":z["vertex"]}
        displayed = {"V34-Emit":(z["levels"][0],z["side"],card["records"][0])}
        # Show the highest-priority distinct sealed research alternatives in
        # their generation order; the archive retains the complete inventory.
        for i,rec in enumerate(card["records"][1:5],1):
            key = f"V34-Alternative-{i}"
            config["methods"][key] = [f"Repair alternative {i}","V34"]
            options[key] = {**options["V34-Baseline"],"values":packed(z["levels"][i],"u1"),
                            "measuredAssigned":int((z["levels"][i]>0).sum())}
            if rec["anchor"] and rec["anchor"].get("anchor_xyz") is not None:
                options[key]["anchor"] = (np.asarray(rec["anchor"]["anchor_xyz"])*[-1,1,1]).tolist()
            displayed[key]=(z["levels"][i],z["side"],rec)
        side_path=out/"side/actors"/f"{case}.npz"
        if side_path.exists():
            pcard = sealed(side_path.with_suffix(".json"))
            check(side_path,pcard["arrays"])
            side = npz(side_path)
            np.testing.assert_array_equal(side["level"],old_levels)
            for arm,label in (("robot-transverse","Executed transverse side"),("robot_fill","Executed transverse fill"),
                              ("complementary","Virtual transverse side"),("same-plane","Virtual longitudinal side")):
                if arm in side:
                    key = f"V34-Side-{arm}"
                    config["methods"][key] = [label,"V34"]
                    options[key] = {**options["V34-Baseline"],"side":packed(side[arm],"i1")}
                    displayed[key] = (old_levels,side[arm],{"kind":label,"groups":[]})
        integrated = out/"integration"/f"{case}-actor.npz"
        if integrated.exists():
            recorded=sealed(integrated.with_suffix(".json"))
            check(integrated,recorded["arrays"])
            result=npz(integrated)
            np.testing.assert_array_equal(result["xyz"],z["xyz_mm"])
            np.testing.assert_array_equal(result["part"],z["part"])
            np.testing.assert_array_equal(result["side"],z["side"])
            key="V34-C3-Supported"
            config["methods"][key]=["C3-supported pilot decision","V34"]
            options[key]={**options["V34-Baseline"],"values":packed(result["level"],"u1")}
            displayed[key]=(result["level"],z["side"],{"kind":"Measured C3 support","groups":[]})
        panels = base["representationAudit"]["arms"]
        panels = {"V34-Baseline":panels["V32Emit"]}
        restored = z["levels"][0] != old_levels
        for key,(level,side,rec) in displayed.items():
            if key=="V34-Emit":
                panels[key] = {**panels["V34-Baseline"],"recovered":int(restored.sum())}
            else:
                panels[key] = panels["V34-Baseline"].copy()
            panels[key] = {**panels[key],"selectedSource":rec["kind"],"candidateCount":len(z["levels"])}
            evaluations[key]=evaluation(z,level,side,truth,idx,fixed,key)
        payload={**base,"variant":VARIANT,"methods":options,"defaultMethod":"V34-Emit",
                 "representationAudit":{**base["representationAudit"],"arms":panels,
                    "recovered":packed(restored,"u1")}}
        actor = folder/f"{VARIANT}.js"
        evaluator = folder/f"{VARIANT}-evaluation.js"
        js(actor,"SONO_CASE",json_value(payload))
        js(evaluator,"SONO_EVALUATION",json_value({**old,"variant":VARIANT,"jointIdentity":evaluations}))
        config["cases"][case].append(VARIANT)
        config["routes"][case][VARIANT]=VARIANT
        proof[case] = {"actor":file_sha256(actor),"evaluator":file_sha256(evaluator),"options":list(options)}
    return proof


def evaluation(z,level,side,truth,idx,fixed,key):
    identity=fields(z["part"],level,side)
    info,_,_=diagnostics(idx,identity,z["membership"],truth)
    components = compare_fixed(idx,identity,truth)[3]
    return dict(joint=info["lumbar"],denominator=info["lumbar_den"],part=info["part"],
                side=info["side"],level=info["level"],jointOracle=info["partition_oracle"],
                error=packed(overlay({**fixed,f"{key}_matched_components":components},key),"u1"))


def scans(out,viewer):
    observations = out/"observations"
    output={}
    if not (observations/"achieved_poses.csv").exists():
        return output
    with (observations/"achieved_poses.csv").open() as f:
        all_poses={(p["case"],p["arm"],int(p["image"])):float(p["plane_deg"])
                   for p in csv.DictReader(f) if p["plane_deg"] and p["image"]}
    tags = {"longitudinal":"same-plane","robot":"robot-transverse","transverse":"complementary"}
    for path in sorted(observations.glob("*/*/observations.npz")):
        case,arm=path.parts[-3:-1]
        card=sealed(path.with_name("receipt.json"))
        check(path,card["observations"])
        data=npz(path)
        outdir=viewer/"v34-frames"/case/arm
        outdir.mkdir(parents=True,exist_ok=True)
        poses=[]
        for i,image in enumerate(data["frame"]):
            row=outdir/f"{i}.png"
            image_png(data["ultrasound"][i],row)
            plane=all_poses.get((case,tags.get(arm),int(image)))
            if plane is None:
                plane=next((a for k in ("complementary","dense-transverse")
                            if (a:=all_poses.get((case,k,int(image)))) is not None),0)
            poses.append(dict(image=str(row.relative_to(viewer)),pose=data["position"][i].tolist(),
                              plane=plane,lane=int(data["lane"][i])))
        evaluator = outdir/"evaluator.js"
        js(evaluator,"SONO_V34_EVALUATION",{"frames":card["evaluator_frames"],"oracle":card["oracle"]["oracle"]})
        models={}
        for pred in (out/"c3").glob(f"*/predictions/{case}/native.npz"):
            models_dir=pred.parents[2].name
            decision=sealed(out/"c3/training_decision.json")
            if decision["route"]!=arm:
                continue
            rec=sealed(pred.with_suffix(".json"))
            check(pred,rec["probabilities"])
            if rec["observation"]!=card["observations"]:
                raise ValueError("Attempted to display predictions on different measured frames")
            prediction=npz(pred)["probability"]
            cfg=json.loads(PROTOCOL.read_text())
            events=np.where(prediction.max(1)>=cfg["c3"]["event_confidence"],prediction.argmax(1),-1)
            if models_dir=="C3-SLIDE":
                count,tracks=sequential(events),[]
            else:
                count,tracks=spatial(events,-data["position"][:,0],valid=data["valid"],
                         merge_mm=cfg["pilot"]["merge_mm"],maximum_gap_mm=cfg["pilot"]["max_sweep_discontinuity_mm"])
            models[models_dir]=dict(predictions=prediction.round(5).tolist(),tracks=tracks,assignments=count.tolist())
        output.setdefault(case,{})[arm]=dict(frames=poses,evaluation=str(evaluator.relative_to(viewer)),models=models)
    return output


def viewer(root,out):
    previous = out.parent/"sonogym-v33/review/viewer"
    dst = out/"review/viewer"
    if not dst.exists():
        dst.mkdir(parents=True)
        for item in previous.iterdir():
            if item.is_dir():
                copytree(item,dst/item.name,copy_function=link_or_copy)
            else:
                copy2(item,dst/item.name)
    config = read_js(previous/"configurations.js","SONO_CONFIGS")
    repairs=add_repairs(root,out,dst,config)
    views=scans(out,dst)
    js(dst/"v34-counting-data.js","SONO_V34_COUNTING",views)
    copy2(UI/"v34-counting.js",dst/"v34-counting.js")
    page=(previous/"index.html").read_text()
    hook='<select id="method"></select>'
    control='<button type="button" id="v34-open">V34 spatial counting</button>'
    (dst/"index.html").write_text(page.replace(hook,hook+control,1).replace("</body>",
                       (UI/"v34-counting.html").read_text()+"</body>"))
    js(dst/"configurations.js","SONO_CONFIGS",config)
    readme=("# V34 offline review\n\nOpen **viewer/index.html** from the extracted archive. "
            "Choose **V34 · Baseline-anchored repair** to compare maps on the exact E0 measured vertices. "
            "Open **V34 spatial counting** to scrub achieved transverse and longitudinal scan positions. "
            "**Evaluator evidence** is off by default and loads a separate reference layer.\n")
    (dst/"START_HERE.md").write_text(readme)
    (out/"review/START_HERE.md").write_text(readme)
    receipt(out/"review/manifest.json",{"repair":repairs,"scans":{
        c:{arm:len(v["frames"]) for arm,v in bank.items()} for c,bank in views.items()},
        "configuration":file_sha256(dst/"configurations.js")})


def acquisition_receipts(out):
    """Copy achieved workflow receipts while keeping raw reference anatomy off the review export."""
    dst=out/"release_receipts"
    for run in (out/"acquisition",out/"targeted/acquisition"):
        plan=run/"capture_plan.json"
        if not plan.exists():
            continue
        stamp=sealed(plan)
        label="pilot" if run==out/"acquisition" else "fitting_virtual"
        dest=dst/label
        dest.mkdir(parents=True,exist_ok=True)
        receipt(dest/"capture_plan.json",stamp)
        for entry in stamp["entries"]:
            phase="preflight" if entry["case"] in stamp["preflight_cases"] else "full"
            path=run/phase/entry["case"]/entry["arm"]
            target=dest/entry["case"]/entry["arm"]
            target.mkdir(parents=True,exist_ok=True)
            for name in ("raster_commands.jsonl","summary.json","exit_code.txt"):
                if (path/name).is_file():
                    copy2(path/name,target/name)
    assets=out/"asset-preparation"
    if assets.exists():
        target=dst/"fitting_assets"
        target.mkdir(parents=True,exist_ok=True)
        for name in ("prepared_assets.csv","unresolved_ownership_audit.csv",
                     "assets.json","ownership_audit.json","fit_asset_partition.json"):
            if (assets/name).exists():
                copy2(assets/name,target/name)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("action",choices=("viewer","package"))
    p=parser.parse_args()
    if p.action=="viewer":
        viewer(p.root,p.out)
    else:
        acquisition_receipts(p.out)
        package(p.out,RELEASE,PROTOCOL,"PHASE1_MODEL_B_V34*",extra=("repair","side","observations","c3",
                "nested","integration","targeted/supervision","release_receipts"))


if __name__=="__main__":
    main()
