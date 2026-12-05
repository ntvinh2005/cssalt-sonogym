"""Export measured anatomical maps and extend the V5.1 WebGL review."""

import argparse
from base64 import b64decode
import copy
import csv
import json
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, read_samples, sealed
from .stage1_landmark_v6_train import freeze
from .stage1_landmark_v61_study import raw_sources
from .stage1_landmark_v7 import CLASSES, SIDES, identity
from .stage1_landmark_v7_study import PROTOCOL, reference, verify
from .stage1_multilane_review import encode

SEMANTIC = np.array([[.58,.62,.66],[.08,.46,.75],[.94,.46,.14],[.13,.56,.33],[.54,.24,.73],[.49,.52,.56]])
LEVEL = np.array([[.61,.64,.67],[.84,.22,.35],[.81,.56,.13],[.25,.59,.30],[.16,.51,.82],[.10,.64,.59]])
SCENES = ("s0010","s1365","s1336","s1082","s1082_recovery")


def mode(colors, part, level):
    return np.where((part==3)[:,None],SEMANTIC[4],colors[level])


def raw_views(base, original, shifted, count):
    scene=copy.deepcopy(base)
    old_xyz=np.frombuffer(b64decode(scene["layers"]["A_fused"]["xyz"]),dtype="<i2").reshape(-1,3)/10.
    assert len(old_xyz)==count
    offset=old_xyz[0]-shifted[0]
    scene["layers"]["A_fused"]["xyz"]=encode(np.rint(shifted*10),"<i2")
    for key,val in scene["layers"].items():
        if key!="A_fused":
            coordinates=np.frombuffer(b64decode(val["xyz"]),dtype="<i2").reshape(-1,3)/10.
            val["xyz"]=encode(np.rint((coordinates-offset)*10),"<i2")
    assert np.max(np.abs(old_xyz-offset-shifted))<.11
    assert np.array_equal(original,np.arange(count))
    return scene


def membership(source):
    valid=source["map"]>=0
    result={}
    for k in ("frame","lane"):
        pairs=np.unique(np.column_stack((source[k][valid],source["map"][valid])),axis=0)
        keys,lo=np.unique(pairs[:,0],return_index=True)
        result[k]={str(k):encode(v[:,1],"<u2") for k,v in zip(keys,np.split(pairs,lo[1:]))}
    return result


def export_maps(out,sid,record,arr,decision,receipt,cal):
    root=out/"maps"/sid
    root.mkdir(exist_ok=True,parents=True)
    xyz=record["xyz"]
    part,lv,side=[arr[k] for k in ("part","level","side")]
    index=np.arange(len(xyz))
    relative=arr.get("relative")
    known=(part==3)|((lv>0)&(part>=0)&(part<3)&(side>=0))
    ids=np.array([identity(int(p),int(l),int(s)) for p,l,s in zip(part,lv,side)])
    states=np.array(["unresolved measured surface"]*len(xyz),dtype="<U70")
    for q in decision["regions"]:
        states[q["vertices"]]=q["status"]
    data={**arr,"vertex_index":index,"xyz_mm":xyz,"anatomical_identity":ids,
          "assignment_status":states,"complete_identity":known,
          "calibration_gate_passed":np.asarray(cal["calibration_gate_passed"])}
    np.savez_compressed(root/"anatomical_map.npz",**data)
    with (root/"anatomical_map.csv").open("w",newline="") as file:
        w=csv.writer(file)
        w.writerow(("vertex_index","x_mm","y_mm","z_mm","region_id","semantic_class","semantic_confidence",
                    "vertebral_level","level_confidence","laterality","laterality_confidence","anatomical_identity","assignment_status","calibration_gate_passed")
                   + (("relative_position",) if relative is not None else ()))
        for i,(x,y,z) in enumerate(xyz):
            w.writerow((i,float(x),float(y),float(z),int(arr["region_id"][i]),
                        CLASSES[part[i]] if part[i]>=0 else "UNKNOWN",float(arr["confidence"][i]),
                        f"L{lv[i]}" if lv[i] else "UNKNOWN",float(arr["level_confidence"][i]),
                        SIDES[side[i]] if side[i]>=0 else "UNKNOWN",float(arr["side_confidence"][i]),
                        ids[i],states[i],cal["calibration_gate_passed"])
                        + ((int(relative[i]),) if relative is not None else ()))
    colors=mode(LEVEL,part,lv)
    fields=[("x","<f8"),("y","<f8"),("z","<f8"),("red","u1"),("green","u1"),("blue","u1"),
                                ("vertex_index","<u4"),("level","u1"),("part","i1"),("side","i1")]
    if relative is not None:
        fields.append(("relative_position","<u2"))
    ply=np.empty(len(xyz),dtype=fields)
    if relative is not None:
        ply["relative_position"]=relative
    for j,k in enumerate(("x","y","z")):
        ply[k]=xyz[:,j]
    for j,k in enumerate(("red","green","blue")):
        ply[k]=np.rint(colors[:,j]*255).astype("u1")
    ply["vertex_index"]=index
    ply["level"],ply["part"],ply["side"]=lv,part,side
    with (root/"anatomical_map.ply").open("wb") as fp:
        header=f"""ply
format binary_little_endian 1.0
comment Measured robot-base millimetres. Level colours. Research diagnostics.
element vertex {len(xyz)}
property double x
property double y
property double z
property uchar red
property uchar green
property uchar blue
property uint vertex_index
property uchar level
property char part
property char side
{("property ushort relative_position" + chr(10)) if relative is not None else ""}end_header
"""
        fp.write(header.encode("ascii"))
        fp.write(ply.tobytes())
    idx={}
    for i,q in enumerate(decision["regions"]):
        idx.setdefault(q["identity"],[]).append(i)
    metadata={}
    if relative is not None:
        metadata={k:decision[k] for k in ("relative_positions_mm","numbering_hypotheses","alignment_alternatives","transition_reason","transition_supported","compared_level_arrays","sequence_trace","start_evidence") if k in decision}
    freeze(root/"anatomical_regions.json",{
        "session":sid,"original_cloud_sha256":record["row"]["cloud_sha256"],
        "calibration_gate_passed":cal["calibration_gate_passed"],"calibration_sha256":receipt["calibration_sha256"],
        "config_sha256":cal["protocol_sha256"],"algorithm_sha256":cal["algorithm_sha256"],
        "model_a_dependencies_sha256":cal["model_a_sha256"],"semantic_predictions_sha256":cal["semantic_sha256"],
        "model":"R2-61","decoder":cal["selected"],"axis_order":"robot base XYZ millimetres",
        "point_count":len(xyz),"part_codes":list(CLASSES),"side_codes":list(SIDES),"identity_index":idx,
        "regions":decision["regions"],"anchor":decision["anchor"],"sequences":decision["sequences"],
        "cross_sequence_refinements":decision["cross_sequence_refinements"],"midline":decision["midline"],
        "files_sha256":{f.name:file_sha256(f) for f in root.glob("anatomical_map.*")},**metadata})
    return known


def atlas_payload(decision, arr, known, cfg, raw, ref_by_region):
    basis=np.array(cfg["orientation"])
    regions=[]
    for i,q in enumerate(decision["regions"]):
        r={k:q[k] for k in ("identity","part","level","side","confidence","level_confidence","side_confidence",
                             "sequence","status","alternatives","sacrum_relative_mm","vertices")}
        r.update(id=i,count=len(q["vertices"]),anchor_view_mm=(np.array(q["position"])@basis).tolist(),
                 frames=len(q["frames"]),lanes=len(q["lanes"]))
        for key in ("relative","relative_confidence","source_region","subdivided","sequence_fragment","signed_mm","state","filter_reason","deep_overlap"):
            if key in q:
                r[key]=q[key]
        r["reference"]=ref_by_region.get(i)
        regions.append(r)
    anchor={k:v for k,v in decision["anchor"].items() if k!="vertices"}
    if "anchor_xyz" in anchor:
        anchor["anchor_view_mm"]=(np.array(anchor["anchor_xyz"])@basis).tolist()
    visits=membership(raw)
    return {"arrays":{"part":encode(arr["part"]+1,"u1"),"side":encode(arr["side"]+1,"u1"),
                     "level":encode(arr["level"],"u1"),"region":encode(arr["region_id"]+1,"<u2"),
                     "known":encode(known,"u1"),
                     "confidence":encode(np.rint(np.where(arr["part"]==3,arr["confidence"],arr["level_confidence"])*255),"u1")},
            "regions":regions,"anchor":anchor,"primary":decision["primary"],"transition":decision["transition_supported"],
            "sequences":decision["sequences"],"refinements":decision["cross_sequence_refinements"],
            "numbered":int(np.sum(arr["level"]>0)),"frames":visits["frame"],"lanes":visits["lane"]}


def actor_scene(scene):
    result=copy.deepcopy(scene)
    for k in tuple(result["layers"]):
        if result["layers"][k].get("offline"):
            del result["layers"][k]
            continue
        for field in ("semanticReference","semanticOriginal","semanticCoarse","semanticFine","semanticQuality","level","error"):
            result["layers"][k].pop(field,None)
    for mode in result["v5"]["predictions"].values():
        mode.pop("semanticError",None)
    result["v7"].pop("offline")
    for q in result["v7"]["regions"]:
        q.pop("reference",None)
    return result


def panel(out,sid,xyz,scene,arr,semantic,ref,errors):
    fig,axes=plt.subplots(3,6,figsize=(21,10),layout="constrained",facecolor="white")
    p=arr["part"];l=arr["level"]
    heading=("Measured surfaces","Frozen R2 part evidence","Sacral edge and sequences",
             "Absolute levels","Annotated measured map","Reference and identity errors")
    for row,(view,axs) in enumerate(zip(("posterior","lateral","oblique"),axes)):
        cam=np.array(scene["cameras"][view])[:2]
        xy=xyz@cam.T
        v7=scene["v7"]
        colors=[np.tile([.26,.38,.47],(len(xyz),1)),SEMANTIC[semantic+1],SEMANTIC[p+1],
                mode(LEVEL,p,l),mode(LEVEL,p,l),ref]
        for col,ax in enumerate(axs):
            ax.scatter(*xy.T,c=colors[col],s=1.5,linewidth=0,alpha=.92,rasterized=True)
            ax.set_aspect("equal")
            ax.set_xticks([]);ax.set_yticks([])
            for spine in ax.spines.values():spine.set_color("#d4d9de")
            if col==0:ax.set_ylabel(view.capitalize(),fontsize=11)
            if row==0:ax.set_title(heading[col],fontsize=10.5)
        for i,(name,group) in enumerate(v7["sequences"].items()):
            pts=[v7["regions"][obs["regions"][0]]["anchor_view_mm"] for obs in group["observations"]]
            if pts:
                axs[2].plot(*(np.array(pts)@cam.T).T,marker=".",ms=2,lw=1.2,c=SEMANTIC[{"TP":1,"SAP":2,"SP":3}[name.split("_")[0]]])
        a=v7["anchor"].get("anchor_view_mm")
        if a:
            h=np.array(a)@cam.T
            axs[2].scatter(h[0],h[1],facecolors="none",edgecolors="#8220a3",s=65,linewidths=1.4)
            axs[2].annotate("Sacral edge",h,xytext=(7,-9),textcoords="offset points",fontsize=7)
        placed=[]
        used=set()
        for q in sorted(v7["regions"],key=lambda q:-q["count"]):
            if q["identity"] in used or (not q["level"] and q["part"]!=3):continue
            k=np.array(q["anchor_view_mm"])@cam.T
            if any(abs(k[0]-z[0])<17 and abs(k[1]-z[1])<11 for z in placed):continue
            label=q["identity"].replace("_SIDE_UNKNOWN"," ?").replace("_"," ")
            axs[4].annotate(label,k,xytext=(4,5),textcoords="offset points",fontsize=6.8,
                            bbox={"fc":"white","ec":"none","alpha":.87,"pad":1.3})
            placed.append(k);used.add(q["identity"])
            if len(placed)>=12:break
        bad=errors==2
        axs[-1].scatter(*xy[bad].T,s=4,facecolors="none",edgecolors="#b51d27",linewidths=.5)
    fig.suptitle(sid+" · measured posterior ultrasound surfaces · offline comparison",fontsize=15)
    fig.savefig(out/f"{sid}_anatomical_panels.png",dpi=175)
    plt.close(fig)


def render(source,v51,v6,v62,out):
    cfg=read_json(PROTOCOL)
    cal=verify(out,source,v51,v6,v62)
    seal=sealed(out/"predictions.json")
    scoring=sealed(out/"evaluation.json")
    check(out/"predictions.json",scoring["prediction_sha256"])
    check(out/"calibration.json",scoring["calibration_sha256"])
    _,samples=read_samples(source,v6,{"training","calibration","evaluation"},True)
    path=v51/"semantic_recovery.html"
    raw=path.read_text()
    legacy=json.loads(re.search(r'<script id="dataset" type="application/json">(.*?)</script>',raw,re.S)[1])
    assert set(legacy)==set(samples)
    template=Path(__file__).with_name("stage1_multilane_viewer.html").read_text()
    plugin=Path(__file__).with_name("stage1_landmark_v7_viewer.js").read_text()
    template=template.replace("/* V7_VIEWER_EXTENSION */",plugin).replace("Phase 1 ultrasound surfaces","Measured spine anatomical map")
    template=template.replace("<body>",'<body class="anatomicalMap">')
    template=template.replace("drag to rotate · scroll to zoom","drag to rotate · Shift-drag to pan · scroll to zoom")
    gate="Calibration gate passed" if cal["calibration_gate_passed"] else "Calibration gate failed"
    template=template.replace("</header>",f'<p>{gate}. Research inference on measured surfaces.</p></header>')
    actor={}; viewer={}
    for sid,r in samples.items():
        mark=seal["sessions"][sid][cfg["checkpoint"]]
        f=out/"actor"/f"{sid}_{cfg['checkpoint']}.npz";j=f.with_suffix(".json")
        check(f,mark["npz_sha256"]);check(j,mark["json_sha256"])
        d=sealed(j); chosen=cal["selected"]; decision=d["arms"][chosen]
        assert d["cloud_sha256"]==legacy[sid]["v5"]["cloud_sha256"]==r["row"]["cloud_sha256"]
        with np.load(f,allow_pickle=False) as z:
            arr={k.split("__")[1]:z[k] for k in z.files if k.startswith(chosen+"__")}
            xyz=z["xyz_mm"]; indices=z["vertex_index"]
            np.testing.assert_array_equal(xyz,r["xyz"])
            probability=z["semantic_probability"]
            shifted=xyz-np.array(d["origin_mm"])
        scene=raw_views(legacy[sid],indices,shifted,len(xyz))
        for name in tuple(scene["v5"]["predictions"]):
            if name not in (cfg["checkpoint"],cfg["comparison"]):
                del scene["v5"]["predictions"][name]
        for name,p in ((cfg["checkpoint"],probability),(cfg["comparison"],None)):
            if p is None:
                with np.load(out/"actor"/f"{sid}_{name}.npz",allow_pickle=False) as z:p=z["semantic_probability"]
            scene["v5"]["predictions"][name]={"semanticPred":encode(p.argmax(1)+1,"u1"),
                                              "semanticConfidence":encode(np.rint(p.max(1)*255),"u1")}
        known=export_maps(out,sid,r,arr,decision,seal,cal)
        item=scoring["sessions"][sid][cfg["checkpoint"]][chosen]["region_identity"]["by_region"]
        ref_by={a["region"]:a["reference"] for a in item}
        scene["v7"]=atlas_payload(decision,arr,known,cfg,raw_sources(source,sid,r),ref_by)
        l,p,s,_,sac,joint=reference(r)
        index=l*31+(p+1)*5+s+1
        index=np.where(joint,index,0)
        check_id=np.where(sac,arr["part"]==3,(l==arr["level"])&(p==arr["part"])&(s==arr["side"]))
        errors=np.where(~joint,0,np.where(check_id,1,np.where(known,2,3)))
        scene["v7"]["offline"]={"identity":encode(index,"<u2"),"error":encode(errors,"u1")}
        viewer[sid]=scene
        actor[sid]=actor_scene(scene)
        if sid in SCENES:
            panel(out,sid,shifted,scene,arr,probability.argmax(1),mode(LEVEL,p,l),errors)
    for key,scenes in (("anatomical_spine_map",viewer),("anatomical_spine_map_actor",actor)):
        data=json.dumps(scenes,separators=(",",":")).replace("</","<\\/")
        html=template.replace("__DATA__",data)
        if key.endswith("_actor"):
            html=html.replace('<option value="evaluator">Offline evaluator</option>',"")
        final=out/(key+".html")
        final.write_text(html)
        print(key,file_sha256(final),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","v51","v6","v62","out"):
        parser.add_argument(key,type=Path)
    a=parser.parse_args()
    render(a.source,a.v51,a.v6,a.v62,a.out)
