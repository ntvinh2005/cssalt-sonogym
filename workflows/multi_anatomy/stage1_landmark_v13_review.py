"""Export exact measured maps and separate actor and evaluator WebGL pages."""

import argparse
import csv
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v7_review import membership
from .stage1_landmark_v7_study import json_value
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v9_evaluate import score_prediction
from .stage1_landmark_v9_review import PREFIX, build_view, evaluation_layers, load_geometry, save_viewer, viewer_template
from .stage1_landmark_v101_review import index
from .stage1_landmark_v13_data import reference_data, scenes
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v13_run import sealed_configuration
from .stage1_multilane_review import cameras, encode

NAMES=("TP","SAP","SP","Sacrum","Other")
LAYOUT=[("vertex_index","<i4"),("x","<f4"),("y","<f4"),("z","<f4"),("semantic","u1"),
        ("instance","<i4"),("level","u1"),("relative","u1"),("side","i1"),("flags","u1")]
PLY_TYPES=({"i":"int","f":"float","u":"uchar"}, {"i":"char","f":"float","u":"uchar"})


def numerical(folder, xyz, indices, pred, absolute, relative, side, flags):
    folder.mkdir(parents=True,exist_ok=True)
    part=pred["semantic"]
    word=np.array([("Sacrum" if p==3 else "Other" if p==4 else
                   f"L{v}_{NAMES[p]}" if v else "UNKNOWN_LEVEL") for p,v in zip(part,absolute)])
    array=np.empty(len(xyz),dtype=LAYOUT)
    for name,value in zip(array.dtype.names,(indices,*xyz.T,part,pred["membership"],absolute,relative,side,flags)):
        array[name]=value
    result={}
    result["map.npz"]=emit(folder/"map.npz", xyz_mm=xyz, vertex_index=indices, semantic=part,
                           instance=pred["membership"],level=absolute,relative=relative,side=side,flags=flags,
                           anatomical_label=word)
    with (folder/"map.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow((*array.dtype.names,"anatomical_label"))
        w.writerows([(*row,label) for row,label in zip(array.tolist(),word)])
    with (folder/"map.ply").open("wb") as f:
        props=[f"property {PLY_TYPES[typ[-1]=='1'][np.dtype(typ).kind]} {name}" for name,typ in LAYOUT]
        f.write(("\n".join(("ply","format binary_little_endian 1.0",f"element vertex {len(xyz)}",*props,"end_header",""))).encode())
        array.tofile(f)
    with np.load(folder/"map.npz",allow_pickle=False) as f:
        for a,b in ((f["xyz_mm"],xyz),(f["vertex_index"],indices),(f["instance"],pred["membership"]),(f["level"],absolute)):
            np.testing.assert_array_equal(a,b)
    with (folder/"map.ply").open("rb") as f:
        while f.readline()!=b"end_header\n":
            pass
        np.testing.assert_array_equal(np.fromfile(f,dtype=LAYOUT),array)
    with (folder/"map.csv").open(newline="") as f:
        rd=csv.reader(f)
        next(rd)
        disk=list(rd)
        np.testing.assert_array_equal(np.array([row[:len(LAYOUT)] for row in disk],dtype=float),
                                      np.column_stack([array[n] for n in array.dtype.names]))
        np.testing.assert_array_equal([row[-1] for row in disk],word)
    for p in (folder/"map.csv",folder/"map.ply"):
        result[p.name]=file_sha256(p)
    return result


def template():
    text=viewer_template().replace("V9 measured anatomical part instances","V13 measured vertebral labels")
    text=text.replace("const parts=['TP','SAP','SP','Sacrum'];","const parts=['TP','SAP','SP','Sacrum','Other'];")
    text=text.replace("[.68,.40,.89]]","[.68,.40,.89],[.58,.61,.64]]")
    text=text.replace("Anonymous anatomical clusters","Original anatomical instances")
    text=text.replace("label.textContent=q.identity;","label.textContent=q.levelLabel||q.identity;")
    script=Path(__file__).with_name("stage1_landmark_v13_viewer.js").read_text()
    return text.replace("window.addEventListener('resize',draw);rebuild();",script+"\nwindow.addEventListener('resize',draw);rebuild();")


def metadata(pred, result, origin):
    absolute, relative, side, flags=maps(pred,result)
    support=np.zeros(len(absolute),np.uint8)
    support[np.asarray(result["anchor"]["vertices"],int)]=1
    family=np.zeros(len(absolute),np.uint8)
    for p,name in enumerate(NAMES[:3]):
        chain=result["chains"][name]
        ids=[q for pos in chain["positions"] for q in pos["members"]]
        family[np.isin(pred["membership"],ids)] |= 1<<p
    anch=result["anchor"]
    markers=[]
    if anch.get("interval"):
        markers=[(-s-origin[0],anch.get("lateral",origin[1])-origin[1],anch.get("anchor_xyz",[0,0,origin[2]])[2]-origin[2])
                 for s in anch["interval"]]
    return {"bins":{k:encode(v,"u1") for k,v in (("absolute",absolute),("relative",relative),("flags",flags),
             ("family",family),("sacrum",support))},"anchor":{"valid":anch["valid"],"interval":anch.get("interval"),
             "reason":anch["reason"],"markers":markers},"first_level":result["first_level"],
             "hypotheses":result["hypotheses"],"primary":result["primary"],"reason":result["reason"],
             "chain_counts":{k:len(v["positions"]) for k,v in result["chains"].items()}}


def render_case(out, role, item, selected, oracle_data):
    sid,row,scene,actors,args=item
    lock=sealed(out/"actor_freeze.json")
    path=out/"actor"/f"{sid}.json"
    check(path,lock["actors"][sid])
    predicted=sealed(path)
    ref=reference_data(args)
    xyz=scene["xyz"]
    origin=xyz.mean(0,dtype=np.float64)
    transformed=np.rint((xyz-origin)*10)
    if np.abs(transformed).max()>32767:
        raise ValueError("Viewer XYZ exceeds the established quantization")
    fused,visits=load_geometry(row)
    np.testing.assert_array_equal(fused["xyz_mm"],xyz)
    folder=out/"review"/sid
    folder.mkdir(parents=True,exist_ok=True)
    views={}
    evaluator={}
    exports={}
    matrix=cameras(np.array([[0,0,-1],[1,0,0],[0,-1,0]]))
    for arm,pred in actors.items():
        base=score_prediction(pred["membership"],pred["semantic"],ref["truth"],ref["references"])
        for rule,value in predicted[arm]["rules"].items():
            absolute, relative, side, flags=maps(pred,value)
            method=f"{arm}/{rule}"
            evidence={q["id"]:q for q in value["clusters"]}
            rows,arrays,view=build_view(pred["membership"],pred["semantic"],pred["probability"],
                                       np.full(len(xyz),-1,np.int8),xyz,origin,visits,pred["membership"])
            for region in view["regions"]:
                q=evidence[region["instance_id"]]
                region["levelLabel"]=(f"L{q['level']}_{NAMES[q['part']]}" if q["level"] else "UNKNOWN_LEVEL")
                region["numbering"]=q
            view["labeling"]=metadata(pred,value,origin)
            ev,_=evaluation_layers(view,base,ref["truth"],arrays["cluster"])
            ev["offline"]["level_error"]=encode(np.where(ref["lumbar"],np.where(absolute==0,3,
                np.where(absolute==ref["owner"],1,2)),0),"u1")
            oracle_arrays={}
            for name,details in oracle_data[arm].items():
                cloud=pred if name=="A" else {**pred,"membership":np.where(ref["truth"]>=0,ref["truth"],-1)}
                oracle_arrays[name]=encode(maps(cloud,details["numbering"])[0],"u1")
            ev["offline"]["oracle_levels"]=oracle_arrays
            reference_anchor=oracle_data[arm]["A"]["numbering"]["anchor"].get("s")
            edge=value["anchor"].get("s")
            ev["offline"]["anchor_error_mm"]=edge-reference_anchor if edge is not None and reference_anchor is not None else None
            views[method]=view
            evaluator[method]=ev
            folder_map=folder/"maps"/arm/rule
            for name,digest in numerical(folder_map,xyz,scene["vertex_index"],pred,absolute,relative,side,flags).items():
                exports[str((folder_map/name).relative_to(folder))]=digest
    all_visits=membership(visits)
    shared={"session_label":sid,"cameras":{k:v.tolist() for k,v in matrix.items()},"landmarks":[],
            "pointSources":np.column_stack([fused[k] for k in ("frame","lane","pixel_row","pixel_col")]).tolist(),
            "layers":{"A_fused":{"xyz":encode(transformed,"<i2"),"count":len(xyz),"alpha":1.,"color":[.71,.75,.79],
                "size":3,"name":"Measured fused surface","lane":encode(fused["lane"],"u1"),
                "observations":encode(fused["observations"],"<u2")}},
            "v5":{"predictions":{},"cloud_sha256":row["cloud_sha256"]}}
    layout={"clustering":True,"levelLabeling":True,"method":selected,"baseline_arm":"A0/C0","frames":all_visits["frame"],
            "lanes":all_visits["lane"]}
    payload={**shared,"v7":{**layout,"views":views}}
    offline={**shared,"v7":{**layout,"views":evaluator,"offline":{
        "identity":encode(np.maximum(ref["truth"]+1,0),"<u2"),
        "owner":encode(np.where(ref["sacrum"],6,ref["owner"]),"u1")}}}
    pages=template()
    a=save_viewer(folder,pages,{sid:json_value(payload)},True)
    e=save_viewer(folder,pages,{sid:json_value(offline)})
    print("Verified V13 measured views",role,sid,len(xyz),flush=True)
    return {"role":role,"vertices":len(xyz),"maps_sha256":exports,
            "view_sha256":{p.name:file_sha256(p) for p in (a,e)}}


def render(root,out):
    _,_,lock=sealed_configuration(out)
    permission=sealed(out/"actor_freeze.json")
    check(out/"selection.json",permission["selection_sha256"])
    diagnostics=sealed(out/"evaluator_oracles.json")
    picked=f"{lock['arm']}/{lock['rule']}"
    review=out/"review"
    rows={}
    for role in ("calibration","retrospective"):
        for item in scenes(root,role):
            rows[item[0]]=render_case(out,role,item,picked,diagnostics[item[0]])
    receipt(review/"review_manifest.json",{"sessions":rows,"selected":picked,
        "actor_index_sha256":index(review,rows,False,prefix=PREFIX,version="V13"),
        "evaluator_index_sha256":index(review,rows,True,prefix=PREFIX,version="V13")})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    render(args.root,args.out)
