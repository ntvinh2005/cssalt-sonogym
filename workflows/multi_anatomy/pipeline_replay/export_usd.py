"""Write native USD stages with a synchronized scan and reconstruction viewport."""

import argparse
from base64 import b64decode
import csv
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, Vt

PALETTE = [(0.33,.40,.50),(.37,.85,.82),(.49,.66,1.),(.73,.57,.93), (1.,.75,.41),(1.,.50,.42)]
GROUPS = [(.36,.87,.73),(.48,.66,1.),(1.,.72,.40),(.68,.54,.91),(.91,.53,.58),
          (.54,.83,.45),(.46,.84,.90),(.87,.61,.78),(.82,.85,.44),(1.,.60,.45),(.70,.63,.94),(.63,.73,.83)]
SACRUM = (0.95,.77,.43)
KEYS={"A1":"V14_1_A1","R2":"R2_G0","H0":"R2_H0","C1":"V15_2_C1_U3","M0":"V15_4_M0_S2"}


def array(data,key,dtype,columns=None):
    a=np.frombuffer(b64decode(data[key]),dtype=dtype)
    return a.reshape(-1,columns) if columns else a


def vectors(x):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(x,dtype=np.float32).reshape(-1,3))


def geometry(node, solid, size):
    node.CreateWidthsAttr([size])
    node.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    if solid is not None:
        node.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([Gf.Vec3f(*solid)])
    return node


def points(stage,path,x=None,color=None,width=1.,vertex_colors=None):
    node=geometry(UsdGeom.Points.Define(stage,path),color,width)
    if x is not None:
        node.CreatePointsAttr(vectors(x))
        if len(x):
            node.CreateExtentAttr(vectors([x.min(axis=0),x.max(axis=0)]))
    if vertex_colors is not None:
        node.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(vectors(vertex_colors))
    return node


def visible(node,beg,end=None):
    e=node.CreateVisibilityAttr()
    if beg:
        e.Set(UsdGeom.Tokens.invisible,0)
    e.Set(UsdGeom.Tokens.inherited,beg)
    if end is not None:
        e.Set(UsdGeom.Tokens.invisible,end)


def lane_path(stage,path,frames):
    curve=geometry(UsdGeom.BasisCurves.Define(stage,path),(.20,.55,.65),.65)
    curve.CreateTypeAttr(UsdGeom.Tokens.linear)
    vertices=[];lengths=[];lane=None
    for f in frames:
        if f["lane"]!=lane:
            lengths.append(0)
            lane=f["lane"]
        vertices.append(f["contact"])
        lengths[-1]+=1
    keep=[];count=[];at=0
    for length in lengths:
        if length>=2:
            keep.extend(vertices[at:at+length]);count.append(length)
        at+=length
    curve.CreateCurveVertexCountsAttr(count)
    curve.CreatePointsAttr(vectors(keep))


def place(parent,center,offset):
    x,y,z=map(float,center)
    transform=Gf.Matrix4d(0,0,-1,0, 1,0,0,0, 0,-1,0,0, -y+offset,z,x,1)
    parent.AddTransformOp().Set(transform)


def prefix(x,voxel,score,count):
    buckets=np.bincount(voxel,minlength=count)
    centers=np.column_stack([np.bincount(voxel,weights=x[:,i],minlength=count)/buckets.clip(1)
                             for i in range(3)])
    d=np.square(x-centers[voxel]).sum(axis=1)
    ranks=np.lexsort((np.arange(len(x)),-score,d,voxel))
    return x[ranks[np.r_[True,np.diff(voxel[ranks])!=0]]] if len(ranks) else x


def projection(case,raw):
    col=array(case,"rawCol","<u2").astype(float)
    row=array(case,"rawRow","<u2").astype(float)
    max_error=0.
    for item in case["frames"]:
        slice_=slice(item["start"],item["end"])
        p=np.array(item["plane"])
        check=p[0]+col[slice_,None]/149*(p[1]-p[0])+row[slice_,None]/199*(p[3]-p[0])
        max_error=max(max_error,float(np.linalg.norm(check-raw[slice_],axis=1).max(initial=0.)))
    if max_error>.001:
        raise ValueError(f'{case["id"]}: actual projection disagrees by {max_error:g} mm')
    return max_error


def export(folder,out):
    source=(folder/"case.js").read_text(encoding="utf-8")
    case=json.loads(source.removeprefix("window.SONO_CASE=").rstrip().removesuffix(";"))
    f=case["frames"]
    xyz=array(case,"xyz","<f4",3)
    raw=array(case,"rawXYZ","<f4",3)
    voxel=array(case,"rawVoxel","<u4")
    score=array(case,"rawScore","<f4")
    center=(xyz.min(axis=0)+xyz.max(axis=0))/2
    max_error=projection(case,raw)
    dest=out/f'{case["id"]}.usd'
    stage=Usd.Stage.CreateNew(str(dest))
    stage.SetStartTimeCode(0)
    end=len(f)-1
    cluster,end_cluster=end+30,end+72
    stage.SetEndTimeCode(end+150)
    stage.SetTimeCodesPerSecond(30)
    stage.SetFramesPerSecond(30)
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage,.001)
    world=UsdGeom.Xform.Define(stage,"/World")
    stage.SetDefaultPrim(world.GetPrim())
    world.GetPrim().SetCustomDataByKey("anatomy",case["id"])
    world.GetPrim().SetCustomDataByKey("fusedFrame",end)
    world.GetPrim().SetCustomDataByKey("clusterFrame",cluster)
    world.GetPrim().SetCustomDataByKey("numberingFrame",end_cluster)
    world.GetPrim().SetCustomDataByKey("bmode","Open the web replay for synchronized B-mode images.")
    scan=UsdGeom.Xform.Define(stage,"/World/Scan")
    scene=UsdGeom.Xform.Define(stage,"/World/Reconstruction")
    scan.GetPrim().SetDocumentation("Scan · probe pose and Model A returns")
    scene.GetPrim().SetDocumentation("3D · fusion, clusters and numbering")
    side=float(max(125, np.ptp(xyz[:,1])*.75))
    place(scan,center,-side)
    place(scene,center,side)
    lane_path(stage,"/World/Scan/RecordedPath",f)
    plane=geometry(UsdGeom.BasisCurves.Define(stage,"/World/Scan/ImagePlane"),(.37,.94,.80),1.15)
    plane.CreateTypeAttr(UsdGeom.Tokens.linear)
    plane.CreateCurveVertexCountsAttr([5])
    marker=points(stage,"/World/Scan/ProbeContact",color=(.95,1.,.96),width=6.)
    echo=points(stage,"/World/Scan/FrameReturns",color=(.31,.91,.75),width=1.6)
    # The active plane and returns use the exact archived frame number.
    for i,shot in enumerate(f):
        plane.GetPointsAttr().Set(vectors([*shot["plane"],shot["plane"][0]]),i)
        marker.GetPointsAttr().Set(vectors([shot["contact"]]),i)
        echo.GetPointsAttr().Set(vectors(raw[shot["start"]:shot["end"]]),i)
    samples=sorted(set(map(int,np.linspace(0,end,min(len(f),18),dtype=int))))
    for i,t in enumerate(samples):
        count=f[t]["end"]
        reduced=xyz if t==end else prefix(raw[:count],voxel[:count],score[:count],len(xyz))
        node=points(stage,f"/World/Reconstruction/Fusion/Through_{t}",reduced,(.39,.75,.86),1.4)
        visible(node,t,samples[i+1] if i+1<len(samples) else cluster)
    variants=scene.GetPrim().GetVariantSets().AddVariantSet("Numbering")
    for name,record in case["methods"].items():
        selected=KEYS[name]
        variants.AddVariant(selected)
        variants.SetVariantSelection(selected)
        with variants.GetVariantEditContext():
            representation=case["representations"][record["representation"]]
            membership=array(representation,"membership","<i4")
            semantic=array(representation,"semantic","u1")
            level=array(record,"values","u1")
            group_color=np.asarray(GROUPS)[membership%len(GROUPS)].copy()
            group_color[membership<0]=PALETTE[0]
            group_color[semantic==3]=SACRUM
            level_color=np.asarray(PALETTE)[level]
            level_color[semantic==3]=SACRUM
            root="/World/Reconstruction"
            clusters=points(stage,root+"/Clusters",xyz,vertex_colors=group_color,width=1.5)
            numbered=points(stage,root+"/Numbered",xyz,vertex_colors=level_color,width=1.55)
            numbered.GetPrim().SetCustomDataByKey("correctQualified",record["correct"])
            numbered.GetPrim().SetCustomDataByKey("qualified",record["qualified"])
            visible(clusters,cluster,end_cluster)
            visible(numbered,end_cluster)
    variants.SetVariantSelection(KEYS["A1"])
    camera=UsdGeom.Camera.Define(stage,"/World/Scan_and_3D")
    camera.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
    view_width=2.6*side+float(np.ptp(xyz[:,1]))*.66
    camera.CreateHorizontalApertureAttr(view_width*10)
    camera.CreateVerticalApertureAttr(max(view_width*.63,float(np.ptp(xyz[:,0]))*1.45)*10)
    camera.CreateClippingRangeAttr(Gf.Vec2f(1.,3400.))
    camera.AddTranslateOp().Set(Gf.Vec3d(0,-1000,9))
    camera.AddRotateXYZOp().Set(Gf.Vec3f(90,0,0))
    stage.GetRootLayer().Save()
    check=Usd.Stage.Open(str(dest))
    got=check.GetPrimAtPath("/World/Reconstruction")
    assert got.GetVariantSets().GetVariantSet("Numbering").GetVariantSelection()==KEYS["A1"]
    scan_check=UsdGeom.Points.Get(check,"/World/Scan/FrameReturns")
    assert scan_check.GetPointsAttr().GetNumTimeSamples()==len(f)
    for i in (0,end//2,end):
        observed=np.asarray(scan_check.GetPointsAttr().Get(i))
        np.testing.assert_array_equal(observed,raw[f[i]["start"]:f[i]["end"]])
    numbered=UsdGeom.Points.Get(check,"/World/Reconstruction/Numbered")
    np.testing.assert_array_equal(np.asarray(numbered.GetPointsAttr().Get()),xyz)
    assert numbered.ComputeVisibility(end_cluster-1)==UsdGeom.Tokens.invisible
    assert numbered.ComputeVisibility(end_cluster)==UsdGeom.Tokens.inherited
    for method in case["methods"]:
        assert got.GetVariantSets().GetVariantSet("Numbering").SetVariantSelection(KEYS[method])
        assert numbered.GetPrim().GetCustomDataByKey("correctQualified")==case["methods"][method]["correct"]

    meta_path=folder/"provenance.json"
    meta=json.loads(meta_path.read_text())
    meta["projection_max_mm"]=max_error
    meta_path.write_text(json.dumps(meta,separators=(",",":"))+"\n")
    out.joinpath(f'{case["id"]}.json').write_text(json.dumps({"anatomy":case["id"],"last_scan_frame":end,
        "cluster_frame":cluster,"numbering_frame":end_cluster,"incremental_fusion_samples":len(samples),
        "probe_poses":len(f),"max_projection_error_mm":max_error,"numbering_variants":list(case["methods"])})+"\n")
    print(case["id"],len(f),len(xyz),max_error,dest.stat().st_size,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("viewer",type=Path)
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    a=p.parse_args()
    out=a.viewer/"isaac-sim"
    out.mkdir(exist_ok=True)
    for path in sorted((a.viewer/"cases").iterdir())[a.shard::a.shards]:
        export(path,out)
    if a.shards==1:
        index(out)


def index(out):
    with (out/"SCENES.csv").open("w",newline="") as f:
        fields=("anatomy","last_scan_frame","cluster_frame","numbering_frame","incremental_fusion_samples",
                "probe_poses","max_projection_error_mm","numbering_variants")
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        for path in sorted(out.glob("s*.json")):
            w.writerow(json.loads(path.read_text()))


if __name__=="__main__":
    main()
