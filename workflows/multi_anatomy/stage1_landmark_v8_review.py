"""Export measured anonymous clusters and render the existing WebGL atlas."""

import argparse
import csv
from copy import deepcopy
import json
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, read_samples, sealed
from .stage1_landmark_v6_train import freeze
from .stage1_landmark_v61_study import raw_sources
from .stage1_landmark_v7_review import membership
from .stage1_landmark_v7_study import PROTOCOL as V7, json_value, reference
from .stage1_landmark_v8_audit import PROTOCOL
from .stage1_landmark_v8_evaluation import PARTS, evaluate, references
from .stage1_landmark_v8_study import CLUSTERING, actor_arms, arrays, setup, verify
from .stage1_multilane_review import encode

HTML = ("anatomical_part_clusters_actor.html","anatomical_part_clusters.html")
PLY = np.dtype([("x","<f8"),("y","<f8"),("z","<f8"),("red","u1"),("green","u1"),("blue","u1"),
                ("vertex_index","<u4"),("cluster","<i4"),("semantic","u1"),("side","i1")])
SEMANTIC = np.array([[.22,.67,.96],[1,.53,.24],[.24,.74,.42],[.68,.40,.89]])
NEUTRAL=np.array([.57,.60,.63])
NAMES=(*PARTS,"Sacrum")


def palette(ids,semantic):
    colors=np.tile(NEUTRAL,(len(ids),1))
    known=ids>=0
    t=(ids[known]+1)*.61803398875*2*np.pi
    colors[known] = .62+.29*np.cos(t[:,None]+np.arange(3)*2*np.pi/3)
    colors[semantic==3]=SEMANTIC[3]
    return colors


def identify(groups, xyz, p, origin, raw):
    counts={}
    rows=[]
    for i,q in enumerate(groups):
        part,side=q["part"],q["side"]
        k=PARTS[part]+("_"+("LR"[side] if side in (0,1) else "U") if part<2 else "")
        counts[k]=counts.get(k,0)+1
        at=np.asarray(q["vertices"],dtype=int)
        mask=np.isin(raw["map"],at)
        frames=np.unique(raw["frame"][mask]); lanes=np.unique(raw["lane"][mask])
        rows.append({**q,"id":i,"identity":f"{k}_{counts[k]:03d}",
                     "count":len(at),"confidence":float(np.mean(p[at,part])),
                     "contributing_frames":frames.tolist(),"contributing_lanes":lanes.tolist(),
                     "frames":len(frames),"lanes":len(lanes),
                     "anchor_view_mm":np.median(xyz[at]-origin,axis=0).tolist()})
    return rows


def export_map(out,sid,xyz,arr,clusters,arm,cloud_sha,predictions_sha,*,semantic_names=NAMES):
    d=out/"maps"/sid; d.mkdir(parents=True,exist_ok=True)
    assigned=arr["cluster"]
    ids=np.full(len(xyz),"UNRESOLVED",dtype="<U24")
    ids[arr["semantic"]==3]="SACRUM"
    for q in clusters:
        ids[np.asarray(q["vertices"],dtype=int)]=q["identity"]
    status=np.where(arr["semantic"]==3,"sacrum",np.where(assigned>=0,"clustered","unresolved"))
    for name in ("Other", "UNKNOWN"):
        if name in semantic_names:
            at=arr["semantic"]==semantic_names.index(name)
            ids[at]=name.upper()
            status[at]=name.lower()
    index=np.arange(len(xyz))
    np.savez_compressed(d/"cluster_map.npz",xyz_mm=xyz,vertex_index=index,identity=ids,status=status,**arr)
    with (d/"cluster_map.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(("vertex_index","x_mm","y_mm","z_mm","semantic","cluster_index","identity","side","source_component","status"))
        for i,z in enumerate(xyz):
            w.writerow((i,*[float(x) for x in z],semantic_names[arr["semantic"][i]],int(assigned[i]),ids[i],int(arr["side"][i]),
                       int(arr["source_component"][i]),status[i]))
    ply=np.empty(len(xyz),dtype=PLY)
    for i,key in enumerate(("x","y","z")):
        ply[key]=xyz[:,i]
    rgb=np.rint(255*palette(assigned,arr["semantic"])).astype("u1")
    for i,key in enumerate(("red","green","blue")):
        ply[key]=rgb[:,i]
    ply["vertex_index"],ply["cluster"],ply["semantic"],ply["side"]=index,assigned,arr["semantic"],arr["side"]
    with (d/"cluster_map.ply").open("wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n"
                 "property double x\nproperty double y\nproperty double z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                 "property uint vertex_index\nproperty int cluster\nproperty uchar semantic\n"
                 "property char side\nend_header\n").encode())
        f.write(ply.tobytes())
    freeze(d/"anonymous_clusters.json",json_value({"session":sid,"cloud_sha256":cloud_sha,"vertices":len(xyz),
           "source_predictions_sha256":predictions_sha,"arm":arm,"semantic_code":list(semantic_names),
           "side_code":{"-1":"uncertain","0":"left","1":"right","2":"midline"},
           "identity_index":{q["identity"]:q["id"] for q in clusters},"clusters":clusters,
           "unresolved_vertices":np.flatnonzero(status=="unresolved"),"sacrum_vertices":np.flatnonzero(status=="sacrum"),
           "file_sha256":{f.name:file_sha256(f) for f in d.glob("cluster_map.*")}}))


def actor_view(rows, basic, orig):
    part,side,labels=basic["semantic"],basic["side"],basic["cluster"]
    split=np.zeros(len(part),dtype=np.uint16)
    merge=split.copy()
    strength=np.zeros(len(part),dtype=np.uint8)
    for i,q in enumerate(rows):
        at=np.asarray(q["vertices"],dtype=int)
        if any(e["type"]=="split" for e in q["events"]):
            split[at]=i+1
        if any(e["type"]=="merge" for e in q["events"]):
            merge[at]=i+1
        # This indicates available class evidence and competing links, not calibrated accuracy.
        strength[at]=round(255*q["confidence"]*(.65 if q["alternatives"] else 1.))
    return {"regions":rows,"unresolved":int(np.sum((labels<0)&(part!=3))),
            "arrays":{"part":encode(part,"u1"),"side":encode(side,"i1"),"original":encode(orig+1,"<u2"),
                      "current":encode(labels+1,"<u2"),"split":encode(split,"<u2"),
                      "merge":encode(merge,"<u2"),"confidence":encode(strength,"u1")}}


def evaluator_view(view, s, truth, ids):
    out=deepcopy(view)
    color=np.where(truth>=0,np.where(ids>=0,2,3),0)
    for j,q in enumerate(s["references"]):
        i=q["matched_cluster"]
        if i is not None:
            color[(truth==j)&(ids==i)]=1
    fragmented={v["cluster"] for q in s["references"] if len(q["fragments"])>1 for v in q["fragments"]}
    for q,row in zip(out["regions"],s["clusters"]):
        q["reference"]={**row,"fragmented":q["id"] in fragmented}
    out["offline"]={"error":encode(color,"u1")}
    return out,color


def panels(out,sid,xyz,semantic,orig,chosen,error,cameras,baseline_summary,method):
    q=palette(orig,semantic)
    selected=palette(chosen,semantic)
    mixed={r["cluster"] for r in baseline_summary["clusters"] if r["merged"]}
    fragmented={v["cluster"] for r in baseline_summary["references"] if len(r["fragments"])>1 for v in r["fragments"]}
    under=np.array([[.98,.47,.30] if k in mixed else NEUTRAL for k in orig])
    over=np.array([[.38,.67,.94] if k in fragmented else NEUTRAL for k in orig])
    errs=np.array([NEUTRAL,[.27,.68,.45],[.91,.28,.23],[.85,.59,.16]])[error]
    fig,axes=plt.subplots(2,5,figsize=(15,6.5),layout="constrained")
    cloud_colors=(q,over,under,selected,errs)
    for i,name in enumerate(("posterior","oblique")):
        projection=np.asarray(cameras[name])[:2]
        xy=xyz@projection.T
        for j,col in enumerate(cloud_colors):
            ax=axes[i,j]; ax.scatter(*xy.T,c=col,s=1.3,linewidths=0,rasterized=True)
            ax.set_aspect("equal");ax.set_xticks([]);ax.set_yticks([])
            if j==0:ax.set_ylabel(name.title())
    for ax,title in zip(axes[0],("4 mm components","Fragmented references","Mixed components",method+" anonymous clusters","Matched / incorrect / unresolved")):
        ax.set_title(title,fontsize=9)
    fig.suptitle(f"{sid} · measured structure membership",fontsize=13)
    fig.savefig(out/f"{sid}_before_after.png",dpi=155)
    plt.close(fig)


def plot_separability(out,audit):
    rows=[r for r in audit["sessions"].values() if r["role"]=="training"]
    show=("longitudinal_mm","robust_mm","normal_0","lane_jaccard")
    fig,axes=plt.subplots(3,4,figsize=(12,6.5),layout="constrained")
    for i,part in enumerate(PARTS):
        pairs=[p for row in rows for p in row["fragment_pairs"] if p["part"]==part]
        for k,field in enumerate(show):
            ax=axes[i,k]
            for label,color,same in (("same","#268465",True),("different","#bb513d",False)):
                points=[q["features"][field] for q in pairs if q["same"]==same and q["features"][field] is not None]
                yy=np.linspace(-.1,.1,len(points)) if points else []
                ax.scatter(points,np.asarray(yy)+(0 if same else 1),s=8,alpha=.70,color=color)
            ax.set_yticks([0,1],["same","different"])
            ax.set_ylim(-.3,1.3)
            if i==0:ax.set_title(field.replace("_"," "))
            if k==0:ax.set_ylabel(part)
    fig.suptitle("Fitting anatomies · verified same/different fragment pairs")
    fig.savefig(out/"fitting_feature_distributions.png",dpi=160)
    plt.close(fig)


def measured_regression(source,old,base,out,records,config):
    previous,frozen,fit=setup(old,base)
    definitions=read_json(PROTOCOL)
    v7=read_json(V7)
    checks=[]
    for sid,method,part,metric,expected in (
        ("s0010","C1","SAP","matched_50",(4,7)),
        ("s0878","C1","SAP","merged",(1,0)),
        ("s0010","C2","TP","fragmented",(2,0)),
        ("s0461","C2","SP","matched_75",(4,5)),
        ("s1361","C1","SP","matched_50",(1,1)),
    ):
        r=records[sid]
        assert r["row"]["role"]=="training"
        _,_,p,arms=actor_arms(sid,r,old,base,previous,frozen,fit,config,v7)
        truth,refs,_=references(r,raw_sources(source,sid,r),definitions)
        values=[]
        for arm in ("C0",method):
            a,_=arrays(arms[arm],len(r["xyz"]))
            with np.load(out/"actor"/f"{sid}.npz",allow_pickle=False) as archived:
                np.testing.assert_array_equal(a,archived[arm+"__membership"])
            values.append(evaluate(arms[arm],truth,refs,p.argmax(1),definitions)["groups"][part][metric])
        assert tuple(values)==expected,(sid,part,method,values)
        checks.append({"fitting_session":sid,"method":method,"part":part,"metric":metric,
                       "exact_actor_membership_reproduced":True,"C0":values[0],"repair":values[1]})
    freeze(out/"measured_regression.json",{"checks":checks})
    print("passed",len(checks),"measured fitting regressions",flush=True)


def render(source,v6,old,base,out):
    cal=verify(out); arm=cal["selected"]
    predictions=sealed(out/"predictions.json")
    ev=sealed(out/"evaluation.json")
    check(out/"predictions.json",ev["predictions_sha256"])
    prior=base/"anatomical_spine_map_actor.html"
    check(prior,read_json(base/"viewer_test.json")["html_sha256"][prior.name])
    previous=json.loads(re.search(r'<script id="dataset" type="application/json">(.*?)</script>',
                                  prior.read_text(),re.S)[1])
    _,records=read_samples(source,v6,{"training","calibration","evaluation"},True)
    configs=read_json(CLUSTERING)
    measured_regression(source,old,base,out,records,configs)
    actor, offline, accounting = {}, {}, {}
    for sid,r in records.items():
        f=out/"actor"/f"{sid}.npz";j=f.with_suffix(".json")
        check(f,predictions["sessions"][sid]["npz"]);check(j,predictions["sessions"][sid]["json"])
        decision=sealed(j);origin=np.asarray(decision["origin_mm"])
        views, eval_views={},{}
        raw=raw_sources(source,sid,r)
        truth,ref,_=references(r,raw,read_json(PROTOCOL))
        _,part,side,lumbar,sacrum,_=reference(r)
        s1=r["instance"]==-3
        accounting[sid]={"qualified_anatomical_vertices":int(np.sum(truth>=0)),
                         "verified_sacral_vertices":int(sacrum.sum()),"S1_unresolved":int(s1.sum()),
                         "lumbar_no_qualified_TP_SAP_SP":int(np.sum(lumbar&~np.isin(part,[0,1,2]))),
                         "lumbar_unverified_laterality":int(np.sum(lumbar&np.isin(part,[0,1])&(side<0))),
                         "no_qualified_owner_or_sacrum":int(np.sum(~lumbar&~sacrum&~s1))}
        assert sum(accounting[sid].values())==len(truth)
        visits=membership(raw)
        score=ev["sessions"][sid]["scores"]
        old=previous[sid]
        assert old["v5"]["cloud_sha256"]==decision["cloud_sha256"]==r["row"]["cloud_sha256"]
        scene={"session_label":old["session_label"],"cameras":old["cameras"],"pointSources":[q[:4] for q in old["pointSources"]],
               "landmarks":[],"layers":{"A_fused":{k:v for k,v in old["layers"]["A_fused"].items() if
                                        k in ("xyz","count","name","alpha","color","size","lane","observations")}},
               "v5":{"predictions":{},"cloud_sha256":decision["cloud_sha256"]}}
        with np.load(f,allow_pickle=False) as z:
            xyz=z["xyz_mm"];semantic=z["semantic"];orig=z["C0__membership"]
            np.testing.assert_array_equal(r["xyz"],xyz)
            for method in configs["arms"]:
                arr={"semantic":semantic,"cluster":z[method+"__membership"],"side":z[method+"__side"],
                     "source_component":orig,"semantic_probability":z["probability"]}
                rows=identify(decision["arms"][method],xyz,z["probability"],origin,raw)
                view=actor_view(rows,arr,orig)
                views[method]=view
                eval_views[method],error=evaluator_view(view,score[method],truth,arr["cluster"])
                if method==arm:
                    export_map(out,sid,xyz,arr,rows,arm,decision["cloud_sha256"],predictions["sessions"][sid]["npz"])
                if method=="C3":
                    panels(out,sid,xyz-origin,semantic,orig,arr["cluster"],error,scene["cameras"],score["C0"],method)
        metadata={"clustering":True,"method":arm,"frames":visits["frame"],"lanes":visits["lane"]}
        actor[sid]={**scene,"v7":{**metadata,"views":views}}
        offline[sid]={**scene,"v7":{**metadata,"views":eval_views,
                                   "offline":{"identity":encode(np.maximum(truth+1,0),"<u2"),
                                              "identities":[q["identity"] for q in ref]}}}
        print("exported",sid,len(xyz),flush=True)
    freeze(out/"reference_accounting.json",accounting)
    plot_separability(out,sealed(out/"baseline_clustering.json"))
    here=Path(__file__).parent
    template=(here/"stage1_multilane_viewer.html").read_text()
    template=template.replace("/* V7_VIEWER_EXTENSION */",(here/"stage1_landmark_v8_viewer.js").read_text())
    template=template.replace("Phase 1 ultrasound surfaces","V8 measured anatomical part clusters")
    template=template.replace("<body>",'<body class="anatomicalMap">')
    template=template.replace("drag to rotate · scroll to zoom","drag to rotate · Shift-drag to pan · scroll to zoom")
    template=template.replace('<label for="atlasLevel">Level filter</label><select id="atlasLevel"></select>',
                              '<label for="atlasMethod">Clustering method</label><select id="atlasMethod"></select>')
    template=template.replace('<label><input id="atlasEvidence" type="checkbox"> Counting sequences and sacral edge</label>','')
    template=template.replace("Sequence analysis","Measured clusters")
    template=template.replace("Label measured regions","Label anatomical clusters").replace("Measured region</label>","Anatomical cluster</label>")
    template=re.sub(r'<small>Oracle clouds.*?</small>','<small>Numerical exports preserve the original measured coordinates.</small>',template)
    template=template.replace('<fieldset id="semanticControls" hidden>','<fieldset id="semanticControls" style="display:none">')
    for name,scenes in zip(HTML,(actor,offline)):
        html=template.replace("__DATA__",json.dumps(scenes,separators=(",",":")).replace("</","<\\/"))
        if name==HTML[0]:
            html=html.replace('<option value="evaluator">Offline evaluator</option>',"")
        (out/name).write_text(html)
        print(name,file_sha256(out/name),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","v6","base","out"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--old",type=Path)
    a=parser.parse_args()
    old=a.old or a.base.parent/"stage1-model-b-v7-20261205"
    render(a.source,a.v6,old,a.base,a.out)
