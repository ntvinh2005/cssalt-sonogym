"""Render representative development data using the existing V8 atlas."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np

from run_stage1_confirmation import read_json
from .stage1_landmark_v6_data import fusion_membership, sealed
from .stage1_landmark_v7_review import membership
from .stage1_landmark_v8_audit import PROTOCOL as V8
from .stage1_landmark_v8_evaluation import references
from .stage1_landmark_v8_review import SEMANTIC, actor_view, evaluator_view, identify, palette
from .stage1_multilane_clouds import read_cloud
from .stage1_multilane_review import cameras, encode


EXTENSION = """
const v81Decode=chooseAtlasMethod;
chooseAtlasMethod=function(){
  v81Decode();
  const extra=item.v7.offline?.referenceReview;
  if(!extra)return;
  decoded.review=Object.fromEntries(Object.entries(extra.layers).map(([k,v])=>[k,decode(v,Uint16Array)]));
};
for(const [key,title] of [
 ['referenceHistorical','Historical anatomical references'],
 ['referenceExpanded','Expanded anatomical references'],
 ['referenceAdded','New and corrected annotations'],
 ['referenceUnknown','Reference uncertainty and unresolved points'],
 ['referenceBoundary','Verified boundaries'],
 ['referenceSame','Same-structure measured fragment pairs'],
 ['referenceDifferent','Different-structure measured fragment pairs']]){
 if(!Object.values(data).some(s=>s.v7.offline?.referenceReview))continue;
 offline.add(key);
 const option=document.createElement('option');
 option.value=key;option.textContent=title;colors.append(option);
}
const v81Appearance=v7Appearance;
v7Appearance=function(layer,mode){
  const base=v81Appearance(layer,mode);
  const values=decoded?.review?.[mode];
  if(!base||!values||!evaluator()||blinded())return base;
  return i=>values[i]?instanceColor(values[i]):grayV8;
};
const v81Legend=atlasLegend;
atlasLegend=function(){
  v81Legend();
  if(evaluator()&&!blinded()&&decoded.review?.[colors.value]){
    const handles=item.v7.offline.referenceReview;
    legend.append(' · '+handles.note);
  }
};
"""


def render(work, dataset, v8, output, sessions):
    output.mkdir(parents=True,exist_ok=True)
    files=sealed(dataset/"dataset.json")["sessions"]
    diag=sealed(dataset/"development_diagnostics.json")
    actor_template=(v8/"anatomical_part_clusters_actor.html").read_text()
    eval_template=(v8/"anatomical_part_clusters.html").read_text()
    placeholder=r'(<script id="dataset" type="application/json">).*?(</script>)'
    inputs=json.loads(re.search(placeholder.replace(".*?","(.*?)"),actor_template,re.S)[2])
    actor={}
    offline={}
    for case in sessions:
        row=files[case]
        if row["role"]=="evaluation":
            raise ValueError("Keep retrospective and independent reference data outside development review")
        root=Path(row["actor"])
        raw,fused=(read_cloud(root/f"A_{k}.npz") for k in ("raw","fused"))
        with np.load(row["expanded_reference"],allow_pickle=False) as z:
            record=dict(z)
        record["xyz"]=fused["xyz_mm"]
        source={"map":fusion_membership(raw,fused,1.5),"frame":raw["frame"],"lane":raw["lane"]}
        truth,refs,_=references(record,source,read_json(V8))
        baseline={**record,"semantic":record["historical_semantic"],"side":record["historical_side"]}
        old_truth,old_refs,_=references(baseline,source,read_json(V8))
        origin=np.mean(record["xyz"],axis=0)
        ref_source = sealed(work/"privileged/references"/f"{case}.json")
        groups=sealed(Path(ref_source["v8_actor"]))["arms"]
        colors=np.where(truth==-2,len(refs)+1,np.maximum(truth+1,0))
        original=np.where(old_truth==-2,len(old_refs)+1,np.maximum(old_truth+1,0))
        values={"referenceHistorical":original,"referenceExpanded":colors,
                "referenceAdded":np.where(record["semantic"]!=record["historical_semantic"],colors,0),
                "referenceUnknown":np.where(record["unresolved_reason"]!=0,record["unresolved_reason"]+1,0)}
        for choose in ("referenceBoundary","referenceSame","referenceDifferent"):
            values[choose]=np.zeros(len(truth),dtype=np.uint16)
        f=dataset/"privileged/affinity"/f"{case}.npz"
        if f.exists():
            with np.load(f,allow_pickle=False) as z:
                edges=z["edges"]
            for a,b,*_ in edges[edges[:,4]==0]:
                values["referenceBoundary"][[a,b]]=colors[[a,b]]
            affinity=sealed(f.with_suffix(".json"))
            for status,key in (("same","referenceSame"),("different","referenceDifferent")):
                examples=[p for p in affinity["pairs"] if p["target"]==status]
                for i,q in enumerate(examples[:6],1):
                    for j,k in enumerate(q["patches"]):
                        values[key][affinity["patches"][k]["vertices"]]=2*i+j
        old=inputs.get(case)
        if old is None:
            shifted=record["xyz"]-origin
            scene={"session_label":case,"cameras":{k:v.tolist() for k,v in cameras(
                   np.array([[0,0,-1],[1,0,0],[0,-1,0]])).items()},"landmarks":[],"pointSources":np.column_stack([fused[k] for k in
                   ("frame","lane","pixel_row","pixel_col")]).tolist(),
                   "layers":{"A_fused":{"xyz":encode(np.rint(shifted*10),"<i2"),"count":len(truth),"name":"Measured fused surface",
                            "alpha":1.,"color":[.71,.75,.79],"size":3,"lane":encode(fused["lane"],"u1"),
                            "observations":encode(fused["observations"],"<u2")}},
                   "v5":{"predictions":{},"cloud_sha256":row["cloud_sha256"]}}
        else:
            scene={k:deepcopy(v) for k,v in old.items() if k!="v7"}
            # Historical points are already centered at their original view origin.
            origin=np.asarray(sealed(Path(ref_source["v8_actor"]))["origin_mm"])
        with np.load(row["frozen_clusters"],allow_pickle=False) as a:
            semantic=a["semantic"]
            base=a["C0__membership"]
            views, eval_views={},{}
            for arm in groups:
                if arm not in ("C0","C1","C2","C3"):
                    continue
                arr={"semantic":semantic,"cluster":a[arm+"__membership"],"side":a[arm+"__side"]}
                view=actor_view(identify(groups[arm],record["xyz"],a["probability"],origin,source),arr,base)
                views[arm]=view
                reference_score=diag[case]["expanded"]["scores"].get(arm)
                if reference_score:
                    eval_views[arm],_=evaluator_view(view,reference_score,truth,arr["cluster"])
            point_colors=(SEMANTIC[semantic],palette(old_truth,np.where(old_truth==-2,3,-1)),
                          palette(truth,np.where(truth==-2,3,-1)),
                          np.where((values["referenceBoundary"]>0)[:,None],[.94,.43,.22],[.69,.72,.75]))
        visits=membership(source)
        meta={"clustering":True,"method":"C1","frames":visits["frame"],"lanes":visits["lane"]}
        actor[case]={**scene,"v7":{**meta,"views":views}}
        offline[case]={**scene,"v7":{**meta,"views":eval_views,"offline":{"identity":encode(colors,"<u2"),
                       "identities":[r["identity"] for r in refs]+["Sacrum"],"referenceReview":{
                       "layers":{k:encode(v,"<u2") for k,v in values.items()},
                       "note":"Source-qualified measured vertices. Gray indicates no evidence in this layer."}}}}
        fig,axes=plt.subplots(2,4,figsize=(13,7),layout="constrained")
        for j,camera in enumerate(("posterior","oblique")):
            xy=(record["xyz"]-origin)@np.asarray(scene["cameras"][camera])[:2].T
            for i,ax in enumerate(axes[j]):
                ax.scatter(*xy.T,c=point_colors[i],s=1.9,linewidths=0,rasterized=True)
                ax.set_aspect("equal")
                ax.set_xticks([]);ax.set_yticks([])
                if i==0:
                    ax.set_ylabel(camera.title())
        for ax,name in zip(axes[0],("Frozen R2-61","Historical reference","Expanded reference","Verified boundaries")):
            ax.set_title(name)
        fig.suptitle(case+" · measured posterior ultrasound surfaces")
        fig.savefig(output/f"{case}_reference_comparison.png",dpi=145)
        plt.close(fig)
    for template,payload,suffix in ((actor_template,actor,"_actor"),(eval_template,offline,"")):
        block=json.dumps(payload,separators=(",",":")).replace("</","<\\/")
        html=re.sub(placeholder,lambda m:m[1]+block+m[2],template,flags=re.S)
        html=html.replace("V8 measured anatomical part clusters","V8.1 measured dataset review")
        html=html.replace(" · calibration selected"," · frozen V8")
        # Inject before the browser initializes the event listeners and draws the first scene.
        marker="function atlasLegend(){"
        html=html.replace(marker,EXTENSION+"\n"+marker,1)
        (output/f"dataset_review{suffix}.html").write_text(html)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("work","dataset","v8","output"):
        p.add_argument(k,type=Path)
    p.add_argument("sessions",nargs="+")
    a=p.parse_args()
    render(a.work,a.dataset,a.v8,a.output,a.sessions)
