"""Export primary-sequence decisions into the measured V7 anatomical viewer."""

import argparse
import json
from pathlib import Path
import re

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, read_samples, sealed
from .stage1_landmark_v61_study import raw_sources
from .stage1_landmark_v7_study import PROTOCOL as V7, reference
from .stage1_landmark_v7_review import (
    actor_scene, atlas_payload, export_maps,
)
from .stage1_landmark_v71_study import inputs
from .stage1_landmark_v71_review import DETAILS, actor_evidence, panels, profile_figure
from .stage1_landmark_v72_study import verify
from .stage1_multilane_review import encode

def render(source,v6,old,parent,out,*,version='V7.2',verify_run=verify,reproduction='A0',previous_method='V7.1 B4'):
    cfg=read_json(V7)
    cal=verify_run(parent,out); seal=sealed(out/"predictions.json"); eval=sealed(out/"evaluation.json")
    check(out/"predictions.json",eval["predictions_sha256"])
    check(out/"calibration.json",eval["calibration_sha256"])
    old_seal=sealed(old/"predictions.json")
    parent_seal=sealed(parent/"predictions.json")
    parent_results=sealed(parent/"evaluation.json")
    parent_arm=parent_results["b4"] if "b4" in parent_results else parent_results["selected"]
    _,samples=read_samples(source,v6,{"training","calibration","evaluation"},True)
    original=old/"anatomical_spine_map.html"
    check(original,read_json(old/"viewer_test.json")["html_sha256"][original.name])
    scenes=json.loads(re.search(r'<script id="dataset" type="application/json">(.*?)</script>',original.read_text(),re.S)[1])
    assert set(scenes)==set(samples)
    template=Path(__file__).with_name("stage1_multilane_viewer.html").read_text()
    js=Path(__file__).with_name("stage1_landmark_v7_viewer.js").read_text()
    gate="Calibration gate passed" if cal["calibration_gate_passed"] else "Calibration gate failed"
    template=template.replace("/* V7_VIEWER_EXTENSION */",js).replace("Phase 1 ultrasound surfaces",f"{version} measured spine anatomical map")
    template=template.replace("<body>",'<body class="anatomicalMap">').replace(
        "drag to rotate · scroll to zoom","drag to rotate · Shift-drag to pan · scroll to zoom")
    arm=cal["selected"]
    template=template.replace("</header>",f'<p>{gate}. Displayed map {arm} · primary sequence initialization and conditional numbering.</p></header>')
    template=template.replace("Counting sequences and sacral edge","Counting sequences and comparison anchors")
    actor={}
    for sid,r in samples.items():
        art=out/"actor"/f"{sid}.npz"
        note=art.with_suffix(".json")
        h=seal["sessions"][sid]
        check(art,h["npz"]);check(note,h["json"])
        d=sealed(note)
        current=d["arms"][arm]
        d["display_arm"]=arm
        d["arms"]["B0"]=d["arms"][reproduction]
        previous=parent/"actor"/f"{sid}.json"
        check(previous,parent_seal["sessions"][sid]["json"])
        prior=sealed(previous)["arms"][parent_arm]
        raw=raw_sources(source,sid,r)
        with np.load(art,allow_pickle=False) as z:
            np.testing.assert_array_equal(r["xyz"],z["xyz_mm"])
            np.testing.assert_array_equal(z["vertex_index"],np.arange(len(r["xyz"])))
            arr={k.split("__")[1]:z[k] for k in z.files if k.startswith(arm+"__")}
            base={k.split("__")[1]:z[k] for k in z.files if k.startswith(reproduction+"__")}
            arr["calibration_comparator_level"]=z["A3__level"]
            arr["width_only_level"]=z["A3__level"]
            if version!="V7.2":
                combined={k.split("__")[1]:z[k] for k in z.files if k.startswith("Q-All__")}
                arr["combined_level"]=combined["level"]
        observed=np.asarray(raw["map"])
        good=np.flatnonzero(observed>=0)
        id_by_source=arr["region_id"][observed[good]]
        for i,q in enumerate(current["regions"]):
            ids=good[id_by_source==i]
            q["frames"]=np.unique(raw["frame"][ids]).tolist()
            q["lanes"]=np.unique(raw["lane"][ids]).tolist()
        assert d["cloud_sha256"]==scenes[sid]["v5"]["cloud_sha256"]==r["row"]["cloud_sha256"]
        p=inputs(old,old_seal,sid,r)["R2-61"]
        coords=r["xyz"]-np.array(d["origin_mm"])
        display={**cal,"selected":arm}
        current["compared_level_arrays"]={"calibration_comparator_level":"A3","width_only_level":"A3"}
        known=export_maps(out,sid,r,arr,current,seal,display)
        item=eval["sessions"][sid][arm]["region_identity"]["by_region"]
        ref_by={a["region"]:a["reference"] for a in item}
        payload=atlas_payload(current,arr,known,cfg,raw,ref_by)
        excluded=np.zeros(len(coords),np.uint8)
        for i,q in enumerate(current["regions"]):
            mark={"excluded":1,"unresolved":2}.get(q["state"],0)
            excluded[q["vertices"]]=mark
        payload["recovery"]={**actor_evidence(d,current["anchor"],base,arr,"A3"),"arm":arm,
            "counting":current["sequence_trace"],"starts":current["start_evidence"],
            "caudal":encode(excluded,"u1"),"previous_positions":prior["relative_positions_mm"],
            "relative_centers":current["relative_positions_mm"],"numberings":current["numbering_hypotheses"],
            "transition_reason":current["transition_reason"],"alignments":current["alignment_alternatives"]}
        l,part,s,_,sac,joint=reference(r)
        index=np.where(joint,l*31+(part+1)*5+s+1,0)
        correct=np.where(sac,arr["part"]==3,(l==arr["level"])&(part==arr["part"])&(s==arr["side"]))
        error=np.where(~joint,0,np.where(correct,1,np.where(known,2,3)))
        payload["offline"]={"identity":encode(index,"<u2"),"error":encode(error,"u1")}
        if version!="V7.2":
            payload["recovery"]["previous_method"]=previous_method
            variant=d["arms"]["Q-All"]
            for region,q in zip(payload["regions"],variant["regions"]):
                assert region["vertices"]==q["vertices"]
                region["combined"]={k:q[k] for k in ("identity","relative","status")}
            sources={u+1:[] for u in range(len(current["relative_positions_mm"]))}
            for key,sequence in current["sequences"].items():
                for q in sequence["observations"]:
                    if q["relative"]:
                        sources[q["relative"]].append({"sequence":key,"regions":q["regions"]})
            payload["recovery"]["independent_support"]=[
                {"position":u,"sources":v} for u,v in sources.items() if v]
            payload["recovery"]["combined_level"]=encode(arr["combined_level"],"u1")
            payload["recovery"]["recovered_identity"]=encode(
                known & ((arr["level"]!=base["level"])|(arr["side"]!=base["side"])), "u1")
        scene=scenes[sid]
        scene["v7"]=payload
        actor[sid]=actor_scene(scene)
        panels(out,sid,coords,scene,arr,base,p,error,method=version,baseline="V7" if version=="V7.2" else previous_method)
        if version!="V7.2" and sid in DETAILS:
            exact=np.where(sac,combined["part"]==3,(l==combined["level"])&(part==combined["part"])&(s==combined["side"]))
            named=(combined["part"]==3)|((combined["level"]>0)&(combined["side"]>=0))
            combined_error=np.where(~joint,0,np.where(exact,1,np.where(named,2,3)))
            for row,source_row in zip(variant["regions"],current["regions"]):
                row.update(frames=source_row["frames"],lanes=source_row["lanes"])
            q=atlas_payload(variant,combined,named,cfg,raw,{})
            q["recovery"]={**payload["recovery"],"arm":"Q-All"}
            panels(out,sid,coords,{**scene,"v7":q},combined,base,p,combined_error,
                   method="V7.3 Q-All",baseline=previous_method,suffix="combined_before_after")
        if sid in DETAILS:
            profile_figure(out,sid,d,eval["sessions"][sid]["edges"],prior["relative_positions_mm"],version,previous_method)
        print("exported",sid,len(coords),flush=True)
    for name,s in (("anatomical_spine_map",scenes),("anatomical_spine_map_actor",actor)):
        content=template.replace("__DATA__",json.dumps(s,separators=(",",":")).replace("</","<\\/"))
        if name.endswith("_actor"):
            content=content.replace('<option value="evaluator">Offline evaluator</option>',"")
        f=out/f"{name}.html"
        f.write_text(content)
        print(name,file_sha256(f),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","v6","old","parent","out"):
        parser.add_argument(key,type=Path)
    a=parser.parse_args()
    render(a.source,a.v6,a.old,a.parent,a.out)
