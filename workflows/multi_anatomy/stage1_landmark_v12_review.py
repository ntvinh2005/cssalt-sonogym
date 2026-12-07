"""Export indexed measured review pages and physically separate reference overlays."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2

import numpy as np
import torch

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v7_review import membership
from .stage1_landmark_v7_study import json_value
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v8_review import export_map
from .stage1_landmark_v9_review import build_view, evaluation_layers, load_geometry, save_viewer, verify_map
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v101_review import index
from .stage1_landmark_v101_reference import render_panel
from .stage1_landmark_v11_model import centered, geometry, initialized
from .stage1_landmark_v11_data import V9
from .stage1_landmark_v11_review import comparison
from .stage1_landmark_v111_run import measured_baseline, score_targets, score_other
from .stage1_landmark_v112_review import PREFIX, action_views, template
from .stage1_landmark_v112_run import PROTOCOL as V112, inputs
from .stage1_landmark_v12_data import target_scene
from .stage1_landmark_v12_run import PARENT, arguments, locked_models, predict_all, score_case
from .stage1_landmark_v12_train import PROTOCOL, load_joint, prediction
from .stage1_multilane_review import cameras, encode
from .stage1_multilane_clouds import read_cloud

LABELS=("TP","SAP","SP","Sacrum","Other")


def side_by_side(folder,evaluator,arms):
    ending="" if evaluator else "_actor"
    dst=folder/f"comparison{ending}.html"
    options="".join(f"<option>{k}</option>" for k in arms if k in PARENT)
    dst.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>Compare measured anatomical partitions</title>
<style>body{{margin:0;background:#101820;color:#eaf2f9;font:15px system-ui}}
header{{padding:10px}} main{{display:grid;grid-template-columns:1fr 1fr;height:calc(100vh - 52px)}}
iframe{{width:100%;height:100%;border:0;border-right:1px solid #495663}}</style>
<header><label for="method">Compare with the initial partition</label><select id="method">{options}</select></header>
<main><iframe id="baseline" title="Initial partition"></iframe><iframe id="candidate" title="Refined partition"></iframe></main>
<script>const chosen=document.querySelector('#method');
const requested=new URLSearchParams(location.search).get('arm');
const options=[...chosen.options].map(o=>o.value);
chosen.value=options.includes(requested)?requested:'R5';
const partners={{JH:'JC','JH-R':'JH'}};
function update(){{
 const path='{PREFIX}{ending}.html?arm=';
 document.querySelector('#baseline').src=path+(partners[chosen.value]||'J0');
 document.querySelector('#candidate').src=path+chosen.value;
}}
chosen.onchange=update;update();</script></html>""")
    return dst


def web_template():
    result=template().replace("V11.2 measured anatomical instances","V12 measured anatomical instances")
    result=result.replace("const parts=['TP','SAP','SP','Sacrum'];","const parts=['TP','SAP','SP','Sacrum','Other'];")
    result=result.replace("[.68,.40,.89]]","[.68,.40,.89],[.65,.60,.54]]")
    script="""
if (Object.values(data).some(q=>q.v7.offline)) {
  offline.add('atlasRecoveryChanges');
  addInstanceColorOption('atlasRecoveryChanges','Newly recovered or damaged · evaluator');
}
const beforeV12Appearance=v7Appearance;
v7Appearance=function(layer,mode){
  const base=beforeV12Appearance(layer,mode);
  if(!base || mode!=='atlasRecoveryChanges' || !evaluator())return base;
  const change=decode(currentMap.offline?.recovery,Uint8Array);
  return i=>change[i]===1?[.28,.85,.56]:change[i]===2?[.95,.37,.32]:grayV8;
};
const beforeV12Legend=atlasLegend;
atlasLegend=function(){
  beforeV12Legend();
  if(colors.value==='atlasRecoveryChanges')legend.append(' · green recovered · red damaged');
};
if (Object.values(data).some(q=>q.v7.offline?.panel)) {
  const link=document.createElement('a');
  const panel=Object.values(data)[0].v7.offline.panel;
  link.href=panel;
  link.textContent='Offline source and ultrasound evidence';
  link.target='_blank';
  link.rel='noopener';
  atlas.atlasControls.append(link);
}
"""
    return result.replace("window.addEventListener('resize',draw);rebuild();",
                          script+"\nwindow.addEventListener('resize',draw);rebuild();")


def review_case(out, sid, role, row, scene, ref, other, predictions, operations, graphs, score, chosen, matrix):
    review=out/"review"
    folder=review/sid
    folder.mkdir(parents=True,exist_ok=True)
    xyz=scene["xyz"]
    fused,visits=load_geometry(row)
    np.testing.assert_array_equal(xyz,fused["xyz_mm"])
    origin=xyz.mean(0,dtype=np.float64)
    shifted=np.rint((xyz-origin)*10)
    if np.abs(shifted).max()>32767:
        raise ValueError("Measured display range exceeded")
    views, evaluators, files, maps={}, {}, {}, {}
    for arm,pred in predictions.items():
        np.testing.assert_array_equal(pred["xyz_mm"],xyz)
        np.testing.assert_array_equal(pred["vertex_index"],scene["vertex_index"])
        base=predictions.get(PARENT.get(arm),pred)
        groups,arrays,view=build_view(pred["membership"],pred["semantic"],pred["probability"],
                      np.full(len(xyz),-1,np.int8),xyz,origin,visits,base["membership"])
        graphs_row=graphs.get(arm)
        if graphs_row is not None:
            view.update(action_views(graphs_row["vertex_node"],operations[arm],base,pred))
            view["operations"]=json_value([
                {**op,"edges":[{**edge,"xyz":(graphs_row["node_xyz"][edge["nodes"]]-origin).tolist()}
                               for edge in op["edges"]]} for op in operations[arm]
            ])
        ev,_=evaluation_layers(view,score["scores"][arm],ref["truth"],arrays["cluster"])
        sem=np.where(ref["semantic_target"]>=0,ref["semantic_target"],other["expanded_target"])
        change=pred["semantic"]!=base["semantic"]
        ev["offline"]["semantic_correction"]=encode(np.where(change,np.where(sem<0,3,np.where(sem==pred["semantic"],1,2)),0),"u1")
        ev["offline"]["semantic_error"]=encode((sem>=0)&(sem!=pred["semantic"]),"u1")
        transition=score["edits"].get(arm,{}).get("changes",{})
        changes=np.zeros(len(xyz),np.uint8)
        keys={x["identity"]:x["vertices"] for x in ref["references"]}
        for code,name in ((1,"new_strict_recoveries"),(2,"g0_matched_damaged")):
            for identity in transition.get(name,[]):
                changes[keys[identity]]=code
        ev["offline"]["recovery"]=encode(changes,"u1")
        ev["offline"]["edit_quality"]=json_value([
            {**op,"semantic_corrected":0,"semantic_harmed":0,"unknown":0}
            for op in score["edits"].get(arm,{}).get("operation_quality",[])
        ])
        if arm in graphs:
            for record,op in zip(ev["offline"]["edit_quality"],operations[arm]):
                at=np.isin(graphs[arm]["vertex_node"],op["nodes"])
                labels=sem[at]
                record.update(semantic_corrected=int(((labels==op["final_class"])&
                    (labels!=op["original_class"][0])).sum()),semantic_harmed=int(((labels==op["original_class"][0])&
                    (labels!=op["final_class"])).sum()),unknown=int((labels<0).sum()))
        views[arm],evaluators[arm],maps[arm]=view,ev,arrays
        export_map(folder/arm,sid,xyz,{**arrays,"source_component":base["membership"],
            "source_membership":pred["membership"],"initial_semantic":base["semantic"],
            "semantic_probability":pred["probability"],"decoder_eligible":pred["decoder_eligible"]},
            groups,arm,row["cloud_sha256"],None,semantic_names=LABELS)
        directory=folder/arm/"maps"/sid
        verify_map(directory,xyz,scene["vertex_index"],arrays["cluster"])
        files.update({str(p.relative_to(folder)):file_sha256(p) for p in directory.glob("cluster_map.*")})
    visit=membership(visits)
    shared={"session_label":sid,"cameras":{k:v.tolist() for k,v in matrix.items()},"landmarks":[],
        "pointSources":np.column_stack([fused[k] for k in ("frame","lane","pixel_row","pixel_col")]).tolist(),
        "layers":{"A_fused":{"xyz":encode(shifted,"<i2"),"count":len(xyz),"alpha":1.,"color":[.71,.75,.79],"size":3,
            "name":"Measured fused surface","lane":encode(fused["lane"],"u1"),"observations":encode(fused["observations"],"<u2")}},
        "v5":{"predictions":{},"cloud_sha256":row["cloud_sha256"]}}
    atlas={"clustering":True,"semanticGraph":True,"hardGraph":True,"method":chosen if chosen in views else "A0",
           "baseline_arm":"A0","expected_arms":list(predictions),"frames":visit["frame"],"lanes":visit["lane"]}
    public={**shared,"v7":{**atlas,"views":views}}
    private={"identity":encode(np.maximum(ref["truth"]+1,0),"<u2"),"identities":[r["identity"] for r in ref["references"]]}
    proof=(out/"target/privileged/fitting/quality"/f"{scene['anatomy']}.json" if role=="target" else
           out/"review_evidence"/sid/"quality"/f"{sid}.json")
    if proof.is_file():
        evidence=sealed(proof)
        panel=Path(evidence["panel_path"])
        check(panel,evidence["panel_sha256"])
        copy2(panel,folder/"source_evidence.png")
        private["panel"]="source_evidence.png"
    evaluator={**shared,"v7":{**atlas,"views":evaluators,"offline":private}}
    pages=web_template()
    written=[save_viewer(folder,pages,{sid:public},True),save_viewer(folder,pages,{sid:evaluator}),
             side_by_side(folder,False,predictions),side_by_side(folder,True,predictions)]
    print("Verified measured outputs",role,sid,len(xyz),len(predictions),flush=True)
    if sid in ("s0928","s0727","s1372","s1395") or role=="target":
        arms=tuple(a for a in ("A0","J0","R3","R5","JH","JH-R") if a in maps)
        comparison(review,sid,xyz-origin,matrix["posterior"],ref["truth"],ref["references"],maps,score["scores"],arms=arms)
    return {"role":role,"vertices":len(xyz),"arms":list(predictions),"exact_index_exports_verified":True,
            "numerical_sha256":files,"viewer_sha256":{p.name:file_sha256(p) for p in written}}


def archived_evidence(out,root,role,sid,row,ref,other):
    case=root/"cases"/sid
    inventory=sealed(case/"anatomy_inventory.json")["anatomies"][sid]
    study=root/"privileged"/("calibration" if role=="calibration" else "held")/"studies"/f"{sid}.json"
    references=npz(Path(ref["reference_path"]))
    path=Path(row["actor"])
    raw,fused=(read_cloud(path/f"A_{name}.npz") for name in ("raw","fused"))
    source=(row,Path(inventory["crop"]["native_ct"]),Path(inventory["processed_labels"]),
            case/"privileged/ct_semantic"/f"{sid}.nii.gz",Path(row["public_acquisition"]),
            case/"privileged/echo"/sid,None)
    render_panel(out/"review_evidence"/sid,sid,study,references,other,raw,fused,source)


def render(data,previous,old_graph,out):
    torch.set_num_threads(2)
    lock,trained=locked_models(out)
    outcome=sealed(out/"retrospective_predictions.json")
    check(out/"selection.json",outcome["selection_sha256"])
    matrix=cameras(np.array([[0,0,-1],[1,0,0],[0,-1,0]]))
    rows={}
    for role in ("calibration","retrospective"):
        score=sealed(out/f"{role}.json")
        hashes=lock["calibration_actor"] if role=="calibration" else outcome["actors"]
        src="calibration" if role=="calibration" else "fresh"
        for sid,row,scene,_,root,bundle,split,prior_seal in inputs(data,previous,src):
            dest=out/"eval"/role/sid
            predictions={}
            for arm,stamp in hashes[sid].items():
                p=dest/f"{arm}.npz"
                check(p,stamp)
                predictions[arm]=npz(p)
            ref=score_targets(root,bundle,scene,split,src,prior_seal if src=="fresh" else None)
            other=score_other(root,bundle,scene,src)
            if sid in ("s0928","s0727","s1372"):
                archived_evidence(out,root,role,sid,row,ref,other)
            operations=sealed(dest/"operations.json")
            graphs={arm:npz(dest/f"{arm}-graph.npz") for arm in operations}
            rows[sid]=review_case(out,sid,role,row,scene,ref,other,predictions,operations,graphs,
                                  score["sessions"][sid],lock["selected"],matrix)
    if (out/"D16-Hard.json").exists() and sealed(out/"D16-Hard.json")["target_views"]:
        config={**read_json(PROTOCOL),"target_views_used":lock["target_views_used"]}
        previous_models=sealed(previous/"models.json")
        split=sealed(previous/"split.json")
        state={arm:load_joint(Path(previous_models["models"][name]["checkpoint"]),torch.device("cpu"))
               for arm,name in (("B0","B2-D16"),("J0","J1-D16"))}
        frozen=initialized(split,torch.device("cpu")).eval()
        models=arguments(old_graph,out)
        results={}
        for sid in sealed(out/"D16-Hard.json")["target_views"]:
            row,scene,ref,other=target_scene(data,out,previous,sid)
            originals={k:prediction(scene,split,model,torch.device("cpu")) for k,model in state.items()}
            geom=geometry(scene["xyz"],"cpu")
            xyz=torch.from_numpy(centered(scene["xyz"],read_json(V9)))
            originals={"A0":measured_baseline(scene,split,frozen,geom,xyz),**originals}
            p,op,g,diag=predict_all(originals,scene,split,trained,models,config,read_json(V112),lock["JH_refinement_policy"])
            scored=score_case(scene,ref,other,p,op,g,diag)
            key=sid+"-target"
            results[key]=scored
            rows[key]=review_case(out,key,"target",row,scene,ref,other,p,op,g,scored,lock["selected"],matrix)
        receipt(out/"target_examples.json",results)
    root=out/"review"
    receipt(root/"review_manifest.json",{"sessions":rows,
        "actor_index_sha256":index(root,rows,False,prefix=PREFIX,version="V12"),
        "evaluator_index_sha256":index(root,rows,True,prefix=PREFIX,version="V12")})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("data","previous","refinement","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    render(a.data,a.previous,a.refinement,a.out)
