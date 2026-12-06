"""Assemble immutable measured data, annotation ledgers and affinity examples."""

import argparse
from hashlib import sha256
from collections import Counter
from itertools import combinations
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v5_evaluate import clusters
from .stage1_landmark_v6_data import LUMBAR, check, fusion_membership, sealed
from .stage1_landmark_v7_study import PROTOCOL as V7, predict, prepare, reference
from .stage1_landmark_v72_controls import sides_v7
from .stage1_landmark_v8 import cluster_arms
from .stage1_landmark_v8_audit import PROTOCOL as V8, partition
from .stage1_landmark_v8_evaluation import PARTS, evaluate, references
from .stage1_landmark_v8_study import CLUSTERING, arrays
from .stage1_landmark_v81_data import emit, new_reference, receipt
from .stage1_landmark_v81_prepare import PROTOCOL
from .stage1_multilane_clouds import read_cloud

REASONS = ("supported","unresolved S1","conflicting fusion","competing vertebra",
           "no qualified same ray","surface distance","no consistent exterior owner",
           "reviewable boundary candidate","part boundary","no supported target part")


def counts(z):
    _, part, side, lumbar, sacrum, joint = reference(z)
    return {"measured":len(part),"lumbar_owner":int(lumbar.sum()),"sacrum_owner":int(sacrum.sum()),
            "s1":int(np.sum(z["instance"]==-3)),"fine":int(np.sum(z["semantic"]>=0)),
            "lumbar_target_part":int(np.sum(lumbar&np.isin(part,[0,1,2]))),
            "verified_laterality":int(np.sum(lumbar&(side>=0))),"joint_lumbar":int(np.sum(lumbar&joint)),
            "lumbar_without_joint_reference":int(np.sum(lumbar&~joint)),"unknown_owner":int(np.sum(z["instance"]==-1))}


def apply_review(src, decisions):
    data={k:v.copy() for k,v in src.items()}
    ledger=[]
    for i, row in decisions.items():
        if not row["approve"]:
            continue
        if "proposed_part" not in src or src["proposed_part"][i] not in (0,1,2):
            raise ValueError(f"Review tried to promote an unsupported source: {i}")
        if src["semantic"][i]>=0 or src["owner_level"][i] not in LUMBAR:
            raise ValueError(f"Review tried to change a historical/unsupported label: {i}")
        old = [int(src[k][i]) for k in ("owner_level","semantic","side")]
        part=int(src["proposed_part"][i])
        side=int(src["proposed_side"][i]) if part<2 else 2
        data["semantic"][i]=part
        data["side"][i]=side
        data["unresolved_reason"][i]=0
        ledger.append({"vertex_index":i,"original":old,"revised":[old[0],part,side],
                       "source_r2_index":int(src["r2_index"][i]),"source_owner_ijk":src["owner_ijk"][i].tolist(),
                       "contributing_frames":int(src["support_frames"][i]),"contributing_lanes":int(src["support_lanes"][i]),
                       "reason":row["reason"],"review_status":"prediction-blinded provisional project review",
                       "reviewer":row["reviewer"]})
    label_status=np.where(data["semantic"]>=0,1,0).astype(np.uint8)
    if ledger:
        label_status[[q["vertex_index"] for q in ledger]]=2
    data["annotation_status"]=label_status
    data["instance_identity_uncertain"]=(data["owner_level"]==0)|(data["owner_level"]==26)|(data["semantic"]<0)|(
        np.isin(data["semantic"],[0,1])&~np.isin(data["side"],[0,1]))
    return data,ledger


def supervised_pairs(xyz,truth,refs,actor,cfg):
    instances=[r["identity"] for r in refs]
    minimum=cfg["minimum_pair_points"]
    assignments=set()
    patches=[]
    for group in actor:
        at=np.asarray(group["vertices"],dtype=int)
        ids,n=np.unique(truth[at],return_counts=True)
        good=ids>=0
        order=np.flatnonzero(good)
        winner=order[np.argmax(n[order])] if len(order) else None
        labelled=n[ids!=-1].sum()
        owner=None
        if winner is not None and n[winner]>=minimum and n[winner]>=cfg["minimum_pair_purity"]*labelled:
            if refs[ids[winner]]["part"]==group["part"]:
                owner=int(ids[winner])
        patches.append({"vertices":at.tolist(),"part":group["part"],"owner":owner,"qualified":int(labelled),
                        "source":"frozen C0 component","ambiguous":bool(labelled and owner is None)})
        if owner is not None:
            assignments.add(tuple(np.sort(at)))
    raw_count=len(patches)
    # Add measured disconnected reference fragments. The identity is metadata for the target only.
    for i,r in enumerate(refs):
        for fragment in clusters(xyz,r["vertices"],4,minimum):
            at=np.sort(fragment)
            if tuple(at) not in assignments:
                patches.append({"vertices":at.tolist(),"part":r["part"],"owner":i,"qualified":len(at),
                                "source":"connected qualified reference patch","ambiguous":False})
    centers=np.array([np.median(xyz[p["vertices"]],axis=0) for p in patches])
    pairs=[]
    for i,j in combinations(range(len(patches)),2):
        a,b=patches[i],patches[j]
        if a["part"]!=b["part"]:
            continue
        d=np.abs(centers[i]-centers[j])
        if d[0]>cfg["pair_radius_mm"] or d[1]>22 or d[2]>25 or not (a["qualified"] and b["qualified"]):
            continue
        if np.intersect1d(a["vertices"],b["vertices"]).size:
            continue
        tag="ambiguous" if None in (a["owner"],b["owner"]) else ("same" if a["owner"]==b["owner"] else "different")
        pair={"patches":[i,j],"part":PARTS[a["part"]],"target":tag,
              "identities":[instances[p["owner"]] if p["owner"] is not None else None for p in (a,b)],
              "matched_v8_pair_protocol":j<raw_count}
        pairs.append(pair)
    edge_arrays=[]
    for component,group in enumerate(actor):
        at=np.asarray(group["vertices"],dtype=int)
        # Count only qualified same-class edges when quoting verified labels.
        e=cKDTree(xyz[at]).query_pairs(4.,output_type="ndarray")
        ends=at[e]
        labels=truth[ends]
        both=(labels>=0).all(1)
        compatible=np.array([r["part"] for r in refs]+[-1,-1],dtype=int)
        both &= (compatible[labels]==group["part"]).all(1)
        label=np.where(both,np.where(labels[:,0]==labels[:,1],1,0),-1)
        edge_arrays.append(np.column_stack((ends,np.full(len(e),component),np.full(len(e),group["part"]),label)))
    edges=np.concatenate(edge_arrays) if edge_arrays else np.empty((0,5),dtype=int)
    return patches,pairs,edges


def anatomy_row(acc, case, truth, refs, pairs, edges, mode):
    result={}
    for i,part in enumerate(PARTS):
        part_pairs=[p for p in pairs if p["part"]==part]
        cross=edges[(edges[:,3]==i)&(edges[:,4]==0),:2]
        reference_edges=truth[cross]
        owner_pairs=sorted({tuple(sorted(x)) for x in reference_edges.tolist()})
        tags={key:sum(p["target"]==key for p in part_pairs) for key in ("same","different","ambiguous")}
        result[part]={"fragment_pairs":tags,"same_distinct_instances":sorted({p["identities"][0] for p in part_pairs
                     if p["target"]=="same"}),"different_distinct_instance_pairs":sorted({tuple(sorted(p["identities"])) for p in part_pairs
                     if p["target"]=="different"}),"cross_edges":len(cross),
                     "same_edges":int(np.sum((edges[:,3]==i)&(edges[:,4]==1))),
                     "ambiguous_edges":int(np.sum((edges[:,3]==i)&(edges[:,4]==-1))),
                     "boundaries":[[refs[a]["identity"],refs[b]["identity"]] for a,b in owner_pairs],
                     "v8_pair_protocol":dict(Counter(p["target"] for p in part_pairs if p["matched_v8_pair_protocol"]))}
    acc[case][mode]=result


def identity_check(sources, inventory, historical_v5):
    checks={}
    for case,e in sources.items():
        if case!=e["anatomy"] or e["role"]=="evaluation":
            continue
        if case in historical_v5:
            files={Path(p).name:(Path(p),digest) for p,digest in historical_v5[case]["assets"].items()}
            label, label_digest=files["combined_label_map.nii.gz"]
            _,ct_digest=files["ct.nii.gz"]
        else:
            r=inventory[case]
            label, label_digest=Path(r["processed_labels"]),r["processed_labels_sha256"]
            ct_digest=check(Path(r["crop"]["native_ct"]),r["crop"]["native_ct_sha256"])
        check(label,label_digest)
        mask=np.asarray(nib.load(label).dataobj,dtype=np.uint8)
        ijk=np.argwhere(mask==27).astype("<i4")
        if not len(ijk):
            raise ValueError(f"{case}: missing L5 in source ownership grid")
        fingerprint=sha256((ijk-ijk.min(0)).tobytes()).hexdigest()
        if any(ct_digest==v["CT_sha256"] or fingerprint==v["translation_invariant_l5_voxel_sha256"]
               for v in checks.values()):
            raise ValueError(f"{case}: exact duplicate CT or translated L5 voxel mask")
        checks[case]={"CT_sha256":ct_digest,"processed_mask_sha256":label_digest,
                      "translation_invariant_l5_voxel_sha256":fingerprint,"L5_voxels":len(ijk)}
    return checks


def merge_counts(accuracy, roles, mode):
    selected=[q[mode] for q in accuracy.values() if q["role"] in roles and mode in q]
    if not selected:
        return {}
    coverage={k:sum(q["coverage"][k] for q in selected) for k in selected[0]["coverage"]}
    confusion=np.sum([q["semantic_reference_class_by_prediction"] for q in selected],axis=0)
    scores={arm:{p:{k:sum(q["scores"][arm]["groups"][p][k] for q in selected)
                      for k in ("reference","matched_50","matched_75","merged","fragmented","unsupported",
                                "insufficient_semantic_support")}
                  for p in PARTS} for arm in ("C0","C1")}
    return {"sessions":len(selected),"coverage":coverage,"semantic_confusion":confusion,"scores":scores}


def build(data, source, v5, v51, v6, v8, reviews_path, output):
    output.mkdir(parents=True,exist_ok=False)
    cfg=read_json(PROTOCOL)
    eval_cfg=read_json(V8)
    partitions=sealed(data/"partitions.json")
    old=sealed(v6/"dataset.json")
    ancestry=sealed(source/"model_a_dependencies.json")
    previous=sealed(v8/"predictions.json")
    semantic_seal=sealed(v51/"prediction_seal.json")["arms"]
    new=sealed(data/"anatomy_inventory.json")["anatomies"]
    reviews=read_json(reviews_path)
    sources={}
    all_rows=set()
    models={}
    v7=read_json(V7)
    v8_config=read_json(CLUSTERING)
    for case in old["sessions"]:
        row=old["sessions"][case]
        src={"role":row["role"],"anatomy":row["anatomy"],"actor":str(source/"actor"/case),
             "frozen_clusters":str(v8/"actor"/f"{case}.npz"),"frozen_clusters_sha256":previous["sessions"][case]["npz"],
             "public_acquisition":ancestry["sessions"][case]["inference_public"],
             "historical_reference":str(v6/"labels"/f"{case}.npz"),"historical_reference_sha256":row["labels_sha256"],
             "cloud_sha256":row["cloud_sha256"],"Model_A":ancestry["sessions"][case],
             "measured_vertices":row["fused_points"]}
        src["historical_semantic_predictions"]={
            k:{"path":str(v51/"predictions"/f"{k}-{case}.npz"),"sha256":semantic_seal[k]["sessions"][case]["sha256"]}
            for k in ("R2-61","E1-61") if case in semantic_seal[k]["sessions"]}
        sources[case]=src
    for case,row in new.items():
        if row["role"] not in ("new_training","historical_validation"):
            continue
        if not (data/"privileged/references"/f"{case}.json").exists():
            continue
        actor=data/"actor"/case
        flow=sealed(actor/"actor.json")
        timing=sealed(actor/"timing.json")
        sources[case]={"role":row["role"],"anatomy":case,"actor":str(actor),"frozen_clusters":str(actor/"clusters.npz"),
                       "frozen_clusters_sha256":timing["clusters_sha256"],
                       "public_acquisition":str(data/"acquisitions"/f"{case}_raster"/"public"),
                       "Model_A":{"checkpoint_sha256":flow["checkpoint_sha256"],
                                  "checkpoint_manifest":str(source/"model_a/F7/frozen.json"),
                                  "fitting_selection_and_calibration":sealed(source/"model_a/F7/frozen.json")["training_side_sessions_by_role"]},
                       "cloud_sha256":flow["files"]["A_fused.npz"]}
    fingerprints=identity_check(sources,new,sealed(v5/"inventory.json")["anatomies"])
    accuracy={}
    affinity={}
    point_ledger={}
    for case,e in sources.items():
        if e["role"]=="evaluation":
            actor=Path(e["actor"])
            check(actor/"A_fused.npz",e["cloud_sha256"])
            check(actor/"A_raw.npz",sealed(actor/"actor.json")["files"]["A_raw.npz"])
            check(Path(e["historical_reference"]),e["historical_reference_sha256"])
            continue
        p=data/"privileged/references"/f"{case}.npz"
        receipt_row=sealed(p.with_suffix(".json"))
        check(p,receipt_row["references_sha256"])
        all_rows.add(case)
        if "historical_reference" not in e:
            new_reference(data,case,verify=True)
        with np.load(p,allow_pickle=False) as z:
            old_data=dict(z)
        actor=Path(e["actor"])
        raw,fused=(read_cloud(actor/f"A_{k}.npz") for k in ("raw","fused"))
        check(actor/"A_fused.npz",e["cloud_sha256"])
        membership=fusion_membership(raw,fused,1.5)
        np.testing.assert_array_equal(membership,old_data["raw_to_fused"])
        provenance={"map":membership,"frame":raw["frame"],"lane":raw["lane"]}
        fn=Path(e["frozen_clusters"])
        check(fn,e["frozen_clusters_sha256"])
        replay={}
        with np.load(fn,allow_pickle=False) as a:
            np.testing.assert_array_equal(a["xyz_mm"],fused["xyz_mm"])
            np.testing.assert_array_equal(a["vertex_index"],old_data["measured_index"])
            prediction=a["semantic"]
            if "historical_reference" in e:
                p=predict(v51,"R2-61",fused["xyz_mm"],models)
                # CPU kernels can differ slightly across HiPerGator node generations.
                archive_p=a["probability"]
                np.testing.assert_allclose(p,archive_p,rtol=0,atol=1e-4)
                replay["maximum_probability_delta"]=float(np.max(np.abs(p-archive_p)))
                replay["argmax_disagreements"]=int(np.sum(p.argmax(1)!=prediction))
                x,_,regions,anchor=prepare({"xyz":fused["xyz_mm"]},archive_p,v7)
                midline,side=sides_v7(regions,anchor,v7)
                rerun=cluster_arms(x,archive_p,partition(regions,side),midline,v8_config,v7)
                for method in ("C0","C1"):
                    indices,hands=arrays(rerun[method],len(p))
                    np.testing.assert_array_equal(a[method+"__membership"],indices)
                    np.testing.assert_array_equal(a[method+"__side"],hands)
                replay["historical_cluster_and_side_membership_exact"]=True

        arms=sealed(Path(receipt_row["v8_actor"]))["arms"]
        review_rows={int(i):r for i,r in reviews.get(case,{}).items()}
        approved={i for i,r in review_rows.items() if r["approve"]}
        if approved:
            paths=[data/"privileged/review_panels"/f"{case}.json",
                   *sorted((data/"privileged/review_remaining").glob(f"{case}-*.json"))]
            evidence=set()
            for path in paths:
                panel=sealed(path)
                check(path.with_suffix(".png"),panel["png_sha256"])
                evidence.update(q["vertex"] for q in panel["candidates"].values()
                                if q["sampling_stratum"]=="boundary_candidate")
            if approved-evidence:
                raise ValueError(f"{case}: reviewed vertex lacks sealed source panel")
        edited,ledger=apply_review(old_data,review_rows)
        point_ledger[case]={"reviewed_historical_additions":ledger}
        if "historical_reference" not in e:
            added=np.flatnonzero((edited["owner_level"]>0)|(edited["semantic"]>=0))
            point_ledger[case]["new_session_additions"]={"vertices":added,"old_identity":None,
                 "owner":edited["owner_level"][added],"part":edited["semantic"][added],"side":edited["side"][added],
                 "r2_index":edited["r2_index"][added],"processed_voxel_ijk":edited["owner_ijk"][added],
                 "reason":"qualified same-ray exterior correspondence and fusion checks",
                 "review_status":"simulator-supported automatic transfer with separate stratified review"}
        d=output/"actor_membership"/f"{case}.npz"
        e["raw_to_fused_path"]=str(d)
        e["raw_to_fused_sha256"]=emit(d,raw_to_fused=membership,vertex_index=np.arange(len(fused["xyz_mm"])))
        e["acquisition_receipt"]={k:sealed(actor/"actor.json")[k] for k in
                                 ("public_frames_sha256","public_ultrasound_sha256","raster_frames","threshold")}

        ref=output/"privileged/references"/f"{case}.npz"
        e["measured_vertices"]=len(old_data["measured_index"])
        e["expanded_reference"]=str(ref)
        e["expanded_reference_sha256"]=emit(ref,**edited)
        e["review_panel_sha256"] = (file_sha256(data/"privileged/review_panels"/f"{case}.png")
                                    if (data/"privileged/review_panels"/f"{case}.png").exists() else None)
        affinity[case]={}
        accuracy[case]={"role":e["role"],"point_changes":len(ledger),
                        "historical_actor_replay":replay,
                        "new_reference_replayed_equal":"historical_reference" not in e}
        if "historical_reference" in e:
            accuracy[case]["newly_scoreable_clusters"]={}
        else:
            capture=Path(e["public_acquisition"]).parent
            with np.load(capture/"privileged/raw_labels.npz",allow_pickle=False) as z:
                planes=z["raw_labels"][1:]
            e["acquisition_summary_sha256"]=file_sha256(capture/"summary.json")
            receipt_row["observable_plane_rays"]={str(k):int(np.any(planes==k,axis=1).sum())
                                                  for k in (25,26,*LUMBAR)}

        for mode, means in (("historical",old_data),("expanded",edited)):
            if mode=="historical" and "historical_reference" not in e:
                continue
            record={**means,"xyz":fused["xyz_mm"]}
            truth,refs,unknown=references(record,provenance,eval_cfg)
            _,part,_,_,_,_=reference(record)
            known=part>=0
            confusion=np.bincount((4*part[known]+prediction[known]),minlength=20).reshape(5,4)
            scores={k:evaluate(arms[k],truth,refs,prediction,eval_cfg) for k in ("C0","C1")}
            accuracy[case][mode]={"coverage":counts(record),"semantic_reference_class_by_prediction":confusion.tolist(),
                                  "unknown":unknown,"scores":scores}
            if mode=="expanded" and "historical_reference" in e:
                for k,score in scores.items():
                    old_scores=accuracy[case]["historical"]["scores"][k]["clusters"]
                    accuracy[case]["newly_scoreable_clusters"][k]=sum(
                        a["qualified"]<eval_cfg["minimum_reference_vertices"]<=b["qualified"]
                        for a,b in zip(old_scores,score["clusters"]))
            if e["role"] in ("training","new_training"):
                patches,pairs,edges=supervised_pairs(fused["xyz_mm"],truth,refs,arms["C0"],cfg)
                anatomy_row(affinity,case,truth,refs,pairs,edges,mode)
                if mode=="expanded":
                    q=output/"privileged/affinity"/f"{case}.npz"
                    emit(q,edges=edges,truth=truth)
                    receipt(q.with_suffix(".json"),{"reference_identities":[r["identity"] for r in refs],
                            "patches":patches,"pairs":pairs,"edge_columns":["vertex_a","vertex_b","component","part","target"],
                            "edge_target":{"-1":"ambiguous","0":"different","1":"same"},"npz_sha256":file_sha256(q)})
            if mode=="expanded":
                receipt(ref.with_name(f"{case}_instances.json"),{"instances":refs,"qualified_membership":truth,
                        "reference_sha256":e["expanded_reference_sha256"],"annotation_receipt":receipt_row})
    if set(reviews)-all_rows:
        raise ValueError("Review decision references a non-development or unprocessed session")
    largest=partitions["D6"]+[case for case in cfg["new_training"] if case in sources]
    cohorts={"D6":partitions["D6"],"largest_verified_fitting":largest}
    for n in (12,24):
        if len(largest)>=n:
            cohorts[f"D{n}"]=largest[:n]
    refs={"schema":"stage1-model-b-v8-1","sessions":sources,"nested_fitting":cohorts,
          "prospective_calibration":partitions["prospective_calibration"],"independent_evaluation":partitions["independent_evaluation"],
          "protocol_sha256":file_sha256(PROTOCOL),"historical_v6_dataset_sha256":file_sha256(v6/"dataset.json"),
          "reference_isolation":"Only actor manifests and public acquisitions may enter inference.",
          "annotation_status":{"0":"unlabelled","1":"historical or automatic simulator-supported label",
                               "2":"provisionally added after blinded project review"},
          "unresolved_reason":REASONS}
    semantic={model:sealed(v51/"models"/model/"frozen.json")["checkpoint_sha256"] for model in ("R2-61","E1-61")}
    refs["frozen_checkpoints"]=semantic
    refs["identity_checks"]=fingerprints
    summary={k:{mode:merge_counts(accuracy,roles,mode) for mode in ("historical","expanded")}
             for k,roles in (("original_fitting",{"training"}),("new_fitting",{"new_training"}),
             ("all_fitting",{"training","new_training"}),("historical_calibration",{"calibration"}),
             ("additional_historical_validation",{"historical_validation"}))}

    actor_manifest={
        "sessions":{sid:{k:v for k,v in row.items() if k not in ("historical_reference","historical_reference_sha256",
                   "expanded_reference","expanded_reference_sha256","review_panel_sha256")} for sid,row in sources.items()},
        "nested_fitting":cohorts,"checkpoint_sha256":semantic}
    for name,r in (("dataset.json",refs),("actor_manifest.json",actor_manifest),("development_diagnostics.json",accuracy),
                   ("coverage_summary.json",summary),("privileged/annotation_change_ledger.json",point_ledger),("privileged/affinity_statistics.json",affinity)):
        receipt(output/name,r)
    print("sealed",len(sources),"sessions",len(largest),"fitting anatomies",sum(len(q["reviewed_historical_additions"]) for q in point_ledger.values()),"promoted points",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","source","v5","v51","v6","v8","reviews","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    build(a.data,a.source,a.v5,a.v51,a.v6,a.v8,a.reviews,a.output)
