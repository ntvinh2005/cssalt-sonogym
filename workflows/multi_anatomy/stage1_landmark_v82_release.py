"""Seal independently reviewed point labels and score frozen predictions."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import LUMBAR, check, sealed
from .stage1_landmark_v7_study import reference
from .stage1_landmark_v8_audit import PROTOCOL as V8
from .stage1_landmark_v8_audit import dominant
from .stage1_landmark_v8_evaluation import evaluate, references
from .stage1_landmark_v81_boundaries import boundary_edges
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v81_dataset import anatomy_row, counts, merge_counts, supervised_pairs
from .stage1_landmark_v82 import PARTS, PROTOCOL
from .stage1_multilane_clouds import read_cloud


def historical_v8_pairs(xyz, truth, refs, actor):
    """Replay the V8 fragment eligibility rules on frozen C0 membership."""
    clusters = [(row, dominant(truth, row["vertices"])) for row in actor]
    qualified = [
        (row["part"], owner, np.median(xyz[row["vertices"]], axis=0))
        for row, owner in clusters if owner is not None
    ]
    return [
        {"part": PARTS[part], "target": "same" if a == b else "different",
         "identities": [refs[a]["identity"], refs[b]["identity"]]}
        for (part, a, x), (other, b, y) in combinations(qualified, 2)
        if part == other and np.all(abs(x - y) <= [50, 22, 25])
    ]


def decisions(folder):
    by_patch=defaultdict(dict)
    for file in sorted(folder.glob("*.json")):
        payload=read_json(file)
        reviewer=payload["reviewer"]
        for key,value in payload["decisions"].items():
            if reviewer in by_patch[key]:
                raise ValueError(f"Repeated review by {reviewer}: {key}")
            if not value.get("reason"):
                raise ValueError(f"Missing source rationale: {key}")
            by_patch[key][reviewer]={**value,"decision_file":file.name}
    return by_patch


def consensus(patch, reviews):
    vertices=set(patch["vertices"])
    votes=[]
    for r in reviews.values():
        at=r["accept"]
        selected=set(vertices) if at=="all" else set(at)
        if not selected<=vertices:
            raise ValueError("Reviewer selected points outside the sealed patch")
        votes.append(selected)
    accepted=set.intersection(*votes) if len(votes)>=2 else set()
    disagreed=set.union(*votes)-accepted if len(votes)>=2 else set()
    return sorted(accepted),sorted(disagreed),sorted(set.union(*votes) if votes else set())


def review_case(parent,out,sid,all_reviews):
    f=out/"privileged/evidence"/f"{sid}.npz"
    audit=sealed(f.with_suffix(".json"))
    check(f,audit["evidence_sha256"])
    with np.load(f,allow_pickle=False) as z:
        evidence=dict(z)
    low=(evidence["tier"]==1)&evidence["boundary"]
    audit["historical_view_threshold_only_failed"]=int((low&(evidence["historical_frame_count"]>0)&(
        evidence["historical_lane_count"]>0)).sum())
    audit["fewer_views_with_only_boundary_flagged_raw_support"]=int(((evidence["tier"]==1)&(
        evidence["historical_frame_count"]==0)).sum())
    edited={k:v.copy() for k,v in parent.items()}
    edited["v81_semantic"]=parent["semantic"].copy()
    edited["v81_side"]=parent["side"].copy()
    edited["v81_unresolved_reason"]=parent["unresolved_reason"].copy()
    added=np.zeros(len(parent["semantic"]),bool)
    disputed=added.copy()
    proposed=added.copy()
    ledger=[]; reconciled=[]
    panel_by_patch={}
    for p in sorted((out/"privileged/panels"/sid).glob("*.json")):
        m=sealed(p)
        if m["evidence_sha256"]!=audit["evidence_sha256"]:
            raise ValueError("Evidence changed after rendering")
        check(p.with_suffix(".png"),m["panel_sha256"])
        for key,value in m["patches"].items():
            if key in panel_by_patch:
                raise ValueError(f"Duplicate review evidence for {key}")
            panel_by_patch[key]=(p.with_suffix(".png"),value)
    for patch in audit["patches"]:
        key=patch["id"]
        reviews=all_reviews.get(key,{})
        if reviews and key not in panel_by_patch:
            raise ValueError(f"Missing sealed source panel: {key}")
        if key in panel_by_patch:
            p,sample=panel_by_patch[key]
            if sorted(sample["vertices"])!=sorted(patch["vertices"]):
                raise ValueError(f"Panel and patch index mismatch: {key}")
            image=str(p)
        else:
            image=None
        agreed,disagreement,voted=consensus(patch,reviews)
        reconciled.append({"patch":key,"review_only":patch["review_only"],"vertices":patch["vertices"],"part":patch["part"],
                           "side":patch["side"],"owner":patch["owner"],"reviewers":reviews,"agreed":agreed,
                           "disputed":disagreement,"panel":image,"independent":len(reviews)>=2,
                           "adjudication":"Keep the intersection of independent approvals. Preserve disagreements and isolated approvals."})
        if patch["review_only"]:
            continue
        proposed[np.asarray(voted,int)]=True
        disputed[np.asarray(disagreement,int)]=True
        at=np.asarray(agreed,int)
        owner,part,hand=[patch[k] for k in ("owner","part","side")]
        if (added[at].any() or np.any(evidence["tier"][at]<=0) or np.any(evidence["owner"][at]!=owner)
                or np.any(evidence["part"][at]!=part) or np.any(evidence["side"][at]!=hand)):
            raise ValueError(f"Review bypassed a candidate safeguard: {key}")
        if np.any((parent["semantic"][at]>=0)&(parent["semantic"][at]!=part)):
            raise ValueError(f"Review attempted an unsupported part correction: {key}")
        edited["semantic"][at]=part
        edited["side"][at]=hand
        edited["annotation_status"][at]=3
        edited["unresolved_reason"][at]=0
        edited["instance_identity_uncertain"][at]=False
        added[at]=True
        for i in at:
            ledger.append({"session":sid,"measured_vertex":int(i),"patch":key,"previous":[int(parent[k][i]) for k in
                          ("owner_level","semantic","side")],"revised":[owner,part,hand],"tier":int(evidence["tier"][i]),
                          "method":"independently reviewed measured patch","panel":image,"r2_index":int(evidence["r2_index"][i]),
                          "processed_source_ijk":evidence["source_voxel"][i],"qualified_frames":int(evidence["frame_count"][i]),
                          "qualified_lanes":int(evidence["lane_count"][i]),"reviewers":sorted(reviews),
                          "uncertainty":"provisional project annotation"})
    edited["v82_added"]=added
    edited["v82_disputed"]=disputed
    edited["v82_provisional_only"]=proposed&~added
    edited["v82_missing_reason"]=evidence["reason"]
    edited["v82_candidate_tier"]=evidence["tier"]
    lumbar=np.isin(edited["owner_level"],LUMBAR)
    archived_joint=lumbar&((parent["semantic"]==2)|(np.isin(parent["semantic"],[0,1])&np.isin(parent["side"],[0,1])))
    edited["v82_v81_joint"]=archived_joint
    edited["v82_combined_joint"]=archived_joint|added
    edited["v82_unresolved_joint"]=lumbar&~edited["v82_combined_joint"]
    if int(added.sum()) != len(ledger) or not np.array_equal(
        np.flatnonzero(added), np.sort([entry["measured_vertex"] for entry in ledger])
    ):
        raise ValueError(f"Change ledger mismatch for {sid}")
    return edited,ledger,reconciled,audit


def build(base, parent, out, dest, review_dir, include_calibration):
    manifest=sealed(parent/"dataset.json")
    cfg=read_json(PROTOCOL)
    eligible=set(cfg["fitting"]+(cfg["calibration"] if include_calibration else []))
    if set(manifest["nested_fitting"]["largest_verified_fitting"])!=set(cfg["fitting"]):
        raise ValueError("Unexpected fitting membership")
    source_cfg=read_json(Path("experiments/multi_anatomy/stage1_model_b_v8_1/protocol.json"))
    evaluation=read_json(V8)
    if include_calibration:
        freeze=read_json(out/"privileged/fitting_review_freeze.json")
        check(PROTOCOL,freeze["protocol_sha256"])
        for name,digest in freeze["independent_review_receipts_sha256"].items():
            check(review_dir/name,digest)
    all_reviews=decisions(review_dir)
    diagnostics={}; affinity={}; audits={}; ledger={}; review_log={}; boundaries={}
    dest.mkdir(parents=True)
    consumed=set()
    for sid,row in manifest["sessions"].items():
        actor=Path(row["actor"])
        check(actor/"A_fused.npz",row["cloud_sha256"])
        check(actor/"A_raw.npz",sealed(actor/"actor.json")["files"]["A_raw.npz"])
        for prefix in ("historical_reference","expanded_reference"):
            if prefix in row:
                check(Path(row[prefix]),row[prefix+"_sha256"])
        expected=Path(row["frozen_clusters"])
        check(expected,row["frozen_clusters_sha256"])
        with np.load(expected,allow_pickle=False) as z:
            indexed=z["vertex_index"]
            cloud=read_cloud(actor/"A_fused.npz")
            np.testing.assert_array_equal(z["xyz_mm"],cloud["xyz_mm"])
            np.testing.assert_array_equal(indexed,np.arange(row["measured_vertices"]))
            if sid not in eligible:
                continue
            prediction=z["semantic"]
        if row["role"] not in ("training","new_training","calibration"):
            raise ValueError(f"Unexpected annotation role: {sid}")
        with np.load(row["expanded_reference"],allow_pickle=False) as z:
            original=dict(z)
        np.testing.assert_array_equal(original["measured_index"],indexed)
        edited,ledger[sid],review_log[sid],audits[sid]=review_case(original,out,sid,all_reviews)
        if not all(q["independent"] for q in review_log[sid]):
            raise ValueError(f"Review is incomplete for {sid}")
        consumed.update(x["patch"] for x in review_log[sid])
        row["v81_reference"]=row["expanded_reference"]
        row["v81_reference_sha256"]=row["expanded_reference_sha256"]
        p=dest/"privileged/references"/f"{sid}.npz"
        row["expanded_reference"]=str(p)
        row["expanded_reference_sha256"]=emit(p,**edited)
        source=read_cloud(actor/"A_raw.npz")
        provenance={"map":original["raw_to_fused"],"frame":source["frame"],"lane":source["lane"]}
        ref_row=sealed(base/"dataset/privileged/references"/f"{sid}.json")
        groups=sealed(Path(ref_row["v8_actor"]))["arms"]
        diagnostics[sid]={"role":row["role"]}
        affinity[sid]={}
        xyz=cloud["xyz_mm"]
        for mode,z in (("historical",original),("expanded",edited)):
            record={**z,"xyz":xyz}
            truth,refs,unknown=references(record,provenance,evaluation)
            _,part,_,_,_,_=reference(record)
            known=part>=0
            confusion=np.bincount((part[known]*4+prediction[known]),minlength=20).reshape(5,4)
            scores={k:evaluate(groups[k],truth,refs,prediction,evaluation) for k in ("C0","C1")}
            diagnostics[sid][mode]={"coverage":counts(record),"semantic_reference_class_by_prediction":confusion,
                                    "scores":scores,"unknown":unknown}
            if sid not in cfg["fitting"]:
                continue
            patches,pairs,edges=supervised_pairs(xyz,truth,refs,groups["C0"],source_cfg)
            anatomy_row(affinity,sid,truth,refs,pairs,edges,mode)
            exact=historical_v8_pairs(xyz,truth,refs,groups["C0"])
            for part in PARTS:
                affinity[sid][mode][part]["original_v8_relationships"]=dict(Counter(
                    q["target"] for q in exact if q["part"]==part))
                groups_of_pairs={"actor-only":[],"reference-only":[],"mixed":[]}
                for pair in pairs:
                    if pair["part"]!=part:
                        continue
                    n_actor=sum(patches[i]["source"]=="frozen C0 component" for i in pair["patches"])
                    groups_of_pairs[("reference-only","mixed","actor-only")[n_actor]].append(pair["target"])
                affinity[sid][mode][part]["pairs_by_source"]={k:dict(Counter(v)) for k,v in groups_of_pairs.items()}
            adjacent=boundary_edges(xyz,z["semantic"],z["owner_level"],z["side"])
            boundaries.setdefault(sid,{})[mode]={PARTS[i]:{
                "edges":int(np.sum(adjacent[:,2]==i)),
                "owner_pairs":sorted({(int(s),min(int(a),int(b)),max(int(a),int(b))) for s,a,b
                                      in adjacent[adjacent[:,2]==i,3:]})} for i in range(3)}
            if mode=="expanded":
                fn=dest/"privileged/affinity"/f"{sid}.npz"
                displacement=xyz[edges[:,1]]-xyz[edges[:,0]]
                edge_tier=np.where(z["v82_added"],z["v82_candidate_tier"],0)[edges[:,:2]]
                sha=emit(fn,edges=edges,truth=truth,edge_delta_xyz_mm=displacement,
                         edge_length_mm=np.linalg.norm(displacement,axis=1),edge_endpoint_v82_tier=edge_tier,
                         adjacent_owner_edges=adjacent)
                for patch in patches:
                    ids=np.asarray(patch["vertices"],int)
                    patch["reviewed_v82_points"]=int(z["v82_added"][ids].sum())
                mixed=[(k,c["identities"]) for k,c in enumerate(scores["C0"]["clusters"]) if len(c["identities"])>1]
                receipt(fn.with_suffix(".json"),{"patches":patches,"pairs":pairs,"mixed_C0":mixed,
                        "reference_identities":[r["identity"] for r in refs],"npz_sha256":sha,
                        "source_reference_sha256":row["expanded_reference_sha256"],"edge_columns":
                        ["vertex_a","vertex_b","component","part","relation"]})
                receipt(p.with_name(f"{sid}_instances.json"),{"instances":refs,"qualified_membership":truth})
        diagnostics[sid]["newly_scoreable"]={}
        for arm in ("C0","C1"):
            old=diagnostics[sid]["historical"]["scores"][arm]["clusters"]
            new=diagnostics[sid]["expanded"]["scores"][arm]["clusters"]
            diagnostics[sid]["newly_scoreable"][arm]=sum(
                a["qualified"]<evaluation["minimum_reference_vertices"]<=b["qualified"] for a,b in zip(old,new))
        print(sid,len(ledger[sid]),len(review_log[sid]),flush=True)
    if set(all_reviews)-consumed:
        raise ValueError("Review references an out-of-scope patch")
    actor_manifest=parent/"actor_manifest.json"
    sealed(actor_manifest)
    (dest/"actor_manifest.json").write_bytes(actor_manifest.read_bytes())
    (dest/"actor_manifest.sha256").write_bytes(actor_manifest.with_suffix(".sha256").read_bytes())
    manifest.update(schema="stage1-model-b-v8-2",annotation_status={
        **manifest["annotation_status"],"3":"independently reviewed V8.2 provisional annotation"},
        parent_release_sha256=file_sha256(parent/"dataset.json"),v82_protocol_sha256=file_sha256(PROTOCOL),
        updated_reference_sessions=sorted(eligible),unchanged_actor_manifest_sha256=file_sha256(actor_manifest))
    summary={scope:{mode:merge_counts(diagnostics,roles,mode) for mode in ("historical","expanded")}
             for scope,roles in (("fitting",{"training","new_training"}),("calibration",{"calibration"}))}
    files=(("dataset.json",manifest),("missing_reference_audit.json",audits),("development_diagnostics.json",diagnostics),
           ("coverage_summary.json",summary),("privileged/annotation_change_ledger.json",ledger),
           ("privileged/review_adjudication.json",review_log),("privileged/affinity_statistics.json",affinity),
           ("privileged/adjacent_boundaries.json",boundaries),
           ("privileged/fitting_manifest.json",{"D6":cfg["fitting"][:6],"D8":cfg["fitting"],
             "allowed_affinity_sessions":cfg["fitting"],"references":{s:manifest["sessions"][s]["expanded_reference"] for s in cfg["fitting"]},
             "reference_sha256":{
             s:manifest["sessions"][s]["expanded_reference_sha256"] for s in cfg["fitting"]}}))
    for name,data in files:
        receipt(dest/name,data)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","parent","work","dest","reviews"):
        p.add_argument(k,type=Path)
    p.add_argument("--include-calibration",action="store_true")
    a=p.parse_args()
    build(a.base,a.parent,a.work,a.dest,a.reviews,a.include_calibration)
