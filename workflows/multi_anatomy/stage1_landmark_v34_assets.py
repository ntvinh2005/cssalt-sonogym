"""Prepare a bounded new fitting-asset batch and audit unresolved old ownership."""

import argparse
import csv
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from run_stage1_confirmation import file_sha256
from .source import members,stage_case
from .stage1_landmark_v5_data import transfer, reject_conflicting_voxels
from .stage1_landmark_v6_data import V5CFG,check,sealed
from .stage1_landmark_v17_data import V3,measured
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v33_selector import candidates
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v101_acquisition import prepare
from .stage1_model_a_v2_evaluate import Geometry

V10 = "stage1-model-b-v10-1-20261207"


def prepare_assets(root,v33,out):
    previous = root/V10
    source = sealed(previous/"source.json")
    baseline = sealed(previous/"partitions.json")
    screened = {r["case_id"]:r for r in sealed(previous/"screening.json")["cases"]}
    with (v33/"dataset/asset_inventory.csv").open() as stream:
        listed = list(csv.DictReader(stream))
    allowed = sorted(r["case"] for r in listed if r["unused_screened_candidate"]=="True")
    selected = allowed[:2]
    original = set(baseline["fitting"]+baseline["calibration"]+baseline["held"])
    reserved = set(baseline["reserved_metadata_only"])
    if len(selected)!=2 or set(selected)&(original|reserved) or any(
            screened[s]["reasons"] or not screened[s]["content_screened"] for s in selected):
        raise ValueError("New fitting assets differ from the unused, content-screened source pool")
    if source["license"]!="CC BY 4.0" or Path(source["archive"]).stat().st_size!=source["bytes"]:
        raise ValueError("Existing authorized source does not match the audited release")
    part=out/"fit_asset_partition.json"
    receipt(part,dict(fitting=selected,calibration=[],held=[],D8=baseline["D8"],historical=baseline["historical"],
                      reserved_metadata_only=sorted(reserved),source_hash=file_sha256(previous/"source.json"),
                      purpose="Two previously unused source anatomies assigned exclusively to fitting preparation."))
    rows=[]
    with ZipFile(source["archive"]) as archive:
        lookup,_=members(archive)
        for case in selected:
            row=screened[case]
            dest=out/"native"/case
            stage_case(archive,lookup[case],dest,row["ct_sha256"])
            receipt(dest/"provenance.json",dict(**source,case_id=case,ct_sha256=row["ct_sha256"],
                        files_sha256={f.relative_to(dest).as_posix():file_sha256(f) for f in sorted(dest.rglob("*.nii.gz"))},
                        partition_sha256=file_sha256(part)))
            paths=out/"cases"/case
            summary=prepare(paths,dest,part,case)
            rows.append(dict(case=case,source_sha256=row["ct_sha256"],prepared=True,used_in_training=False,
                             prepared_geometry=summary["processed_shape"],planned_samples=summary["planned_samples"],
                             usable_static=summary["static_admissible_samples"],
                             subregion_qualification="CT crop prepared; measured echo and TP/SAP/SP ownership not qualified.",
                             preparation_sha256=file_sha256(paths/"preparation.json"),
                             seconds=summary["preparation_seconds"]))
    write_csv(out/"prepared_assets.csv",rows)
    receipt(out/"assets.json",dict(screened_unused=allowed,prepared=selected,source_record=source["record"],
                                   reserved_content_opened=False,cases=rows))


def unknown_audit(root,v33,out,acquisition):
    fit=sealed(v33/"nested/plan.json")
    routing=candidates(v33/"nested",fit)
    data=sealed(root/V3/"dataset.json")
    names=[c["case"] for c in sealed(acquisition/"capture_plan.json")["entries"]]
    rng=np.random.default_rng(3401)
    states={0:"no_same_ray_in_transfer_window",1:"no_same_ray_and_far_from_surface",
            2:"same_ray_without_qualified_visible_owner",3:"subregion_boundary",
            4:"conflicting_raw_ownership_within_voxel",5:"ray_owner_valid_but_structure_unresolved"}
    observations=[]
    for case in names:
        if case not in fit["roles"]["fit"]:
            raise ValueError("Ownership audit outside fitting")
        card,actor,stamp,route=routing[case]
        cluster_dir=v33/"nested"/route/"reconstruction/A2"/case
        raw,fused,mapping=measured(cluster_dir)
        rays=root/V3/"supervision"/case/"rays.npz"
        source=data["cases"][case]
        check(rays,source["files"]["rays.npz"])
        geometry=Geometry(root,case,source,npz(rays))
        ref,_=geometry.native(raw,fused,{"raw_to_fused":mapping})
        props=(geometry.r2,geometry.proposal,geometry.valid,geometry.boundary,geometry.owners,geometry.tree,V5CFG)
        raw_result,fused_result=(transfer(z,*props) for z in (raw,fused))
        reject_conflicting_voxels(raw,fused,raw_result,fused_result,1.5)
        p=actor["probability"]
        alt=np.argsort(-p,axis=1,kind="stable")[:,:2]
        strata={"lumbar-sacrum":p[:,3]>=.90,
                "TP-SAP":(alt<2).all(1)&(abs(p[:,0]-p[:,1])<=.18)}
        for name,stratum in strata.items():
            eligible=np.flatnonzero(stratum&(ref["part"]<0))
            selected=rng.choice(eligible,size=min(len(eligible),12),replace=False)
            for vertex in selected:
                status=int(fused_result["quality"][vertex])
                observations.append(dict(case=case,route=route,stratum=name,population=len(eligible),
                          vertex=int(vertex),audit_status=states[status],transfer_status=status,
                          surface_distance_mm=float(fused_result["surface_distance_mm"][vertex]),actor=stamp))
        print(case,"ownership audit",len(observations),flush=True)
    write_csv(out/"unresolved_ownership_audit.csv",observations)
    receipt(out/"ownership_audit.json",dict(rows=len(observations),scope="Fitting only; owner transfer diagnosis",
                sample_seed=3401, stratum_limit_per_anatomy=12,
                labels_changed=0, cases=names))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","v33","out","acquisition"):
        parser.add_argument(name,type=Path)
    p=parser.parse_args()
    p.out.mkdir(parents=True,exist_ok=True)
    prepare_assets(p.root,p.v33,p.out)
    unknown_audit(p.root,p.v33,p.out,p.acquisition)


if __name__=="__main__":
    main()
