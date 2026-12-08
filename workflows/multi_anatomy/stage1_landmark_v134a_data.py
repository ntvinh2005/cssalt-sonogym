"""Verify frozen evidence and estimate local spacing on D16 only."""

import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v13_data import reference_data
from .stage1_landmark_v131_evaluate import reference_domains
from .stage1_landmark_v131_run import case_context, original_case
from .stage1_landmark_v132_data import scenes
from .stage1_landmark_v132_evaluate import _qualified_owners
from .stage1_landmark_v132_rules import TRACKS, descriptors
from .stage1_landmark_v132_run import parameters

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v13_4a/protocol.json")


def parent(root):
    return root/"stage1-model-b-v13-3-20261207"


def verify(root,out):
    v133=parent(root)
    source=sealed(v133/"source_manifest.json")
    roles=source["roles"]
    if tuple(len(roles[k]) for k in ("fitting","calibration","retrospective"))!=(16,4,12):
        raise ValueError("Unexpected V13.4-A cohort")
    if roles["calibration"]!=["s0885","s0915","s0928","s1206"]:
        raise ValueError("Calibration IDs differ from the approved controls")
    for path,sha in source["sha256"].items():
        check(Path(path),sha)
    files=[v133/f"{key}.json" for key in ("source_manifest","priors","relation_discrimination",
            "selection","actor_freeze","failure_cases","calibration","retrospective")]
    for path in files:
        check(path,path.with_suffix(".sha256").read_text().split()[0])
    stamp=sealed(v133/"actor_freeze.json")
    check(v133/"selection.json",stamp["selection_sha256"])
    if set(stamp["actors"])!=set(roles["calibration"]+roles["retrospective"]):
        raise ValueError("V13.3 actor IDs do not match V13.4-A")
    for sid,sha in stamp["actors"].items():
        check(v133/"actor"/f"{sid}.json",sha)
    for role in ("calibration","retrospective"):
        name=f"observability_{role}.json"
        sealed(v133/name)
        copyfile(v133/name,out/name)
        copyfile((v133/name).with_suffix(".sha256"),(out/name).with_suffix(".sha256"))
    priors=sealed(v133/"priors.json")
    if set(priors["fitting_anatomies"])!=set(roles["fitting"]):
        raise ValueError("V13.3 priors contain another fitting cohort")
    receipt(out/"source_manifest.json",{"roles":roles,
        "sha256":{str(path):file_sha256(path) for path in files},
        "geometry":"Inherited exact measured XYZ, vertex index, semantic and frozen prediction SHA checks.",
        "fitting_representation":"J0. Transfer to R2 because its fitting memberships were unavailable.",
        "authorization":"V13.4-A only. No fitting, calibration or evaluation on D12-Graph or unused cases."})
    print("Verified V12–V13.3 authorized source and prediction lineage",flush=True)


def measured_scenes(root,out,role):
    allowed=set(sealed(out/"source_manifest.json")["roles"][role])
    observed=set()
    for item in scenes(root,role):
        if item[0] not in allowed or item[0] in observed:
            raise ValueError("Unexpected anatomy in measured input")
        observed.add(item[0])
        yield item
    if observed!=allowed:
        raise ValueError("Unexpected missing V13.4-A anatomy")


def per_track(rows,actor,ref):
    owner=_qualified_owners(actor,ref,reference_domains(ref)["target_semantic"])
    result={}
    for name in TRACKS:
        centers={}
        for r in rows:
            if r["track"]==name and r["id"] in owner and r["point_count"]>=12:
                centers.setdefault(owner[r["id"]],[]).append(r["s_common"])
        representatives={k:float(np.median(v)) for k,v in centers.items()}
        result[name]=[representatives[i-1]-representatives[i] for i in range(2,6)
                      if i in representatives and i-1 in representatives
                      and 10.<representatives[i-1]-representatives[i]<60.]
    return result


def fit(root,out):
    old,original,fit,_=parameters(root)
    prior=fit["prior"]
    cases={}
    for item in measured_scenes(root,out,"fitting"):
        sid=item[0]
        actor=item[3]["J0"]
        x,visits=case_context(item,original)
        _,_,rows,_=original_case(x,visits,actor,original,prior,fit["old_margin"])
        ref=reference_data(item[-1])
        cases[sid]=per_track(descriptors(rows,prior,old),actor,ref)
        print("Fitting measured track spacings",sid,flush=True)
    tracks={}
    for name in TRACKS:
        means={sid:float(np.median(x[name])) for sid,x in cases.items() if x[name]}
        values=np.asarray(list(means.values()))
        center=float(np.median(values)) if len(values)>=4 else prior["spacing"]
        mad=float(1.4826*np.median(abs(values-center))) if len(values)>=4 else 0.
        tracks[name]={"median_mm":center,"scale_mm":max(.17*prior["spacing"],mad),
                      "anatomies":len(means),"adjacent_pairs":sum(len(r[name]) for r in cases.values()),
                      "leave_one_out_median_mm":{sid:float(np.median([v for k,v in means.items() if k!=sid]))
                                                for sid in means if len(means)>1}}
    receipt(out/"fitting_statistics.json",{"fitting_anatomies":list(cases),
        "track_spacing":tracks,"role":"D16 fitting only","membership":"J0",
        "reference_spacing_mm":cases,"source_manifest_sha256":file_sha256(out/"source_manifest.json")})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    verify(args.root,args.out)
    fit(args.root,args.out)
