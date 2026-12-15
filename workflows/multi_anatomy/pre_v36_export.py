"""Publish compact documentation from an existing sealed Pre-V36 audit."""

from collections import defaultdict
import argparse
import csv
from pathlib import Path
from shutil import copy2


def export(root, docs):
    docs.mkdir(parents=True, exist_ok=True)
    def artifact(name):
        return next(p/name for p in (root/"surfaces",root/"frozen",root) if (p/name).is_file())

    def read(name):
        with artifact(f"{name}.csv").open() as f:
            return list(csv.DictReader(f))
    def write(name,data):
        assert data,name
        p=docs/f"PRE_V36_{name}.csv"
        with p.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)),lineterminator="\n")
            w.writeheader()
            w.writerows(data)
    def group(rows,keys):
        result=defaultdict(list)
        for row in rows:
            result[tuple(row[k] for k in keys)].append(row)
        return [(dict(zip(keys,group,strict=True)),v) for group,v in sorted(result.items())]

    for name in ("CANDIDATE_HEADROOM","SURFACE_WITNESSES","EVIDENCE_SIGNATURES","EVIDENCE_CAPACITY","PRESERVATION_BY_EVIDENCE",
                 "MARGINAL_UTILITY","PROSPECTIVE_OBSERVATION","FROZEN_MAP_RESULTS","DECODER_FAILURES","PRIOR_SHIFT","C1_FROZEN_REFERENCE"):
        copy2(artifact(f"{name}.csv"),docs/f"PRE_V36_{name}.csv")

    rows=[]
    for ids,data in group(read("CANDIDATE_DISAGREEMENTS"),("case","category")):
        vals={k:max(int(r[k]) for r in data) for k in ("affected_bins","representation_bins","part_disagreement",
            "side_disagreement","instance_disagreement","lumbar_support_disagreement","filled","dropped","gains","damage")}
        rows.append(dict(**ids,identities=len(data),**{"max_"+k:v for k,v in vals.items()}))
    write("CANDIDATE_DISAGREEMENTS",rows)

    rows=[]
    for ids,data in group(read("FROZEN_CALIBRATION"),("role","domain","model","calibration","kind","label","cut")):
        vals={k:sum(float(r.get(k) or 0) for r in data) for k in ("count","true","positives","probability_sum")}
        rows.append(dict(**ids,anatomies=len(data),**vals,
                         precision=vals["true"]/vals["count"] if vals["count"] else None,
                         recall=vals["true"]/vals["positives"] if vals["positives"] else None))
    write("FROZEN_CALIBRATION",rows)

    rows=[]
    for ids,data in group(read("PHYSICAL_OPERATING_POINTS"),("role","domain","method")):
        keys=["true_gap_frames","false_gap_frames","unadjudicated_gap_frames","qualified_gap_frames",
              "ordinals_correct","ordinals_assigned","duplicates","merged","spurious","unadjudicated_tracks","missed",
              "outliers","observed_physical","detected_physical","retained_physical","lost_physical","correct_physical",
              "assigned_physical","adjudicated_wrong_ordinal","confirmed_tracks","adjudicated_tracks"]
        vals={k:sum(int(r.get(k) or 0) for r in data) for k in keys}
        flags={k:sum(r.get(k)=="True" for r in data) for k in ("exact","eligible_complete","partial_exact","anchor",
                                                             "over_five_supported","over_five_proposed","local")}
        tp,fp=vals["true_gap_frames"],vals["false_gap_frames"]
        rows.append(dict(**ids,assigned_sequences=len(data),measured_sequences=sum(r["status"]=="measured" for r in data),
            **vals,**flags,precision=tp/(tp+fp) if tp+fp else None,
            recall=tp/vals["qualified_gap_frames"] if vals["qualified_gap_frames"] else None,
            physical_coverage=vals["retained_physical"]/vals["observed_physical"] if vals["observed_physical"] else None,
            track_precision=vals["confirmed_tracks"]/vals["adjudicated_tracks"] if vals["adjudicated_tracks"] else None))
    write("PHYSICAL_OPERATING_POINTS",rows)
    for img in ("validation_precision_recall","validation_gap_reliability","validation_track_tradeoff"):
        copy2(artifact(f"{img}.png"),docs/f"PRE_V36_{img}.png")

    rows=[]
    for ids,data in group(read("FROZEN_MAP_RESULTS"),("role","domain","method","emission")):
        vals={k:sum(int(r[k]) for r in data) for k in ("claims","level","lumbar","full","denominator","full_den",
                 "lumbar_gained","lumbar_damaged","lumbar_preserved","full_gained","full_damaged","full_preserved","changed_vertices")}
        rows.append(dict(**ids,assigned_anatomies=len(data),**vals))
    write("FROZEN_MAP_SUMMARY",rows)

if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("root", type=Path)
    args.add_argument("docs", type=Path)
    paths = args.parse_args()
    export(paths.root, paths.docs)
