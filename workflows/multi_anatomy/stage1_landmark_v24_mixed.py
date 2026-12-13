"""Evaluator-only local embedding contrasts within every cross-level cluster."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v24 import lock
from .stage1_landmark_v24_metrics import auc
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz


def local_separation(xyz,embedding,labels,seed=61):
    """Balanced within-level distances and closest cross-level pairs."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(labels==q) for q in np.unique(labels)]
    positives,negatives = [],[]
    for points in groups:
        if len(points)<2:
            continue
        a,b = rng.choice(points,(2,48),replace=True)
        positives.extend(zip(a[a!=b],b[a!=b],strict=True))
    for a,b in combinations(groups,2):
        gap, nearest = cKDTree(xyz[b]).query(xyz[a])
        take = np.argsort(gap,kind="stable")[:16]
        negatives.extend(zip(a[take],b[nearest[take]],strict=True))
    def score(points):
        a,b = np.asarray(points,dtype=int).reshape(-1,2).T
        e = np.linalg.norm(embedding[a]-embedding[b],axis=1)
        x = np.linalg.norm(xyz[a]-xyz[b],axis=1)
        return e,x,np.hypot(e,x/8.)
    pos,neg = score(positives),score(negatives)
    return {"positive_pairs":len(positives),"negative_pairs":len(negatives),**{f"auc_{k}":auc(a,b)
            for k,a,b in zip(("embedding","geometry","joint"),pos,neg,strict=True)}}


def run(out):
    lock(out)
    rows = []
    for p in sorted((out/"evaluator").glob("s*.json")):
        record = sealed(p)
        arrays = p.with_suffix(".npz")
        check(arrays,record["arrays_sha256"])
        data = npz(arrays)
        for rep,details in record["reps"].items():
            prediction = Path(details["folder"])/"prediction.npz"
            check(prediction,details["prediction_sha256"])
            pred = npz(prediction)
            use = data[f"{rep}_qualified"]
            m = pred["membership"]
            for cluster in details["native"]["clusters"]:
                if not cluster["loss"]:
                    continue
                ids = use&(m==cluster["cluster"])
                local = local_separation(pred["xyz_mm"][ids],pred["embedding"][ids],data[f"{rep}_owner"][ids])
                evidence = []
                if cluster["spatial_opportunity"]:
                    evidence.append("disconnected measured capacity")
                if cluster["basin_opportunity"]:
                    evidence.append("separate pre-refinement basins")
                if local["auc_embedding"] is not None and local["auc_embedding"]>=.8:
                    evidence.append("high local embedding discrimination")
                if local["auc_embedding"] is None:
                    evidence.append("insufficient within-level comparisons")
                if not evidence:
                    evidence.append("no separation shown by the tested contrasts")
                rows.append({"sid":record["sid"],"cohort":record["cohort"],"representation":rep,**cluster,**local,
                             "diagnostic_evidence":evidence})
    if len({p.stem for p in (out/"evaluator").glob("s*.json")})!=44:
        raise ValueError("Incomplete mixed-cluster diagnostic")
    target = out/"results"
    target.mkdir(exist_ok=True)
    write_csv(target/"mixed_local.csv",rows)
    receipt(target/"mixed_local.json",{"clusters":rows})
    print("Evaluated",len(rows),"mixed clusters with frozen measured data",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    run(p.parse_args().out)
