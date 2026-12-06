"""Audit nearby verified part boundaries independently of actor components."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v8_evaluation import PARTS
from .stage1_landmark_v81_data import emit, receipt


def boundary_edges(xyz, semantic, owner, side):
    groups = []
    for part in range(len(PARTS)):
        hands = (0, 1) if part < 2 else (2,)
        for hand in hands:
            at = np.flatnonzero((semantic == part) & (side == hand) & (owner >= 27) & (owner <= 31))
            local = cKDTree(xyz[at]).query_pairs(4., output_type="ndarray")
            edges = at[local]
            levels = owner[edges]
            keep = np.abs(levels[:,0]-levels[:,1]) == 1
            groups.append(np.column_stack((edges[keep],np.full(keep.sum(),part),np.full(keep.sum(),hand),levels[keep])))
    return np.concatenate(groups).astype(np.int32)


def audit(release, output):
    sessions = sealed(release/"dataset.json")["sessions"]
    rows = {}
    for sid,r in sessions.items():
        if r["role"] not in ("training","new_training"):
            continue
        path=Path(r["expanded_reference"])
        check(path,r["expanded_reference_sha256"])
        with np.load(path,allow_pickle=False) as labels, np.load(Path(r["actor"])/"A_fused.npz",allow_pickle=False) as actor:
            old,new=(boundary_edges(actor["xyz_mm"],labels[key],labels["owner_level"],labels[side])
                     for key,side in (("historical_semantic","historical_side"),("semantic","side")))
        same_actor = release/"privileged/affinity"/f"{sid}.npz"
        with np.load(same_actor,allow_pickle=False) as z:
            linked={tuple(sorted(pair)) for pair in z["edges"][z["edges"][:,4]==0,:2].tolist()}
        outside=np.array([tuple(pair) not in linked for pair in new[:,:2].tolist()],bool)
        p=output/f"{sid}.npz"
        sha=emit(p,edges=new,outside_C0_component=outside)
        rows[sid]={"edges_sha256":sha,"source_reference_sha256":r["expanded_reference_sha256"]}
        for i,part in enumerate(PARTS):
            keys=[sorted(set((int(h),min(int(a),int(b)),max(int(a),int(b))) for h,a,b in z[z[:,2]==i,3:]))
                  for z in (old,new)]
            rows[sid][part]={"historical_independent_boundaries":keys[0],"expanded_independent_boundaries":keys[1],
                             "additional_independent_boundaries":sorted(set(keys[1])-set(keys[0])),
                             "expanded_edges":int((new[:,2]==i).sum()),
                             "expanded_edges_outside_common_C0_component":int(((new[:,2]==i)&outside).sum())}
    receipt(output/"adjacent_part_boundaries.json",{
        "radius_mm":4.,"reference_membership":"Same part and side with adjacent qualified lumbar owners",
        "edge_columns":["vertex_a","vertex_b","part","side","level_a","level_b"],
        "source_dataset_sha256":file_sha256(release/"dataset.json"),"sessions":rows})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("release",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    audit(a.release,a.output)
