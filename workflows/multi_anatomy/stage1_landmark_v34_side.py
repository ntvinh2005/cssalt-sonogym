"""Test transverse measured midline and bilateral witnesses on frozen E0 maps."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v29_evaluate import reference
from .stage1_landmark_v29_metrics import compare_fixed, fields, preservation
from .stage1_landmark_v31_evaluate import fixed_index
from .stage1_landmark_v34_repair import read_map
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz


def registered_witnesses(xyz, parts, echo, frames, cfg):
    """Use only echoes physically associated with measured anatomical regions."""
    if not len(echo):
        return np.empty((0,3)), []
    distance, index = cKDTree(xyz).query(echo)
    near = distance <= cfg["match_mm"]
    witnesses = []
    for frame in np.unique(frames[near]):
        select = near & (frames == frame)
        p, match = echo[select], index[select]
        midline = p[parts[match] == 2]
        if len(midline) < cfg["min_echoes"]:
            continue
        center = np.median(midline,axis=0)
        width = np.ptp(midline[:,1])
        if width > cfg["maximum_spread_mm"]:
            continue
        witnesses.append((center,"midline",int(frame)))
        for part in (0,1):
            v = p[parts[match] == part]
            left = v[v[:,1] < center[1]-cfg["bilateral_min_half_span_mm"]]
            right = v[v[:,1] > center[1]+cfg["bilateral_min_half_span_mm"]]
            if min(len(left),len(right)) < cfg["min_echoes"]:
                continue
            a,b = np.median(left,axis=0),np.median(right,axis=0)
            if abs(a[2]-b[2]) <= cfg["max_bilateral_depth_mm"] and abs(a[0]-b[0]) <= cfg["max_bilateral_axial_mm"]:
                midpoint = (a+b)/2
                if abs(midpoint[1]-center[1]) <= cfg["maximum_spread_mm"]:
                    witnesses.append((midpoint,"bilateral",int(frame)))
    return np.array([r[0] for r in witnesses]).reshape(-1,3), witnesses


def incumbent_witnesses(base, cfg):
    xyz, member, part = base["xyz_mm"], base["membership"], base["part"]
    mask = (part == 2) & (member >= 0)
    centers = [np.median(xyz[mask & (member == i)],axis=0) for i in np.unique(member[mask])
               if np.sum(mask & (member == i))>=cfg["min_echoes"]]
    if not centers:
        return np.empty((0,3))
    xyz_center = np.asarray(centers)
    s = np.argsort(xyz_center[:,0])
    groups = []
    for p in (0,1):
        id_l = np.unique(member[(member>=0)&(part==p)&(base["side"]==0)])
        id_r = np.unique(member[(member>=0)&(part==p)&(base["side"]==1)])
        left = [np.median(xyz[(member==i)&(part==p)],axis=0) for i in id_l]
        right = [np.median(xyz[(member==i)&(part==p)],axis=0) for i in id_r]
        for a in left:
            eligible = [b for b in right
                        if abs(a[0]-b[0])<=cfg["max_bilateral_axial_mm"]
                        and abs(a[2]-b[2])<=cfg["max_bilateral_depth_mm"]]
            if not eligible:
                continue
            b = min(eligible,key=lambda q:abs(q[0]-a[0])+abs(q[2]-a[2]))
            pair = (a+b)/2
            origin = np.interp(pair[0],xyz_center[s,0],xyz_center[s,1])
            if abs(pair[1]-origin)<=cfg["maximum_spread_mm"]:
                groups.append(pair)
    return np.asarray(centers+groups)


def side_proposal(base, legacy, witnesses, cfg, *, replace):
    output = base["side"].copy()
    if not len(witnesses):
        return output
    for i in np.flatnonzero(np.isin(base["part"],(0,1)) & (legacy<0)):
        x,y,_ = base["xyz_mm"][i]
        close = witnesses[abs(x-witnesses[:,0])<=cfg["support_mm"]]
        bins = np.unique(np.rint(close[:,0]/cfg["station_resolution_mm"]))
        if len(bins)<cfg["min_stations"]:
            continue
        ys = np.array([np.median(close[np.rint(close[:,0]/cfg["station_resolution_mm"])==o,1]) for o in bins])
        directions = np.sign(y-ys)
        if np.all(directions==directions[0]) and np.min(abs(y-ys))>=cfg["signed_margin_mm"]:
            new = int(directions[0] > 0)
            if output[i] < 0 or replace:
                output[i] = new
    return output


def actors(v32,v30,observed,out,cfg):
    records = {}
    for path in sorted(observed.glob("*/*_public_echoes.npz")):
        sid = path.parent.name
        records.setdefault(sid,{})[path.name.split("_")[0]] = path
    for sid,inputs in records.items():
        source, = (v32/"inventory").glob(f"*/{sid}/E0-S1.npz")
        base, card = read_map(source)
        old = v30/"actor/held/E0"/source.parents[1].name/f"{sid}.npz"
        old_card = sealed(old.with_suffix(".json"))
        check(old,old_card["arrays"])
        archive = npz(old)
        np.testing.assert_array_equal(archive["vertex_index"],base["vertex"])
        np.testing.assert_array_equal(archive["S1"],base["side"])
        np.testing.assert_array_equal(archive["original"][:,1],base["levels"][0])
        static = incumbent_witnesses(base,cfg)
        arms = {"E0-S1":base["side"],"incumbent_bilateral":side_proposal(base,archive["S0"],static,cfg,replace=True)}
        cues = {}
        for mode,p in inputs.items():
            info = sealed(p.with_suffix(".json"))
            check(p,info["arrays"])
            echoes = npz(p)
            names = ("same-plane","complementary") if mode=="direct" else ("robot-transverse",)
            for arm in names:
                take = echoes["arm"] == arm
                witnessed, trace = registered_witnesses(base["xyz_mm"],base["part"],echoes["xyz"][take],echoes["frame"][take],cfg)
                if arm=="robot-transverse":
                    arms["robot_fill"] = side_proposal(base,archive["S0"],witnessed,cfg,replace=False)
                arms[arm] = side_proposal(base,archive["S0"],witnessed,cfg,replace=True)
                cues[arm] = dict(public_echoes=info["arrays"], midline=sum(r[1]=="midline" for r in trace),
                                 bilateral=sum(r[1]=="bilateral" for r in trace),
                                 witnesses=[{"xyz":p,"type":kind,"frame":k} for p,kind,k in trace])
        dest = out/"actors"/f"{sid}.npz"
        h = emit(dest,**arms, xyz=base["xyz_mm"], level=base["levels"][0], part=base["part"], member=base["membership"])
        receipt(dest.with_suffix(".json"),dict(arrays=h, card=card["sha256"], baseline_geometry=old_card["arrays"],
                                    actor_inputs=cues, arms=list(arms)))
    receipt(out/"actor_seal.json",{sid:file_sha256(out/"actors"/f"{sid}.json") for sid in records})


def evaluate(out,v17):
    rows = []
    for sid, digest in sealed(out/"actor_seal.json").items():
        path = out/"actors"/f"{sid}.npz"
        check(path.with_suffix(".json"),digest)
        card=sealed(path.with_suffix(".json"))
        check(path,card["arrays"])
        z=npz(path)
        reference_data,_=reference(v17,sid)
        ix=fixed_index(z["xyz"],reference_data)
        scopes=reference_data["part"]<3
        seen,_,_,correct,_,old=compare_fixed(ix,fields(z["part"],z["level"],z["E0-S1"]),reference_data)
        ceiling=int((seen&correct[:,0]&correct[:,1]&scopes).sum())
        for arm in card["arms"]:
            _, truth, guessed, acc, _, good=compare_fixed(ix,fields(z["part"],z["level"],z[arm]),reference_data)
            change=preservation(good,old,seen,scopes)
            rows.append(dict(case=sid,arm=arm,matched=int((seen&scopes).sum()),
                             correct=int((good&scopes).sum()),full=int(good.sum()), denom=int(scopes.sum()),
                             side=int((scopes&acc[:,2]).sum()),side_resolved=int((seen&scopes&(guessed[:,2]>=0)).sum()),
                             side_reversed=int((seen&scopes&~acc[:,2]&np.isin(truth[:,2],(0,1))&np.isin(guessed[:,2],(0,1))).sum()),
                             perfect_side=ceiling, gained=change["lumbar"]["gained"],damaged=change["lumbar"]["damaged"],
                             full_gained=change["full"]["gained"],full_damaged=change["full"]["damaged"],
                             changed_vertices=int((z[arm]!=z["E0-S1"]).sum())))
    write_csv(out/"side_pilot.csv",rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("v32","v30","observations","out","v17","protocol"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    actors(args.v32,args.v30,args.observations,args.out,json.loads(args.protocol.read_text())["side"])
    evaluate(args.out,args.v17)


if __name__=="__main__":
    main()
