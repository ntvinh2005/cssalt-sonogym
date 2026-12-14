"""Fit compact anatomical slot statistics on qualified ultrasound-supported surfaces."""

from collections import defaultdict

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v13_rules import PROTOCOL as V13
from .stage1_landmark_v131_run import qualified_anchor
from .stage1_landmark_v17_data import measured, paths
from .stage1_landmark_v6_data import sealed
from .stage1_landmark_v26 import targets
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v29_geometry import AXIS, fit_frame

TRACKS = ((0,0),(0,1),(1,0),(1,1),(2,2))


def robust(rows, floor):
    v = np.asarray(rows)
    m = np.median(v,axis=0)
    return m, np.maximum(floor,1.4826*np.median(abs(v-m),axis=0))


def morphology(x):
    extent = np.quantile(x,.95,axis=0)-np.quantile(x,.05,axis=0)
    _, _, vh = np.linalg.svd(x-np.median(x,axis=0),full_matrices=False)
    return extent, abs(vh[0])


def collect(root, v17, plan, fold, sid, cfg):
    cloud = paths(root,v17,fold,sid,"D1")
    target,t = targets(v17,fold,sid,"D1",cloud)
    raw,fused,mapping = measured(cloud)
    xyz = fused["xyz_mm"]
    np.testing.assert_array_equal(target["vertex_index"], np.arange(len(xyz)))
    owner,part,side = (target[k] for k in ("owner","part","side"))
    rows = {}
    for level in range(1,6):
        for family,(p,s) in enumerate(TRACKS):
            ix = np.flatnonzero((owner==level)&(part==p)&((side==s)|(p==2)))
            if len(ix) >= cfg["prior"]["minimum_measured_points"]:
                rows[level,family] = {"vertices":ix,"part":p,"point_count":len(ix),
                                      "confidence":[1.]*3,"lanes":np.unique(raw["lane"][np.isin(mapping,ix)])}
    anchor = qualified_anchor(xyz*AXIS, {"sacrum":part==3}, read_json(V13))
    frame = fit_frame(xyz,list(rows.values()),[anchor],cfg["frame"])
    local,_ = frame.project(xyz)
    shape = {}
    for key,r in rows.items():
        x = local[r["vertices"]]
        shape[key] = (np.median(x,axis=0),*morphology(x))
    stamp = cloud/"inference.json"
    return shape,anchor,{"sid":sid,"target_sha256":t["sha256"],"cloud":str(cloud),
                        "cloud_sha256":t["cloud_receipt"],"inference_sha256":file_sha256(stamp),
                        "A2":sealed(stamp)["checkpoint"]}


def fit(root, out, v17, plan, fold, cfg):
    split = plan["splits"][fold]
    fit_ids = set(split["fit"])
    if fit_ids & set(split["held"]+split["inner"]) or len(fit_ids)!=(28 if fold=="final" else 17):
        raise ValueError("Invalid prior fitting partition")
    samples, records = {}, []
    for sid in sorted(fit_ids):
        shape,anchor,record = collect(root,v17,plan,fold,sid,cfg)
        dependencies = plan["model_a"][fold]["dependencies"]
        if fold!="final" and (record["A2"]!=plan["model_a"][fold]["checkpoint"] or
                              set(dependencies)&set(split["held"])):
            raise ValueError("Measured fitting view has incompatible A2 lineage")
        samples[sid] = shape,anchor
        records.append(record)
    floor = np.asarray(cfg["prior"]["scale_floor_mm"])
    offset = defaultdict(list)
    pair = defaultdict(list)
    for shape,_ in samples.values():
        local = defaultdict(list)
        mid = defaultdict(list)
        for l in range(1,6):
            if (l,4) not in shape:
                continue
            sp = shape[l,4][0]
            for j in range(5):
                if (l,j) in shape:
                    local[j].append(shape[l,j][0] - sp)
            for p in (0,1):
                if (l,2*p) in shape and (l,2*p+1) in shape:
                    m = (shape[l,2*p][0]+shape[l,2*p+1][0])/2 - sp
                    mid[p].append(m[[0,2]])
        for k,ls in local.items():
            offset[k].append(np.median(ls,axis=0))
        for p,ls in mid.items():
            pair[p].append(np.median(ls,axis=0))
    if set(offset)!=set(range(5)):
        raise ValueError("Missing anatomy-supported family centroid prior")
    defaults = {j:robust(rows,floor) for j,rows in offset.items()}
    gaps, boundaries = [], []
    observations = defaultdict(list)
    sacrum_count = 0
    for shape,anchor in samples.values():
        anchors = {}
        for l in range(1,6):
            if (l,4) in shape:
                anchors[l] = shape[l,4][0]
            else:
                centers = [shape[l,j][0]-defaults[j][0] for j in range(4) if (l,j) in shape]
                if len(centers)>=2:
                    anchors[l] = np.median(centers,axis=0)
        distance = [(anchors[l][0]-anchors[l+1][0]) for l in range(1,5)
                    if l in anchors and l+1 in anchors]
        if distance:
            gaps.append(np.median(distance))
        if 5 in anchors and anchor["valid"]:
            boundaries.append(anchors[5][0]-anchor["s"])
            sacrum_count += 1
        for (l,j),(center,extent,orientation) in shape.items():
            if l in anchors:
                displacement = center-anchors[l]
                # Frame lateral displacement is per level, with the SP as the origin.
                observations[l,j].append((displacement,extent,orientation,anchors[l][2]))
    if min(len(gaps),len(boundaries)) < cfg["prior"]["minimum_slot_anatomies"]:
        raise ValueError("Insufficient anatomical spacing or observed Sacrum support")
    slots = []
    for l in range(1,6):
        for j,(p,s) in enumerate(TRACKS):
            rows = observations[l,j]
            n = len(rows)
            if n>=cfg["prior"]["minimum_slot_anatomies"]:
                residuals,scales,orientations,depth = zip(*rows,strict=True)
                med,spread = robust(residuals,floor)
                centroid = .65*med+.35*defaults[j][0]
                scale = np.maximum(spread,defaults[j][1])
                extent = np.median(scales,axis=0)
                direction = np.median(orientations,axis=0)
                depth = float(np.median(depth))
            else:
                centroid,scale = defaults[j]
                extent,direction,depth = None,None,0.
            if j==4:
                centroid = np.array([0.,0.,centroid[2]])
            slots.append({"part":p,"side":s,"level":l,"centroid":centroid,"scale":scale,
                          "extent":extent,"orientation_abs":direction,"sp_depth":depth,"anatomies":n})
    spacing, sigma = robust(gaps, 3.)
    gap, gap_sd = robust(boundaries,5.)
    if not 15 < spacing < 65:
        raise ValueError("Anatomical cranial distance or units are inconsistent")
    output = {"stage":fold,"slots":slots,"spacing_mm":float(spacing),"spacing_mad_mm":float(sigma),
              "sacrum_gap_mm":float(gap),"sacrum_gap_mad_mm":float(gap_sd),
              "bilateral_center_offsets":{str(k):np.median(x,axis=0) for k,x in pair.items()},
              "sacrum_measured_anatomies":sacrum_count,"fitting":records,
              "inner":split["inner"],"held":split["held"],
              "method_lock":file_sha256(out/"method_lock.json"),"v17_plan":file_sha256(v17/"plan.json"),
              "upstream_v27":file_sha256(out.parent/"sonogym-v27"/"lineage.json")}
    receipt(out/"priors"/f"{fold}.json",output)
    print(fold,len(samples),"partial-surface prior",float(spacing),float(gap),flush=True)
