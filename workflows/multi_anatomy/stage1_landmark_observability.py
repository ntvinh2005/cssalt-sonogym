"""Review landmark proposals in native CT and score observed raster support."""

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion, label
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json, read_jsonl, validate_seal, write_json, write_seal

from .stage1_landmark_ct import PROTOCOL, cases, source_paths
from .stage1_multilane_clouds import read_cloud

LEVEL_CODES = {"L3": 29, "L4": 28, "L5": 27}
SEMANTIC = {"SP": 4, "TP": 5, "SAP": 6}
COLORS = {"SP": "#8b58c4", "TP": "#06a785", "SAP": "#e17837"}


def medoid(points):
    return points[np.argmin(np.linalg.norm(points-np.median(points, axis=0), axis=1))]


def surface(mask):
    return mask & ~binary_erosion(mask)


def component(mask):
    components, n = label(mask)
    if n < 1:
        return mask
    counts = np.bincount(components.ravel())
    return components == np.argmax(counts[1:])+1


def proposal(points, score, width, minimum=3):
    if len(points) < minimum:
        return None
    cap = points[score >= score.max()-width]
    if len(cap) < minimum:
        return None
    return medoid(cap)


def semantic_pass(semantic, ras, indices, mid_x, cfg):
    result = {}
    for suffix in cfg["landmark_suffixes"]:
        part = suffix.split("_")[0]
        rows = semantic[tuple(indices.T)] == SEMANTIC[part]
        if part != "SP":
            rows &= (ras[:,0] > mid_x) == suffix.endswith("_R")
        picked = ras[rows]
        if part == "SP":
            s = -picked[:,1]
        elif part == "TP":
            s = picked[:,0] * (1 if suffix.endswith("_R") else -1)
        else:
            s = picked[:,2]-.6*picked[:,1]
        result[suffix] = proposal(picked,s,cfg["cap_band_mm"])
    return result


def geometric_pass(ras, upper_ras, mid_x, cfg):
    lower, upper = ras.min(0), ras.max(0)
    width = upper[0]-lower[0]
    depth = upper[1]-lower[1]
    z_mid = (lower[2]+upper[2])*.5
    result = {}
    for suffix in cfg["landmark_suffixes"]:
        part = suffix.split("_")[0]
        side = 1 if suffix.endswith("_R") else -1
        lateral = side*(ras[:,0]-mid_x)
        posterior = ras[:,1] <= lower[1]+.64*depth
        if part == "SP":
            selected = ras[posterior & (abs(ras[:,0]-mid_x) <= .17*width)]
            score = -selected[:,1]
        elif part == "TP":
            selected = ras[posterior & (lateral >= .26*width)]
            score = side*selected[:,0]
        else:
            selected = ras[posterior & (lateral >= .10*width) & (lateral <= .37*width) & (ras[:,2] >= z_mid)]
            if not len(upper_ras) or not len(selected):
                result[suffix] = None
                continue
            gap = cKDTree(upper_ras).query(selected)[0]
            selected = selected[gap <= min(gap.min()+2.0,5.0)]
            score = selected[:,2]-.6*selected[:,1]
        result[suffix] = proposal(selected,score,cfg["cap_band_mm"])
    return result


def data_for_case(runtime, dataset, study, case, inputs):
    ct_path, masks, processed = source_paths(runtime,dataset,case)
    ct_orig = nib.load(ct_path)
    if file_sha256(ct_path) != inputs["sha256"]:
        raise ValueError("CT source changed after freezing")
    ct = ct_orig if case == "s0010" else nib.load(study / "ct_inputs" / f"{case}_0000.nii.gz")
    if case != "s0010" and file_sha256(study / "ct_inputs" / f"{case}_0000.nii.gz") != inputs["cropped_sha256"]:
        raise ValueError("crop changed after freezing")
    seg_path = study / "ct_semantic" / f"{case}.nii.gz"
    semantic = nib.load(seg_path) if seg_path.is_file() else None
    if semantic is not None and (semantic.shape != ct.shape or not np.allclose(ct.affine,semantic.affine,atol=1e-5,rtol=0)):
        raise ValueError(f"{case}: affine for semantic proposal does not match native CT crop")
    sem = np.asanyarray(semantic.dataobj) if semantic is not None else np.zeros(ct.shape,dtype=np.uint8)
    if any(int(x) not in range(8) for x in np.unique(sem)):
        raise ValueError(f"{case}: unrecognized semantic labels")
    start = inputs["offset"]
    slices = tuple(slice(a,a+d) for a,d in zip(start,ct.shape))
    combined = np.asanyarray(nib.load(masks).dataobj) if case == "s0010" else None
    surface_points = {}
    mask_data = {}
    for level, code in LEVEL_CODES.items():
        if combined is not None:
            values = combined == code
        else:
            path = masks / f"vertebrae_{level}.nii.gz"
            if not path.is_file():
                surface_points[level] = np.empty((0,3))
                continue
            src = nib.load(path)
            if src.shape != ct_orig.shape or not np.allclose(src.affine,ct_orig.affine,atol=1e-5,rtol=0):
                raise ValueError("native vertebral level geometry mismatch")
            values = np.asanyarray(src.dataobj)[slices] != 0
        own = component(values)
        mask_data[level] = own
        points = np.argwhere(surface(own))
        surface_points[level] = nib.affines.apply_affine(ct.affine,points)
    proc_path = processed if processed is not None else masks
    return ct, sem, mask_data, surface_points, proc_path, seg_path


def freeze_proposals(runtime,dataset,study):
    protocol = study / "landmark_protocol.json"
    validate_seal(protocol)
    cfg = read_json(protocol)
    if cfg != read_json(PROTOCOL):
        raise ValueError("landmark protocol changed")
    inputs_path = study / "ct_input_manifest.json"
    validate_seal(inputs_path)
    inputs = read_json(inputs_path)
    out = study / "annotations"
    out.mkdir(exist_ok=True)
    for case in cases(cfg):
        ct, sem, masks, boundary, proc_path, seg_path = data_for_case(runtime,dataset,study,case, inputs[case])
        original_ct = Path(inputs[case]["input"])
        native = nib.load(original_ct)
        proc = nib.load(proc_path)
        proc_data = np.asanyarray(proc.dataobj)
        pass_a, pass_b = {}, {}
        primary = {}
        for level in cfg["levels"]:
            ras = boundary[level]
            if not len(ras):
                raise ValueError(f"{case} lacks {level} in its native mask")
            upper_level = f"L{int(level[1:])-1}"
            inds = np.argwhere(surface(masks[level]))
            anterior = ras[ras[:,1] >= np.quantile(ras[:,1],.70)]
            mid_x = np.median(anterior[:,0])
            a = semantic_pass(sem,ras,inds,mid_x,cfg)
            b = geometric_pass(ras,boundary[upper_level],mid_x,cfg)
            for suffix in cfg["landmark_suffixes"]:
                key = f"{level}_{suffix}"
                pass_a[key] = None if a[suffix] is None else a[suffix].tolist()
                pass_b[key] = None if b[suffix] is None else b[suffix].tolist()
                x, y = a[suffix], b[suffix]
                gap = float(np.linalg.norm(x-y)) if x is not None and y is not None else None
                record = {"level":level,"side":suffix[-1] if suffix != "SP" else "MIDLINE",
                          "kind":suffix.split("_")[0],"pass_discrepancy_mm":gap,
                          "reference_candidate_ras_mm":None,"native_index":None,"region_radius_mm":None,
                          "region_surface_ras_mm":[],"agreement_review":"ANNOTATION_UNCERTAIN"}
                if gap is not None and gap <= cfg["annotation_max_discrepancy_mm"]:
                    center = ras[np.argmin(np.linalg.norm(ras-(x+y)*.5,axis=1))]
                    index = nib.affines.apply_affine(np.linalg.inv(proc.affine),center)
                    ix = np.rint(index).astype(int)
                    if ((ix>=0) & (ix<proc.shape)).all() and proc_data[tuple(ix)]==LEVEL_CODES[level]:
                        radius = max(1.5, gap*.5+np.linalg.norm(nib.affines.voxel_sizes(native.affine))/2)
                        patch = ras[np.linalg.norm(ras-center,axis=1)<=cfg["reference_patch_radius_mm"]]
                        record.update(reference_candidate_ras_mm=center.tolist(),
                                      native_index=nib.affines.apply_affine(np.linalg.inv(native.affine),center).tolist(),
                                      region_radius_mm=float(radius),region_surface_ras_mm=patch.tolist(),
                                      agreement_review="AGREES_PENDING_CT_REVIEW")
                primary[key] = record
        common = {"case":case, "coordinate_frame":"native CT RAS millimetres", "CT_sha256":inputs[case]["sha256"],
                  "semantic_sha256":file_sha256(seg_path) if seg_path.is_file() else None,
                  "protocol_sha256":file_sha256(protocol), "simulator_label_sha256":file_sha256(proc_path)}
        for which, proposals in [("a",pass_a),("b",pass_b)]:
            target = out / f"{case}_pass_{which}.json"
            write_json(target,{**common,"method":"fixed semantic CT labels" if which=="a" else "native independent geometric analysis",
                               "proposals":proposals})
            write_seal(target)
        target = out / f"{case}.json"
        write_json(target,{**common,"processed_affine":proc.affine.tolist(),"landmarks":primary,
                           "pass_a_sha256":validate_seal(out/f"{case}_pass_a.json"),
                           "pass_b_sha256":validate_seal(out/f"{case}_pass_b.json")})
        write_seal(target)
        annotation_figure(out,case,ct,boundary,pass_a,pass_b,primary)
        detail_plate(out,case,ct,masks,primary)
    print("Nine CT proposal plates and independently computed proposal files complete.",flush=True)


def annotation_figure(out,case,ct,boundary,a,b,primary):
    fig, axes = plt.subplots(2,3,figsize=(14.5,10.5))
    views = [("Posterior", np.array([[1,0,0],[0,0,1]])),
             ("Lateral", np.array([[0,-1,0],[0,0,1]])),
             ("Oblique", np.array([[2**-.5,-2**-.5,0],[0,0,1]]))]
    legend = {"L4":"#b0b8c4","L5":"#778599"}
    for ax,(title,matrix) in zip(axes[0],views):
        for level,color in legend.items():
            pts = boundary[level] @ matrix.T
            ax.scatter(*pts.T,s=1.5,c=color,alpha=.32,label=level)
        for name,x in primary.items():
            color = COLORS[x["kind"]]
            for point,marker in [(a[name],"x"),(b[name],"+")]:
                if point is not None:
                    ax.scatter(*(np.array(point) @ matrix.T),c=color,s=32,marker=marker,linewidths=1)
            if x["reference_candidate_ras_mm"] is not None:
                point = np.array(x["reference_candidate_ras_mm"]) @ matrix.T
                ax.add_patch(plt.Circle(point,x["region_radius_mm"],fill=False,color=color,lw=.75,alpha=.9))
            loc = a[name] if a[name] is not None else b[name]
            if loc is not None:
                ax.annotate(name,np.array(loc) @ matrix.T,xytext=(3,2),textcoords="offset points",fontsize=7,color=color)
        ax.set(title=title,xlabel="mm",ylabel="cranial RAS mm",aspect="equal")
    axes[0,0].legend(loc="upper left",fontsize=7,title="Whole levels")
    hu = ct.get_fdata(dtype=np.float32)
    for axis,(ax,title) in enumerate(zip(axes[1],["Sagittal SP","Coronal TP","Axial SAP"])):
        wanted = ("SP","TP","SAP")[axis]
        valid = [np.array(a[k]) for k,v in primary.items() if v["kind"]==wanted and a[k] is not None]
        if not len(valid):
            valid = list(boundary["L5"])
        invert = np.linalg.inv(ct.affine)
        indices = np.array([nib.affines.apply_affine(invert,v) for v in valid])
        cut = int(np.rint(np.median(indices[:,axis])))
        plane = np.take(hu,cut,axis=axis).T
        plot_dims = [j for j in range(3) if j!=axis]
        ax.imshow(plane,cmap="gray",origin="lower",vmin=-150,vmax=900)
        for name,x in primary.items():
            loc = a[name]
            if loc is None or x["kind"]!=wanted:
                continue
            ijk = nib.affines.apply_affine(invert,loc)
            if abs(ijk[axis]-cut)<=4:
                xy = ijk[plot_dims]
                ax.scatter(*xy,c=COLORS[wanted],marker="x",s=18)
                ax.annotate(name,xy,xytext=(2,3),textcoords="offset points",fontsize=6,color="white")
        levels = nib.affines.apply_affine(invert,np.concatenate([boundary["L4"],boundary["L5"]]))
        lo,hi=levels[:,plot_dims].min(0)-8,levels[:,plot_dims].max(0)+8
        ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),title=f"{title}, native slice {cut}",xlabel="voxel",ylabel="voxel")
    fig.suptitle(f"{case} · Offline native CT proposals · × semantic and + geometric · rings mark agreed uncertainty")
    fig.tight_layout()
    fig.savefig(out/f"{case}_review.png",dpi=130)
    plt.close(fig)


def detail_plate(out,case,ct,masks,primary):
    hu=ct.get_fdata(dtype=np.float32)
    inv=np.linalg.inv(ct.affine)
    eligible=[(k,v) for k,v in primary.items() if v["reference_candidate_ras_mm"] is not None]
    cell=140
    cols=3
    img=np.full((54+len(eligible)*cell,cols*cell+114,3),245,dtype=np.uint8)
    cv2.putText(img,f"{case} | Exact native CT slices at agreed candidates",(8,18),
                cv2.FONT_HERSHEY_SIMPLEX,.46,(45,45,45),1,cv2.LINE_AA)
    for j,n in enumerate(("Sagittal","Coronal","Axial")):
        cv2.putText(img,n,(124+j*cell,43),cv2.FONT_HERSHEY_SIMPLEX,.43,(55,55,55),1,cv2.LINE_AA)
    for i,(name,record) in enumerate(eligible):
        index=np.rint(nib.affines.apply_affine(inv,record["reference_candidate_ras_mm"])).astype(int)
        y=54+i*cell
        mask=masks[record["level"]]
        cv2.putText(img,name,(8,y+28),cv2.FONT_HERSHEY_SIMPLEX,.44,(28,63,91),1,cv2.LINE_AA)
        cv2.putText(img,f"IJK {' '.join(map(str, index))}",(8,y+51),
                    cv2.FONT_HERSHEY_SIMPLEX,.37,(70,70,70),1,cv2.LINE_AA)
        for axis in range(3):
            dimensions=[j for j in range(3) if j!=axis]
            j,k=index[dimensions]
            lo=np.maximum([j-10,k-10],0)
            hi=np.minimum([j+11,k+11],np.array(hu.shape)[dimensions])
            crop=(slice(lo[0],hi[0]),slice(lo[1],hi[1]))
            view=np.take(hu,index[axis],axis=axis)[crop].T[::-1]
            seg=np.take(mask,index[axis],axis=axis)[crop].T[::-1]
            plane=cv2.cvtColor(np.uint8(np.clip((view+150)/1050,0,1)*255),cv2.COLOR_GRAY2BGR)
            plane[seg & ~binary_erosion(seg)]=(57,162,205)
            plane=cv2.resize(plane,(cell-4,cell-4),interpolation=cv2.INTER_NEAREST)
            x2=114+axis*cell
            img[y:y+cell-4,x2:x2+cell-4]=plane
            marker=(x2+round((j-lo[0]+.5)*(cell-4)/view.shape[1]),
                    y+round((hi[1]-k-.5)*(cell-4)/view.shape[0]))
            cv2.circle(img,marker,6,(245,84,247),1,cv2.LINE_AA)
    cv2.imwrite(str(out/f"{case}_exact_slices.png"),img)


def cloud_support(cloud, patch, center, match):
    xyz = cloud["xyz_mm"]
    if not len(xyz):
        return {"points":0,"distinct_frames":0,"distinct_lanes":0,
                "extent_mm":0.,"anchor_distance_mm":None,"region_distance_mm":None,
                "patch_coverage":0.,"patch_gap_p90_mm":None}, np.empty((0,3))
    distances = cKDTree(xyz).query(patch)[0]
    nearby = np.linalg.norm(xyz-center,axis=1) <= 8.
    inside = nearby.copy()
    inside[nearby] &= cKDTree(patch).query(xyz[nearby])[0] <= match
    local = xyz[inside]
    return {"points":int(inside.sum()),"distinct_frames":len(np.unique(cloud["frame"][inside])),
            "distinct_lanes":len(np.unique(cloud["lane"][inside])),
            "extent_mm":float(np.linalg.norm(np.ptp(local,axis=0))) if len(local) else 0.,
            "anchor_distance_mm":float(cKDTree(xyz).query(center)[0]),
            "region_distance_mm":float(distances.min()),"patch_coverage":float(np.mean(distances<=match)),
            "patch_gap_p90_mm":float(np.quantile(distances,.9))}, local


def acquired_footprint(meta, points, first_hit_rows=None):
    positions = np.array([m["calibrated_image_origin_robot_base_mm"] for m in meta])
    axes = np.array([m["actor_base_to_ee_rotation_columns"] for m in meta])
    local = (points[None]-positions[:,None]) @ axes
    plane = abs(local[...,1])<=.75
    fov = plane & (local[...,0]>=-37.5) & (local[...,0]<=37.) & (local[...,2]>=0) & (local[...,2]<=99.5)
    report={"frames_near_plane":int(plane.any(axis=1).sum()),"frames_near_in_fov":int(fov.any(axis=1).sum()),
            "patch_fraction_near_acquired_planes":float(fov.any(axis=0).mean())}
    if first_hit_rows is not None:
        frames, samples = np.nonzero(fov)
        column = np.rint(local[frames,samples,0]*2+75).astype(int)
        depth = local[frames,samples,2]*2
        first = first_hit_rows[frames,column]
        blocked = (first >= 0) & (first+3 < depth)
        report.update(ray_patch_pairs=len(frames), closer_first_interface_pairs=int(blocked.sum()))
    return report


def observe(prior,study, review=None):
    protocol = study / "landmark_protocol.json"
    validate_seal(protocol)
    cfg = read_json(protocol)
    annotations = study/"annotations"
    review_record = read_json(review) if review is not None else {}
    accepted = review_record.get("accepted",{})
    if review is not None:
        validate_seal(review)
    cfg_prior=read_json(prior/"protocol.json")
    nested = study/"model_a_dependencies.json"
    if nested.exists():
        validate_seal(nested)
    results = []
    for session, case in cfg_prior["session_anatomies"].items():
        if case not in cases(cfg):
            raise ValueError("unexpected session")
        source = prior/"matched/clouds"/session/"evaluator"
        metrics = read_json(source/"metrics.json")
        native_to_base = np.array(metrics["native_to_base_rotation"])
        translate = np.array(metrics["native_to_base_translation_mm"])
        home = np.array(metrics["home_robot_base_mm"])
        oracle = {arm:read_cloud(source/f"{arm}_raw.npz") for arm in ["R1","R2"]}
        r5 = read_cloud(prior/"actor"/session/"R5_fused.npz")
        public = prior/"matched/acquisitions"/f"{session}_raster/public/frames.jsonl"
        meta = read_jsonl(public)[1:]
        first_rows = np.full((len(meta),150),-1,dtype=np.int16)
        first_rows[oracle["R1"]["frame"]-1,oracle["R1"]["pixel_col"]] = oracle["R1"]["pixel_row"]
        file = annotations/f"{case}.json"
        digest=validate_seal(file)
        reference = read_json(file)
        if review is not None and (review_record["sources"][case]["annotation_sha256"] != digest
                                   or review_record["sources"][case]["native_plate_sha256"] != file_sha256(annotations/f"{case}_exact_slices.png")):
            raise ValueError("CT adjudication does not match the selected source review plates")
        if metrics["reference_asset_sha256"] != reference["simulator_label_sha256"]:
            raise ValueError("annotation processed grid differs from acquired evaluator")
        inverse = np.linalg.inv(reference["processed_affine"])

        def base_points(points):
            return ((nib.affines.apply_affine(inverse,points)+.5)*1.5) @ native_to_base.T + translate

        path = study/"actor"/session/"A_fused.npz"
        a = read_cloud(path) if nested.exists() and path.exists() else None
        for name, record in reference["landmarks"].items():
            agreed = record["reference_candidate_ras_mm"] is not None
            annotation_ok = agreed and name in accepted.get(case,[])
            row = {"session":session,"anatomy":case,"landmark":name,"annotation_reviewed":annotation_ok,
                   "annotation_status":"ACCEPTED_PROVISIONAL_REFERENCE" if annotation_ok else "ANNOTATION_UNCERTAIN","observability":"ANNOTATION_UNCERTAIN",
                   "proposal_support":None,"limiting_evidence":"annotation","annotation":record,
                   "reference_ras_to_processed_index":inverse.tolist(),"public_home_mm":home.tolist()}
            if agreed:
                patch=np.array(record["region_surface_ras_mm"])
                patch_base=base_points(patch)
                center=base_points(record["reference_candidate_ras_mm"])
                row.update(reference_base_mm=center.tolist(),reference_home_mm=(center-home).tolist(),
                           patch_base_mm=patch_base.tolist(),patch_home_mm=(patch_base-home).tolist())
                cloud_data, local_points = {}, {}
                for arm in oracle:
                    data = oracle[arm]
                    selected = data["level"]==LEVEL_CODES[record["level"]]
                    cloud_data[arm],local_points[arm] = cloud_support({k:v[selected] for k,v in data.items()},
                                                      patch_base,center,cfg["region_surface_match_mm"])
                cloud_data["R5"],_ = cloud_support(r5,patch_base,center,cfg["region_surface_match_mm"])
                if a is not None:
                    cloud_data["A"],_ = cloud_support(a,patch_base,center,cfg["region_surface_match_mm"])
                row["geometric_support"]=cloud_data
                unique=np.unique(np.floor(local_points["R2"]/1.5).astype(int),axis=0,return_index=True)[1]
                expected=local_points["R2"][unique]
                row["local_echo_sample_coverage"]={}
                for name_arm, corresponding in (("R5",r5),("A",a)):
                    if corresponding is not None:
                        distance=cKDTree(corresponding["xyz_mm"]).query(expected)[0]
                        covered=int((distance<=2.).sum())
                        row["local_echo_sample_coverage"][name_arm]={"within_2mm":covered,"count":len(expected)}
                footprint=acquired_footprint(meta,patch_base,first_rows)
                row["footprint"]=footprint
                echo=cloud_data["R2"]
                enough=(echo["points"]>=cfg["support_min_r2_points"] and echo["distinct_frames"]>=cfg["support_min_frames"]
                        and echo["extent_mm"]>=cfg["support_min_extent_mm"]
                        and echo["patch_coverage"]>=cfg["support_min_patch_coverage"])
                row["proposal_support"]="OBSERVED_SUPPORTED" if enough else "PARTIALLY_SUPPORTED" if echo["points"] else "UNOBSERVED"
                if not annotation_ok:
                    row["limiting_evidence"]="annotation"
                elif not footprint["frames_near_in_fov"]:
                    row["limiting_evidence"]="acquisition coverage"
                elif not cloud_data["R1"]["points"]:
                    row["limiting_evidence"]=("closer first interface on sampled rays"
                                                if footprint["closer_first_interface_pairs"] else
                                                "first-visible geometry absent in sampled FOV")
                elif not enough:
                    row["limiting_evidence"]="insufficient echo-supported local samples"
                elif a is not None and not cloud_data["A"]["points"]:
                    row["limiting_evidence"]="Model A extraction"
                else:
                    row["limiting_evidence"]="none at observability gate"
                if annotation_ok:
                    row["observability"]=row["proposal_support"]
                row["distance_bands_mm"]={arm:{str(b):bool(s["anchor_distance_mm"] is not None and s["anchor_distance_mm"]<=b)
                                               for b in (2,5,10)} for arm,s in cloud_data.items()}
            results.append(row)
    path=study/"observability.json"
    write_json(path,{"protocol_sha256":file_sha256(protocol),"review_sha256":file_sha256(review) if review else None,
                     "rows":results,"model_a_manifest_sha256":file_sha256(nested) if nested.exists() else None})
    write_seal(path)
    with (study/"observability.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["session","anatomy","landmark","reviewed","observability","proposal_support","limiting_evidence",
                    *[f"{arm}_{field}" for arm in ("R1","R2","R5","A") for field in
                      ("anchor_distance_mm","region_distance_mm","points","distinct_frames","distinct_lanes","extent_mm","patch_coverage","patch_gap_p90_mm")]])
        for row in results:
            w.writerow([row[k] for k in ("session","anatomy","landmark","annotation_reviewed","observability","proposal_support","limiting_evidence")]+
                       [row.get("geometric_support",{}).get(arm,{}).get(field) for arm in ("R1","R2","R5","A") for field in
                        ("anchor_distance_mm","region_distance_mm","points","distinct_frames","distinct_lanes","extent_mm","patch_coverage","patch_gap_p90_mm")])


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_subparsers(dest="stage",required=True)
    a=group.add_parser("propose")
    a.add_argument("runtime",type=Path)
    a.add_argument("dataset",type=Path)
    a.add_argument("study",type=Path)
    b=group.add_parser("observe")
    b.add_argument("prior",type=Path)
    b.add_argument("study",type=Path)
    b.add_argument("--review",type=Path)
    args=parser.parse_args()
    if args.stage=="propose":
        freeze_proposals(args.runtime,args.dataset,args.study)
    else:
        observe(args.prior,args.study,args.review)
