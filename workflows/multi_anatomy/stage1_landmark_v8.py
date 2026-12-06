"""Split and merge measured patches within each frozen anatomical part."""

from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree

from .stage1_landmark_v7 import geometric_side, region
from .stage1_landmark_v8_geometry import graph_components, local_surface, pair_geometry


def cut_proposal(x, at, surface, cfg):
    points=x[at]
    lower, upper=np.quantile(points[:,0],[.1,.9])
    if upper-lower < cfg["split_minimum_span_mm"]:
        return None
    edges=cKDTree(points).query_pairs(cfg["graph_radius_mm"],output_type="ndarray")
    if not len(edges):
        return None
    a,b=edges.T
    left_edge, right_edge=np.minimum(points[a,0],points[b,0]),np.maximum(points[a,0],points[b,0])
    edge_distance=np.linalg.norm(points[a]-points[b],axis=1)
    reliability=surface["reliable"][at]
    normal=surface["normal"][at]
    angular=np.abs(np.sum(normal[a]*normal[b],axis=1))
    # Disagreement may weaken an edge only when both measured planes are supported.
    weights=np.where(reliability[a]&reliability[b],.45+.55*angular,1.)
    weights*=np.clip(1.15-.16*edge_distance,.45,1.)
    z=points[:,0]
    min_size=max(cfg["split_minimum_points"],cfg["split_minimum_share"]*len(at))
    best=None
    for cut in np.arange(lower+5.,upper-4.,2.):
        left=z<=cut
        if min(np.sum(left),np.sum(~left))<min_size:
            continue
        near=abs(z-cut)
        center=np.count_nonzero(near<2)
        shoulders=[np.count_nonzero((near>=3)&(near<=11)&mask) for mask in (left,~left)]
        if min(shoulders)<cfg["minimum_shoulder_points"]:
            continue
        valley=2*center/min(shoulders)
        crossing=(left_edge<=cut)&(right_edge>cut)
        local_edges=(left_edge>=cut-10)&(right_edge<=cut+10)
        internal=[np.sum(weights[local_edges&~crossing&mask])
                  for mask in (right_edge<=cut,left_edge>cut)]
        weak=np.sum(weights[crossing])/max(1,min(internal))
        if valley>cfg["graph_cut_density_fraction"] or weak>cfg["graph_cut_weak_fraction"]:
            continue
        # A sparse but tangent-continuous sheet must provide independent separation evidence.
        # Compare robust depth on the two shoulders and reliable cross-edge orientations.
        near_left=left&(near>=3)&(near<=11)
        near_right=(~left)&(near>=3)&(near<=11)
        depth=abs(np.median(points[near_left,2])-np.median(points[near_right,2]))
        crossing_planes=crossing&reliability[a]&reliability[b]
        agreement=float(np.median(angular[crossing_planes])) if crossing_planes.any() else None
        width_diff=float(abs(np.ptp(points[near_left,1])-np.ptp(points[near_right,1])))
        if agreement is not None and agreement>.91 and depth<2. and weak>.025 and width_diff<3.:
            continue
        piece=graph_components(len(at),edges[~crossing])
        counts=np.bincount(piece)
        largest_left=int(counts[np.unique(piece[left])].max(initial=0))
        largest_right=int(counts[np.unique(piece[~left])].max(initial=0))
        if largest_left<.8*left.sum() or largest_right<.8*(~left).sum():
            continue
        evidence={"type":"split","cut_x_mm":float(cut),"crossing_edges":int(crossing.sum()),
                  "cut_weight_ratio":float(weak),"density_valley_ratio":float(valley),
                  "shoulder_points":shoulders,"plane_agreement":agreement,"depth_step_mm":float(depth),
                  "reason":f"Weak measured bridge ({weak:.2f}), density ratio {valley:.2f}"}
        key=(weak+.35*valley,-min(left.sum(),(~left).sum()))
        if best is None or key<best[0]:
            best=(key,(at[left],at[~left]),evidence)
    return None if best is None else (best[1],best[2])


def split_clusters(x, p, clusters, line, surfaces, protocol, v7):
    out=[]
    pending=list(reversed(clusters))
    while pending:
        q=pending.pop()
        cut=cut_proposal(x,q["vertices"],surfaces[0],protocol) if q["part"] in protocol["split_parts"] else None
        if cut is None:
            out.append(q)
            continue
        pieces,evidence=cut
        for at in reversed(pieces):
            side=geometric_side(region(x,p,q["part"],at,0),line,v7)[0]
            pending.append({**q,"vertices":at,"side":side,"events":q["events"]+[evidence]})
    return out


def compatible_side(a,b,center_a,center_b,line):
    if a["part"]==2:
        return True
    if a["side"]>=0 and b["side"]>=0:
        return a["side"]==b["side"]
    if line is None:
        return False
    offset=[z[1]-line["y"]-(z[0]-line["s"])*line["slope"] for z in (center_a,center_b)]
    clear=4.+1.5*line["mad_mm"]
    return min(abs(v) for v in offset)>clear and offset[0]*offset[1]>0


def compatible_geometry(feature,cfg):
    for k in ("longitudinal_mm","minimum_mm","robust_mm","lateral_mm","depth_mm"):
        if feature[k]>cfg[k]:
            return False
    level=cfg["normal_scale_index"]
    orientation=feature[f"normal_{level}"]
    tangent=feature[f"orthogonal_{level}"]
    return (feature["combined_extent_mm"][0]<=cfg["combined_span_mm"] and orientation is not None
            and orientation>=cfg["normal_minimum"] and tangent<=cfg["tangent_maximum"])


def complete_link(points, members, accepted, spans, part):
    groups={i:{i} for i in members}
    owner={i:i for i in members}
    for _,i,j in sorted(accepted):
        u,v=owner[i],owner[j]
        if u==v:
            continue
        a,b=groups[u],groups[v]
        if not all(spans.get(tuple(sorted((k,l)))) for k in a for l in b):
            continue
        union=sorted(a|b)
        coords=np.concatenate([points[k][:,0] for k in union])
        if np.diff(np.quantile(coords,[.1,.9]))[0]>part["combined_span_mm"]:
            continue
        a.update(b)
        for idx in b:
            owner[idx]=u
        del groups[v]
    return list(groups.values())


def merge_clusters(x, p, clusters, line, surfaces, protocol, v7):
    result=[]
    for part in range(3):
        pending=[q for q in clusters if q["part"]==part]
        thresholds=protocol["merge_thresholds"].get(str(part))
        if thresholds is None:
            result.extend(pending)
            continue
        measured=[x[q["vertices"]] for q in pending]
        center=[np.median(q,axis=0) for q in measured]
        evidence={}
        alternatives=[[] for _ in pending]
        accepted=[]
        for i,j in combinations(range(len(pending)),2):
            a,b=pending[i],pending[j]
            if (set(a["sources"])&set(b["sources"]) or
                np.any(abs(center[i]-center[j])>np.array([thresholds[k] for k in ("longitudinal_mm","lateral_mm","depth_mm")])*1.20) or
                not compatible_side(a,b,center[i],center[j],line)):
                continue
            f=pair_geometry(x,a["vertices"],b["vertices"],surfaces)
            if compatible_geometry(f,thresholds):
                accepted.append((f["robust_mm"],i,j))
                evidence[i,j]=f
            elif f["minimum_mm"]<=thresholds["minimum_mm"]:
                alternatives[i].append(f"Separate from source components {','.join(str(k+1) for k in b['sources'])}; surface continuation is uncertain")
                alternatives[j].append(f"Separate from source components {','.join(str(k+1) for k in a['sources'])}; surface continuation is uncertain")
        groups=complete_link(measured,range(len(pending)),accepted,evidence,thresholds)
        for group in groups:
            c=[pending[i] for i in sorted(group)]
            at=np.sort(np.concatenate([q["vertices"] for q in c]))
            known={q["side"] for q in c if q["side"]>=0}
            side=c[0]["side"] if len(c)==1 else geometric_side(region(x,p,part,at,0),line,v7)[0]
            if known and side not in known:
                side=-1
            events=[e for q in c for e in q["events"]]
            for u,v in combinations(sorted(group),2):
                f=evidence[u,v]
                events.append({"type":"merge","source_components":[pending[u]["sources"],pending[v]["sources"]],
                               "geometry":f,
                               "reason":f"Geometric continuation with {f['robust_mm']:.1f} mm robust surface separation"})
            extra=[f"Separate from source components {','.join(str(k+1) for k in pending[j if i in group else i]['sources'])}; "
                   "the full merge would conflict with another fragment"
                   for _,i,j in accepted if (i in group)!=(j in group)]
            result.append({"vertices":at,"part":part,"side":side,"sources":sorted({j for q in c for j in q["sources"]}),
                           "events":events,"alternatives":list(dict.fromkeys([a for j in sorted(group) for a in alternatives[j]]+extra))})
    return result


def cluster_arms(x,p,raw,line,cfg,v7):
    surfaces=local_surface(x,p.argmax(1),cfg["normals_radii_mm"])
    split=split_clusters(x,p,raw,line,surfaces,cfg,v7)
    merged=merge_clusters(x,p,raw,line,surfaces,cfg,v7)
    combined=merge_clusters(x,p,split,line,surfaces,cfg,v7)
    return {"C0":raw,"C1":split,"C2":merged,"C3":combined}
