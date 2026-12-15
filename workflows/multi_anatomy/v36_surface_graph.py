"""Construct physically registered surface edges and endpoint-terminal paths."""

from collections import defaultdict

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


def registered(raw,pose):
    frame=np.searchsorted(pose["frame"],raw["frame"])
    np.testing.assert_array_equal(pose["frame"][frame],raw["frame"])
    np.testing.assert_array_equal(pose["lane"][frame],raw["lane"])
    basis=pose["basis"][frame]
    xyz=(pose["origin"][frame]+(raw["pixel_col"].astype(float)-75)[:,None]*.5*basis[:,:,0]
         +raw["pixel_row"][:,None]*.5*basis[:,:,2])
    error=float(np.linalg.norm(xyz-raw["xyz_mm"],axis=1).max(initial=0))
    if error>.001:
        raise ValueError("Registered pixel does not reproduce its archived measured position")
    return frame,error


def distinct_lanes(member,raw,n):
    codes=np.unique(np.column_stack((member,raw["lane"])),axis=0)
    return np.bincount(codes[:,0],minlength=n)


def observed_links(raw,pose,frame,member,n,cfg):
    """Neighboring columns and reciprocal neighboring registered sweeps."""
    h=raw["pixel_row"].astype(int)
    c=raw["pixel_col"].astype(int)
    order=np.lexsort((-raw["score"],h,c,frame))
    key=frame[order]*150+c[order]
    front=order[np.r_[True,np.diff(key)!=0]]
    grid=np.full((len(pose["frame"]),150),-1,dtype=int)
    grid[frame[front],c[front]]=front
    xyz=raw["xyz_mm"]

    def good(a,b):
        return ((a>=0)&(b>=0)&(member[a]!=member[b])
                &(abs(h[a]-h[b])*.5<=cfg["raw_depth_step_mm"])
                &(np.linalg.norm(xyz[a]-xyz[b],axis=1)<=cfg["max_neighbor_mm"]+.3))

    k=front[c[front]<149]
    right=grid[frame[k],c[k]+1]
    keep=good(k,right)
    native=np.column_stack((k[keep],right[keep]))
    dp=np.linalg.norm(np.diff(pose["origin"],axis=0),axis=1)
    dirs=pose["basis"][:,:,2]
    sweep=(np.diff(pose["frame"])==1)&(np.diff(pose["lane"])==0)&(dp>=.3)&(dp<=cfg["temporal_pose_step_mm"])
    sweep &= (dirs[1:]*dirs[:-1]).sum(1)>=np.cos(np.deg2rad(10))

    def nearest(step):
        allowed=np.r_[sweep,False] if step>0 else np.r_[False,sweep]
        a=front[allowed[frame[front]]]
        dst=grid[frame[a,None]+step,np.clip(c[a,None]+np.arange(-1,2),0,149)]
        valid=np.column_stack([good(a,dst[:,i]) for i in range(3)])
        d=np.linalg.norm(xyz[a,None]-xyz[dst],axis=-1)
        d[~valid]=np.inf
        i=d.argmin(axis=1)
        b=dst[np.arange(len(a)),i]
        value=np.full(len(member),-1,dtype=int)
        keep=np.isfinite(d[np.arange(len(a)),i])
        value[a[keep]]=b[keep]
        return value

    f,b=nearest(1),nearest(-1)
    a=np.flatnonzero(f>=0)
    a=a[b[f[a]]==a]
    temporal=np.column_stack((a,f[a]))
    raw_edges=np.concatenate((native,temporal))
    if not len(raw_edges):
        return dict(keys=np.empty(0,np.int64),hits=raw_edges,views=[])
    keys=np.sort(member[raw_edges],axis=1)@np.array([n,1],np.int64)
    order=np.argsort(keys,kind="stable")
    keys,raw_edges=keys[order],raw_edges[order]
    k,first,count=np.unique(keys,return_index=True,return_counts=True)
    # Keep raw support grouped by measured edge so selected paths can recover the exact frames.
    return dict(keys=k,edges=raw_edges,first=first,count=count,
                native_links=len(native),temporal_links=len(temporal))


def point_normals(xyz,tree,cfg):
    d,i=tree.query(xyz,k=12,distance_upper_bound=cfg["normal_radius_mm"])
    keep=i<len(xyz)
    q=xyz[np.minimum(i,len(xyz)-1)]
    q=np.where(keep[:,:,None],q,xyz[:,None])
    q-=q.mean(1,keepdims=True)
    eigen,v=np.linalg.eigh(np.einsum("nki,nkj->nij",q,q))
    reliable=(keep.sum(1)>=7)&(eigen[:,1]>0.35)&(eigen[:,0]<=.38*eigen[:,1])
    return v[:,:,0],reliable


def graphs(xyz,tree,raw_support,cfg):
    n=len(xyz)
    pairs=tree.query_pairs(cfg["max_neighbor_mm"],output_type="ndarray")
    a,b=pairs.T
    vector=xyz[b]-xyz[a]
    length=np.linalg.norm(vector,axis=1)
    unit=vector/np.maximum(length[:,None],1.e-6)
    normal,known=point_normals(xyz,tree,cfg)
    agreement=abs((normal[a]*normal[b]).sum(1))
    tangent=np.maximum(abs((normal[a]*unit).sum(1)),abs((normal[b]*unit).sum(1)))
    plausible=~(known[a]&known[b])|((agreement>=.55)&(tangent<=.72))
    edge_key=a.astype(np.int64)*n+b
    witnessed=np.isin(edge_key,raw_support["keys"],assume_unique=True)
    return {k:(pairs[mask],length[mask]) for k,mask in (
        ("B0",np.ones(len(a),bool)),("B1_ablation",plausible),("B1",plausible&witnessed))},normal,known


def terminal_mesh(edges,length,n,member,index):
    """Give each known cluster a source. Treat all known clusters as terminals."""
    x,y=np.concatenate((edges,edges[:,::-1])).T
    d=np.tile(length,2)
    interior=(member[x]<0)
    enter=(member[x]>=0)&(member[y]<0)
    i,j,w=x[enter],y[enter],d[enter]
    start=np.array([index[g] for g in member[i]],int)
    code=start.astype(np.int64)*n+j
    order=np.lexsort((w,code))
    k=order[np.r_[True,np.diff(code[order])!=0]] if len(order) else order
    starts={(int(start[l])+n,int(j[l])):int(i[l]) for l in k}
    g=coo_matrix((np.r_[d[interior],w[k]],(np.r_[x[interior],start[k]+n],np.r_[y[interior],j[k]])),
                 shape=(n+len(index),n+len(index))).tocsr()
    return g,starts


def supported_path(dist,pred,destination,starts,source,n,cfg):
    valid=destination[np.isfinite(dist[destination])]
    order=valid[np.argsort(dist[valid])[:cfg["endpoint_candidates_per_search"]]]
    for v in order:
        path=[int(v)]
        while pred[path[-1]]>=0 and pred[path[-1]]!=source:
            path.append(int(pred[path[-1]]))
        if pred[path[-1]]==source and len(path)-1>=cfg["min_intermediate_vertices"]:
            path.append(starts[source,path[-1]])
            return path[::-1]
    return []


def route_measure(xyz,path,raw,member,observation,normal,known):
    if not path:
        return dict(path_mm=None,stretch=None,largest_step_mm=None,weakest_step_mm=None,
                    intermediates=0,frames=0,lanes=0,view_cells=0,edge_witness_fraction=0.,
                    redundant_edge_fraction=0.,tangent_agreement=None,score=0.,path=[],witness_hits=[])
    loc=xyz[path]
    steps=np.linalg.norm(np.diff(loc,axis=0),axis=1)
    n=len(xyz)
    key=np.sort(np.column_stack((path[:-1],path[1:])),axis=1)@np.array([n,1],np.int64)
    support={i:[] for i in range(len(steps))}
    for i,k in enumerate(key):
        at=np.searchsorted(observation["keys"],k)
        if at<len(observation["keys"]) and observation["keys"][at]==k:
            start=observation["first"][at]
            support[i]=observation["edges"][start:start+observation["count"][at]].ravel()
    hits=np.unique(np.concatenate(list(support.values()))).astype(int)
    scored_edges=[len(set(raw["frame"][h])) for h in support.values()]
    fraction=sum(x>0 for x in scored_edges)/len(steps)
    redundant=sum(x>=2 for x in scored_edges)/len(steps)
    distance=steps.sum()
    stretch=distance/max(1.,np.linalg.norm(loc[-1]-loc[0]))
    weak=[float(d) for d,c in zip(steps,scored_edges) if c<2]
    p=np.array(path)
    qualify=known[p[:-1]]&known[p[1:]]
    tangent=abs((normal[p[:-1]]*normal[p[1:]]).sum(1))
    display=[]
    for h in support.values():
        for k in np.unique(h)[:4]:
            display.append(int(k))
    return dict(path_mm=float(distance),stretch=float(stretch),largest_step_mm=float(steps.max()),
                weakest_step_mm=max(weak,default=0.),intermediates=len(path)-2,
                frames=len(set(raw["frame"][hits])),lanes=len(set(raw["lane"][hits])),
                view_cells=len(set(raw["view_cell"][hits].tolist())),edge_witness_fraction=fraction,
                redundant_edge_fraction=redundant,tangent_agreement=float(tangent[qualify].mean()) if qualify.any() else None,
                score=float(np.exp(-distance/64)/max(1.,stretch)),path=path,witness_hits=sorted(set(display)))


def measure_all(xyz,member,group_nodes,endpoint_pairs,raw,raw_member,observation,graphs_,normal,known,cfg):
    by_source=defaultdict(list)
    for a,b in endpoint_pairs:
        by_source[a].append(b)
    index={g:k for k,g in enumerate(sorted(np.unique(member[member>=0])))}
    n=len(xyz)
    out={}
    for method,(edges,length) in graphs_.items():
        g,starts=terminal_mesh(edges,length,n,member,index)
        for a, others in by_source.items():
            s=n+index[a]
            dist,pred=dijkstra(g,indices=s,limit=cfg["max_path_mm"],return_predecessors=True)
            for b in others:
                path=supported_path(dist,pred,group_nodes[b],starts,s,n,cfg)
                out[a,b,method]=route_measure(xyz,path,raw,raw_member,observation,normal,known)
    return out
