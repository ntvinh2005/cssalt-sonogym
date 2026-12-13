"""Candidate-independent inference on a finite mixture of anatomical factor trees."""

from collections import defaultdict, deque
from heapq import heappop, heappush

import numpy as np

from .stage1_landmark_v134a_rules import anchor_error
from .stage1_landmark_v19_factors import anchors_for_scene
from .stage1_landmark_v21_factors import family_costs


STATES = np.arange(1,6)
DELTA = STATES[None,:]-STATES[:,None]+4


def normalize(vector):
    vector=np.asarray(vector,dtype=float)
    total=vector.sum()
    if total<=0 or not np.isfinite(total):
        raise ValueError("An anatomical message has empty or nonfinite support")
    return vector/total


def conditional(values):
    out=np.asarray(values)[...,1:]
    return out / out.sum(axis=-1,keepdims=True)


def association(nodes, observations, offsets, anchors, cfg):
    """Assemble alternative L5 nodes before looking at any completed map."""
    candidates=[]
    diagnostic=[]
    for mode,obs in enumerate(observations):
        if obs is None:
            continue
        ds=[]
        for k,a in enumerate(anchors):
            if a.get("valid"):
                diff=np.asarray(a["anchor_xyz"])-obs["endpoints"][1]
                ds.append({"id":k,"residual_mm":diff,"axial_mm":abs(float(diff[0]))})
        by_track=defaultdict(list)
        for i,row in nodes.items():
            if i==cfg.get("excluded_association_node"):
                continue
            costs,_=family_costs({i:5},nodes,obs,offsets,"local")
            cost=costs.get(str(row["part"]))
            if cost is None:
                continue
            track=row["track"] or str(row["part"])
            by_track[track].append((cost,i))
            diagnostic.append({"mode":mode,"node":i,"part":row["part"],"track":track,"cost":cost,
                               "strong":cost<=cfg["anchor_cost_limit"],"s1":ds})
        for track,rows in by_track.items():
            plausible=sorted((c,i) for c,i in rows if c<=cfg["anchor_cost_limit"])[:2]
            for cost,i in plausible:
                candidates.append({"mode":mode,"node":i,"cost":cost,"track":track,
                                   "ambiguity":"competing" if len(plausible)>1 and plausible[-1][0]-plausible[0][0]<=cfg["association_ambiguous_cost_gap"] else "separated",
                                   "confidence":obs.get("confidence",1.),"relative_weight":np.exp(-cost) /
                                   max(1,len(plausible))})
    if not candidates:
        return [],diagnostic
    # One C landmark hypothesis contributes one unary. Normalize by mode before mixing.
    weights={m:sum(r["relative_weight"] for r in candidates if r["mode"]==m)
             for m in {r["mode"] for r in candidates}}
    confidence={m:max(h["confidence"] for h in candidates if h["mode"]==m) for m in weights}
    total=sum(confidence.values())
    for h in candidates:
        h["weight"]=(1-cfg["null_weight"])*h["relative_weight"]*confidence[h["mode"]]/(weights[h["mode"]]*total)
    return candidates,diagnostic


def unary(nodes,anchors,prior,cfg):
    u=cfg["unresolved_prior"]
    a=cfg["shared_absolute_nats"]*.5
    regions=[anchors[i] for i in anchors_for_scene(anchors,2.)]
    weights=[]
    for row in nodes.values():
        factor=np.ones(6)
        if regions:
            residual=np.array([[anchor_error(row["s_common"],level,r,prior["prior"],prior)
                                 for level in STATES] for r in regions])
            # A common measured anchor mixture supplies half the absolute budget.
            score=np.mean(1-2*residual**2/(1+residual**2),axis=0)
            factor[1:]=np.exp(a*max(.1,row["reliability"])*score)
        weights.append(normalize(factor*np.r_[u,np.full(5,(1-u)/5)]))
    return np.asarray(weights)


def pair_matrix(nodes,edge,spacing,cfg):
    i,j=edge["nodes"]
    p=np.asarray(edge["probabilities"],dtype=float)
    log=np.log(np.maximum(p,.001))
    log-=log.max()
    a,b=nodes[i],nodes[j]
    difference=b["s_common"]-a["s_common"]
    if a["track"] and a["track"]==b["track"] and abs(difference)>=.65*spacing:
        log[(np.arange(-4,5)*difference)>0]-=.5
    weight=max(.015,edge["legacy_weight"])*cfg["relative_scale"]
    matrix=np.ones((6,6))
    matrix[1:,1:]=np.exp(weight*log[DELTA])
    return matrix


def strength(edge):
    return max(edge["probabilities"])*np.sqrt(max(.015,edge["legacy_weight"]))


def forests(nodes,edges,number):
    """Deterministic diversified maximum spanning forests. Paths are never multiplied."""
    selected=[]
    repeated=defaultdict(int)
    for _ in range(number):
        parent={i:i for i in nodes}
        def root(i):
            while parent[i]!=i:
                parent[i]=parent[parent[i]]
                i=parent[i]
            return i
        order=sorted(range(len(edges)),key=lambda k:(-strength(edges[k])/(1+repeated[k]),k))
        ids=[]
        for k in order:
            i,j=edges[k]["nodes"]
            p,q=root(i),root(j)
            if p==q:
                continue
            parent[p]=q
            ids.append(k)
            repeated[k]+=1
        if ids and set(ids) not in [set(x) for x in selected]:
            selected.append(ids)
    return selected or [[]]


def assemble(nodes,edges,chosen,matrices,spacing,cfg):
    """Replace a measured two-edge wedge with a three-family factor on a tree."""
    adjacency=defaultdict(list)
    for k in chosen:
        i,j=edges[k]["nodes"]
        adjacency[i].append((j,k))
        adjacency[j].append((i,k))
    used=set()
    factors=[]
    for i in nodes:
        if not nodes[i]["track"]:
            continue
        near=[(j,k) for j,k in adjacency[i] if k not in used and nodes[j]["track"] and
              abs(nodes[i]["s_common"]-nodes[j]["s_common"])<=.35*spacing]
        pair=next(((j,a,k,b) for q,(j,a) in enumerate(near) for k,b in near[q+1:]
                   if len({nodes[t]["track"] for t in (i,j,k)})==3),None)
        if pair is None:
            continue
        j,a,k,b=pair
        m,n=(matrices[v] if edges[v]["nodes"][0]==i else matrices[v].T for v in (a,b))
        phi=m[:,:,None]*n[:,None,:]
        # Group uses part of the local relationship budget. Unresolved states stay neutral.
        mix=cfg["group_same_level_mix"]
        if mix:
            same=np.zeros((5,5,5))
            for h in range(5):
                same[h,h,h]=1.
            phi[1:,1:,1:] = phi[1:,1:,1:]**(1-mix)*np.exp(-mix*(1-same))
        factors.append(((i,j,k),phi))
        used.update((a,b))
    factors.extend((tuple(edges[k]["nodes"]),matrices[k]) for k in chosen if k not in used)
    return factors


class FactorTree:
    def __init__(self,nodes,factors):
        self.nodes=list(nodes)
        self.indices={i:k for k,i in enumerate(self.nodes)}
        self.neighbors={i:[] for i in nodes}
        self.factors={-k-1:(tuple(scope),potential) for k,(scope,potential) in enumerate(factors)}
        for f,(scope,_) in self.factors.items():
            self.neighbors[f]=list(scope)
            for i in scope:
                self.neighbors[i].append(f)
        self.parent={}
        self.order=[]
        for i in nodes:
            if i in self.parent:
                continue
            self.parent[i]=None
            visit=[i]
            for a in visit:
                for b in self.neighbors[a]:
                    if b==self.parent[a]:
                        continue
                    if b in self.parent:
                        raise ValueError("FactorTree received a cycle")
                    self.parent[b]=a
                    visit.append(b)
            self.order.extend(visit)

    def infer(self,likelihood):
        messages={}
        def send(i,j):
            if i not in self.factors:
                m=likelihood[self.indices[i]].copy()
                for k in self.neighbors[i]:
                    if k!=j:
                        m*=messages[k,i]
                return normalize(m)
            scope,phi=self.factors[i]
            joint=phi.copy()
            axes=[]
            for axis,k in enumerate(scope):
                if k!=j:
                    shape=[1]*len(scope)
                    shape[axis]=6
                    joint*=messages[k,i].reshape(shape)
                    axes.append(axis)
            return normalize(joint.sum(axis=tuple(axes)))
        for i in reversed(self.order):
            if (j:=self.parent[i]) is not None:
                messages[i,j]=send(i,j)
        for i in self.order:
            for j in self.neighbors[i]:
                if self.parent.get(j)==i:
                    messages[i,j]=send(i,j)
        values=[]
        for i in self.nodes:
            m=likelihood[self.indices[i]].copy()
            for k in self.neighbors[i]:
                m*=messages[k,i]
            values.append(normalize(m))
        return np.asarray(values)


def routes(nodes,edges,seed):
    graph=defaultdict(list)
    for k,e in enumerate(edges):
        i,j=e["nodes"]
        cost=-np.log(np.clip(strength(e),.01,.99))
        graph[i].append((j,k,cost))
        graph[j].append((i,k,cost))
    if seed is None:
        return {},{}
    distance={seed:0.}
    predecessor={}
    queue=[(0.,seed)]
    while queue:
        d,i=heappop(queue)
        if d!=distance[i]:
            continue
        for j,k,loss in graph[i]:
            if (new:=d+loss)<distance.get(j,np.inf):
                distance[j]=new
                predecessor[j]=(i,k)
                heappush(queue,(new,j))
    paths={seed:[seed]}
    for i in sorted(distance,key=distance.get)[1:]:
        paths[i]=paths[predecessor[i][0]]+[i]
    return paths,predecessor


def single(likelihood,edges,matrices,path,previous,index):
    values=likelihood.copy()
    for i in sorted(path,key=lambda n:len(path[n])):
        if i not in previous:
            continue
        parent,k=previous[i]
        t=matrices[k] if edges[k]["nodes"][0]==parent else matrices[k].T
        values[index[i]]=normalize((values[index[parent]]@t)*likelihood[index[i]])
    return values


def propagate(nodes,edges,anchors,prior,observations,offsets,cfg):
    by_id={i:k for k,i in enumerate(nodes)}
    h,details=association(nodes,observations,offsets,anchors,cfg)
    base=unary(nodes,anchors,prior,cfg)
    spacing=prior["prior"]["spacing"]
    matrices=[pair_matrix(nodes,e,spacing,cfg) for e in edges]
    chosen=forests(nodes,edges,cfg["forest_count"])
    trees=[FactorTree(nodes,assemble(nodes,edges,f,matrices,spacing,cfg)) for f in chosen]
    seed=min(h,key=lambda q:(q["cost"],q["node"]))["node"] if h else None
    paths,previous=routes(nodes,edges,seed)
    unc={"P3":base,"P4":single(base,edges,matrices,paths,previous,by_id),
         "P5":np.mean([t.infer(base) for t in trees],axis=0)}
    def factor(q):
        evidence=base.copy()
        # Positive L5 evidence within the C share of the shared absolute budget.
        i=by_id[q["node"]]
        evidence[i,5]*=np.exp(cfg["shared_absolute_nats"]*.5*q["confidence"]/(1+q["cost"]))
        evidence[i]=normalize(evidence[i])
        return evidence
    mixtures={k:np.zeros_like(base) for k in unc}
    if h:
        path_null=np.zeros_like(base)
        for q in h:
            evidence=factor(q)
            weight=q["weight"]
            mixtures["P3"]+=weight*evidence
            paths_q,previous_q=routes(nodes,edges,q["node"])
            # Align the null and conditioned calculations along the same single path.
            mix=single(evidence,edges,matrices,paths_q,previous_q,by_id)
            null=single(base,edges,matrices,paths_q,previous_q,by_id)
            mixtures["P4"]+=weight*mix
            path_null+=weight*null
            mixtures["P5"]+=weight*np.mean([t.infer(evidence) for t in trees],axis=0)
        unc["P4"]=path_null/(1-cfg["null_weight"])
        for k in ("P3","P4","P5"):
            mixtures[k]+=cfg["null_weight"]*unc[k]
    else:
        mixtures={**unc}
    route_counts={}
    paths_on_forests=defaultdict(set)
    for forest in chosen:
        route,_=routes(nodes,[edges[k] for k in forest],seed)
        for i,p in route.items():
            paths_on_forests[i].add(tuple(p))
    for i in nodes:
        route_counts[i]=len(paths_on_forests[i])
    return {"belief":mixtures,"null":unc,"associations":details,"hypotheses":h,"nodes":list(nodes),
            "paths":paths,"route_counts":route_counts,"forest_edges":chosen,"seed":seed,
            "group_factors":sum(len(scope)==3 for t in trees for scope,_ in t.factors.values())}


def contrasts(state,arm):
    # Conditional level evidence removes finite-domain effects and Sacrum-only preference.
    obs=conditional(state["belief"][arm])
    null=conditional(state["null"][arm])
    effect=obs-null
    info=np.sum(obs*np.log(np.maximum(obs,1e-12)/np.maximum(null,1e-12)),axis=1)
    return effect,info
