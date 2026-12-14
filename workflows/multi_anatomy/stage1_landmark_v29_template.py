"""Bounded, partial template assignment on measured anatomical units."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


NULL = 25


def huber(z):
    a = abs(z)
    return np.where(a<=1, .5*a*a, a-.5)


@dataclass
class Units:
    vertices: list
    parents: np.ndarray
    xyz: np.ndarray
    p: np.ndarray
    e: np.ndarray
    extent: np.ndarray
    weight: np.ndarray
    allowed: np.ndarray
    prior_identity: np.ndarray
    edges: list


def describe(groups, pred, local, side, baseline, moves, card, cfg, *, original):
    indices, parent, roots = [], [], []
    for i,(pid,ids) in enumerate(groups):
        if (pid<0 and i not in moves) or len(ids)<cfg["partition"]["min_points"]:
            continue
        pid = moves.get(i,{}).get("target",pid)
        if (pred["semantic"][ids]==3).all():
            continue  # The measured Sacrum mask remains reserved.
        indices.append(ids)
        parent.append(pid)
        roots.append(i)
    p = np.array([pred["probability"][ix].mean(axis=0) for ix in indices]).reshape(-1,4)
    centers = np.array([np.median(local[ix],axis=0) for ix in indices]).reshape(-1,3)
    embeddings = np.array([np.median(pred["embedding"][ix],axis=0) for ix in indices]).reshape(-1,8)
    extents = np.array([np.ptp(np.quantile(local[ix],[.05,.95],axis=0),axis=0) for ix in indices]).reshape(-1,3)
    alternative = cfg["partition"]
    allow = np.zeros((len(indices),25),bool)
    intrinsic = np.full(len(indices),NULL,int)
    from .stage1_landmark_v29_prior import TRACKS
    for i,ix in enumerate(indices):
        old = baseline[ix][0]
        j = roots[i]
        semantic = pred["semantic"][ix[0]]
        viable = {semantic}
        if not original:
            viable.update(k for k in range(3) if p[i,k]>=alternative["alternative_minimum"]
                          and p[i,k]>=alternative["alternative_ratio"]*p[i].max())
        if j in moves:
            viable.add(moves[j]["part"])
        for k,(f,s) in enumerate(TRACKS):
            fraction = (side[ix]==1-s).mean() if s<2 else 0.
            if f in viable and fraction<.75:
                allow[i,k::5] = True
            if (f, s)==(old[0],old[2]) and 1<=old[1]<=5 and np.all(baseline[ix]==old):
                intrinsic[i] = 5*(old[1]-1)+k
    parent = np.array(parent,int)
    counts = np.array([len(x) for x in indices],float)
    weight = np.minimum(1.,np.sqrt(counts/40))
    for k in set(parent):
        same = parent==k
        weight[same] /= max(1.,weight[same].sum())
    weight /= max(weight.sum(),1e-10)
    # A surviving edge is evaluated once, at one substantial representative per parent.
    representative = {k:max(np.flatnonzero(parent==k),key=lambda i:len(indices[i])) for k in set(parent)}
    proposals = []
    for (i,j),probs in zip(card["edges"],card["probabilities"]["learned"],strict=True):
        if i in representative and j in representative:
            values = np.maximum(np.asarray(probs,float),.01)
            evidence = np.minimum(2., np.log(values.max()/values))
            proposals.append((representative[i],representative[j],evidence,float(values.max())))
    forest = []
    component = np.arange(len(indices))
    for i,j,cost,confidence in sorted(proposals,key=lambda q:(-q[3],q[0],q[1])):
        if component[i]!=component[j]:
            component[component==component[j]] = component[i]
            forest.append((i,j,cost))
    return Units(indices,parent,centers,p,embeddings,extents,weight,allow,intrinsic,forest)


def anchor_positions(anchors, landmark, prior, frame, units, cfg):
    candidates = []
    for k,a in enumerate(anchors):
        if a["valid"] and a.get("confidence",0)>=cfg["prior"]["sacrum_minimum_confidence"] and a.get("anchor_xyz"):
            x = np.asarray(a["anchor_xyz"])*np.array([-1,1,1])
            s = float(frame.project(x[None,:])[0][0,0])
            midpoint = s+prior["sacrum_gap_mm"]
            if not any(abs(midpoint-m["s"])<4. for m in candidates):
                candidates.append({"s":midpoint,"anchor":k,"mode":None,
                    "sigma":float(np.hypot(prior["sacrum_gap_mad_mm"], a.get("uncertainty_mm") or 6.)),
                    "anchor_xyz":x})
    modes = landmark.get("hypotheses",[]) if not landmark.get("ambiguous",True) else []
    for mode in sorted(modes,key=lambda h:-h["weight"]):
        members = set(mode["members"])
        paired = next((a for a in candidates if a["anchor"]==mode["sacrum"]),None)
        if paired is None:
            continue
        rows = np.flatnonzero(np.isin(units.parents,list(members)))
        if len(rows)<2:
            continue
        l5 = np.asarray([prior["slots"][20+int(np.argmax(units.p[i,:3]))*2 if
                          np.argmax(units.p[i,:3])<2 else 24]["centroid"][0] for i in rows])
        position = float(np.median(units.xyz[rows,0]-l5))
        if abs(position-paired["s"])<=paired["sigma"]:
            candidates.append({**paired,"s":.5*(position+paired["s"]),"mode":mode["mode"],"members":sorted(members)})
            break
    if len(units.xyz):
        low = float(np.quantile(units.xyz[:,0],.12))
    else:
        low = 0.
    # A no-anchor fit is evaluated as a relative explanation, with no absolute labels emitted.
    null = {"s":low,"anchor":None,"mode":None,"sigma":None,"anchor_xyz":None}
    return candidates[:cfg["solve"]["initializations"]-1]+[null]


def slots(prior, theta):
    spatial = np.asarray([s["centroid"] for s in prior["slots"]]).copy()
    spatial[:,1] *= theta[2]
    level = np.arange(25)//5
    spatial[:,0] += theta[0]+(4-level)*prior["spacing_mm"]*theta[1]+theta[3:8][level]
    spatial[:,2] += theta[8]+[s["sp_depth"] for s in prior["slots"]]
    return spatial


def costs(units, prior, theta, cfg):
    position = slots(prior,theta)
    scales = np.asarray([s["scale"] for s in prior["slots"]])
    level_slot = np.arange(25)
    part = np.array([s["part"] for s in prior["slots"]])
    residual = (units.xyz[:,None]-position)/scales
    geometry = huber(residual).mean(axis=2)
    semantic = -np.log(np.maximum(units.p[:,part],1e-5))
    # Part confidence enters once. Geometry has one shared centroid/extent budget.
    size = np.array([s["extent"] if s["extent"] is not None else [40,50,40] for s in prior["slots"]])
    excess = np.maximum(0.,units.extent[:,None] / np.maximum(size,5.)-1.25)
    geometry = np.maximum(geometry,.2*excess.mean(axis=2))
    active = units.allowed & (abs(residual[:,:,0])<=3.5) & (geometry<=2.8)
    null = cfg["solve"]["null_cost"]
    base = np.column_stack((semantic+geometry, np.full(len(geometry),null)))
    return base,active,{"semantic":semantic,"geometry":geometry,"slots":position,"levels":level_slot//5+1}


def fit_slots(units, prior, theta, start, labels, cfg):
    valid = labels<NULL
    if valid.sum()<2:
        return theta
    settings=cfg["solve"]
    lab = labels[valid]
    lv = lab//5
    x = units.xyz[valid]
    offset = np.array([prior["slots"][k]["centroid"] for k in lab])
    w = units.weight[valid]
    scale = np.array([prior["slots"][k]["scale"] for k in lab])
    # Trust-region IRLS linear update, with a shared L5 prior and restrained deformation.
    a = np.column_stack((np.ones(len(x)),(4-lv)*prior["spacing_mm"],np.eye(5)[lv]))
    y = x[:,0]-offset[:,0]
    coef = np.r_[theta[:2],theta[3:8]]
    support = max(w.sum(),1e-6)
    regularize = support*np.array([1/10**2,4.,*([1/4**2]*5)])*.35
    goal = np.array([start["s"],1.,0.,0.,0.,0.,0.])
    for _ in range(3):
        err = np.abs(a@coef-y)/scale[:,0]
        effective = (w/scale[:,0]**2)*np.minimum(1.,1/np.maximum(err,1e-8))
        coef = np.linalg.solve(a.T@(a*effective[:,None])+np.diag(regularize),
                               a.T@(effective*y)+regularize*goal)
        coef[0] = np.clip(coef[0],start["s"]-settings["translation_mm"],start["s"]+settings["translation_mm"])
        coef[1] = np.clip(coef[1],*settings["axial_scale"])
        coef[2:] = np.clip(coef[2:],-settings["spacing_change_mm"],settings["spacing_change_mm"])
    tv = offset[:,1]
    trans = (np.dot(w*tv,x[:,1])+support*10)/(np.dot(w*tv,tv)+support*10)
    depth = np.clip(np.median(x[:,2]-offset[:,2]-[prior["slots"][k]["sp_depth"] for k in lab]),-8.,8.)
    return np.r_[coef[:2],np.clip(trans,*settings["transverse_scale"]),coef[2:],depth]


def partial(units, base, active, seconds, cfg):
    """Sparse slot-capacity MILP with signed pair marginals and fragment compatibility."""
    if not len(base):
        return np.empty(0,int),{"status":0,"gap":0.,"certified":True,"seconds":0.}
    start = perf_counter()
    variables, objective, integral = {}, [], []
    rr, cc, vv, lower, upper = [], [], [], [], []
    options = [np.r_[np.flatnonzero(row),NULL] for row in active]

    def variable(cost, binary):
        at = len(objective)
        objective.append(float(cost))
        integral.append(int(binary))
        return at

    def constraint(indices, weights, lo, hi):
        rr.extend([len(lower)]*len(indices))
        cc.extend(indices)
        vv.extend(weights)
        lower.append(lo)
        upper.append(hi)

    for i,row in enumerate(options):
        for k in row:
            variables[i,k] = variable(base[i,k]*units.weight[i],True)
        constraint([variables[i,k] for k in row], [1.]*len(row), 1., 1.)
    for k in range(25):
        members = np.flatnonzero(active[:,k])
        if len(members)<2:
            continue
        constraint([variables[i,k] for i in members], [1.]*len(members),0.,3.)
        for j,i in enumerate(members):
            for h in members[:j]:
                dist = abs(units.xyz[i]-units.xyz[h])
                embed = np.linalg.norm(units.e[i]-units.e[h])
                if dist[0]>14 or (dist[1]>18 and dist[2]>12) or (embed>.60 and np.linalg.norm(dist)>12):
                    constraint([variables[i,k],variables[h,k]],[1.,1.],0.,1.)
    edge_weight = cfg["solve"]["edge_cost"]/max(1,len(units.edges))
    for i,j,relationship in units.edges:
        li,lj = np.unique(options[i]//5),np.unique(options[j]//5)
        y = {}
        for a in li:
            for b in lj:
                # Unresolved incurs the same bounded baseline edge cost as ambiguity.
                penalty = .55 if max(a,b)==5 else relationship[b-a+4]
                if max(a,b)<5 and abs(units.xyz[i,0]-units.xyz[j,0])>30:
                    if (a-b)*(units.xyz[i,0]-units.xyz[j,0])>0:
                        penalty += 1.
                y[a,b] = variable(edge_weight*penalty,False)
        for p,levels,node in ((0,li,i),(1,lj,j)):
            for a in levels:
                group = [v for k,v in y.items() if k[p]==a]
                states = [variables[node,k] for k in options[node] if k//5==a]
                constraint(group+states,[1.]*len(group)+[-1.]*len(states),0.,0.)
    matrix = coo_matrix((vv,(rr,cc)),shape=(len(lower),len(objective))).tocsc()
    answer = milp(np.array(objective),integrality=np.asarray(integral),
                  bounds=Bounds(0,1),constraints=LinearConstraint(matrix,lower,upper),
                  options={"time_limit":seconds,"mip_rel_gap":.015})
    sol = np.full(len(base),NULL,int)
    if answer.x is not None:
        for (i,k),v in variables.items():
            if answer.x[v]>.5:
                sol[i]=k
    gap = getattr(answer,"mip_gap",None)
    return sol,{"status":answer.status,"gap":float(gap) if gap is not None and np.isfinite(gap) else None,
                "certified":bool(answer.status==0 and gap is not None and gap<1e-8),
                "incumbent":answer.x is not None,"seconds":perf_counter()-start}


def objective(units, base, evidence, start, theta, labels, cfg):
    support = labels<NULL
    i = np.flatnonzero(support)
    chosen = labels[i]
    semantic = float(np.sum(units.weight[i]*evidence["semantic"][i,chosen]))
    geometry = float(np.sum(units.weight[i]*evidence["geometry"][i,chosen]))
    unresolved = float(np.sum(base[~support,NULL]*units.weight[~support]))
    topology = []
    for a,b,p in units.edges:
        l,m = labels[[a,b]]//5
        cost = .55 if max(l,m)==5 else p[m-l+4]
        if max(l,m)<5 and abs(units.xyz[a,0]-units.xyz[b,0])>30 and (l-m)*(units.xyz[a,0]-units.xyz[b,0])>0:
            cost += 1.
        topology.append(cost)
    topo = cfg["solve"]["edge_cost"]*float(np.mean(topology)) if topology else 0.
    anchor = None
    if start["anchor"] is not None:
        anchor = cfg["solve"]["anchor_cost"]*float(huber((theta[0]+theta[7]-start["s"])/start["sigma"]))
        if start.get("members"):
            # Same landmark agreement is used once per association, irrespective of fragments.
            at = np.isin(units.parents,start["members"])
            local = units.weight[at]
            if local.sum()>0:
                anchor += .20*float(np.average(labels[at]//5!=4,weights=local))
    deformation = float(.15*((theta[1]-1)/.15)**2+.10*((theta[2]-1)/.15)**2
                        +.10*np.mean((theta[3:8]/3.)**2)+.05*(theta[8]/8.)**2)
    return {"semantic":semantic,"geometry":geometry,"instance":"bounded fragment compatibility",
            "null":unresolved,"topology":topo,"anchor":anchor,"deformation":deformation,
            "total":semantic+geometry+unresolved+topo+(anchor or 0.)+deformation}


def register(units, prior, start, cfg):
    theta = np.r_[start["s"],1.,1.,np.zeros(6)]
    winner, history, previous = None, [], None
    for _ in range(cfg["solve"]["iterations"]):
        base, active, evidence = costs(units,prior,theta,cfg)
        labels, trace = partial(units,base,active,cfg["solve"]["seconds"],cfg)
        terms = objective(units,base,evidence,start,theta,labels,cfg)
        history.append({**trace,"energy":terms,"theta":theta})
        if winner is None or terms["total"] < winner["objective"]["total"]:
            winner = {"labels":labels,"theta":theta,"objective":terms,"slots":evidence["slots"],"start":start,
                      "baseline_objective":objective(units,base,evidence,start,theta,units.prior_identity,cfg)}
        if previous is not None and np.array_equal(labels,previous):
            break
        previous = labels
        theta = fit_slots(units,prior,theta,start,labels,cfg)
    return {**winner,"iterations":history}


def choice(winners, units, cfg):
    anchored = [r for r in winners if r["start"]["anchor"] is not None]
    if not anchored:
        return len(winners)-1, False, "No eligible absolute landmark"
    i = min((k for k in range(len(winners)) if winners[k]["start"]["anchor"] is not None),
            key=lambda k:winners[k]["objective"]["total"])
    runner = winners[i]
    if winners[-1]["objective"]["total"]+cfg["solve"]["absolute_margin"]<runner["objective"]["total"]:
        return len(winners)-1,False,"Measured anchor conflicts with the relative fit"
    others = [r for r in anchored if r is not runner]
    for v in others:
        common = (runner["labels"]<NULL)&(v["labels"]<NULL)
        shift = (runner["labels"]//5!=v["labels"]//5)&common
        if units.weight[shift].sum()>.20 and v["objective"]["total"]-runner["objective"]["total"]<cfg["solve"]["absolute_margin"]:
            return i,False,"Competing absolute anchors on shared support"
    return i,True,"Unique qualifying measured anchor"


def decode(units, result, fallback, absolute):
    out = fallback.copy()
    out[out[:,0]<3,1] = 0
    from .stage1_landmark_v29_prior import TRACKS
    for i,k in enumerate(result["labels"]):
        if k!=NULL:
            p,s = TRACKS[k%5]
            out[units.vertices[i]] = p, k//5+1 if absolute else 0, s
    return out
