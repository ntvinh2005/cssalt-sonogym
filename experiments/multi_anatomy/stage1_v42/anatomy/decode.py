"""Ordered fragment attachment on measured geometry."""

import numpy as np


def candidate(frag, logits, anchor, gap, step, uncertainty):
    n=len(frag.vertices)
    result=np.zeros(len(frag.xyz),dtype=np.int8)
    if not n or not np.isfinite(anchor):
        return result,0.,0
    edge_logit = np.zeros((n,n,2),dtype=float)
    i,j=np.triu_indices(n,1)
    edge_logit[i,j]=edge_logit[j,i]=logits
    joined = np.logaddexp(0.,-edge_logit[:,:,0])
    cut = np.logaddexp(0.,-edge_logit[:,:,1])
    span = np.clip(step*1.5,26.,58.)
    # Scores are minimized, including costs for leaving a fragment or slot unassigned.
    best=np.full((n+1,6),np.inf)
    prev={}
    best[0,0]=0.
    for i in range(n):
        for k in range(6):
            if best[i,k]+1.10 < best[i+1,k]:
                best[i+1,k]=best[i,k]+1.10
                prev[i+1,k]=(i,k,0)
        for end in range(i+1,min(n,i+12)+1):
            if frag.center[i,0]-frag.center[end-1,0]>span:
                break
            center=float(np.median(frag.center[i:end,0]))
            if not 2. <= anchor-center <= 235.:
                continue
            ii,jj=np.triu_indices(end-i,1)
            pair_cost=float(joined[ii+i,jj+i].mean()) if len(ii) else .30
            boundary=.40*cut[i-1,i] if i else 0.
            for k in range(1,6):
                expected=anchor-gap-(k-1)*step
                spread=np.clip(uncertainty+6.+2.*(k-1),8.,22.)
                physical=.40*(abs(center-expected)/spread)**2
                if abs(center-expected)>2.7*spread:
                    continue
                values=best[i,:k]+.45*np.arange(k-1,-1,-1)
                prior=int(values.argmin())
                score=(values[prior] + (end-i)*pair_cost + boundary + physical)
                if score < best[end,k]:
                    best[end,k]=score
                    prev[end,k]=(i,prior,6-k)
    order=np.argsort(best[n],kind="stable")
    winner=int(order[0])
    runner=float(best[n,order[1]]-best[n,winner]) if np.isfinite(best[n,order[1]]) else 0.
    k,i,used=winner,n,0
    while i:
        before,prior,level=prev[i,k]
        if level:
            for f in frag.vertices[before:i]:
                result[f]=level
            used+=1
        i,k=before,prior
    return result,runner,used


def local(reorganized, baseline, actor, anchor, eligibility=None):
    """Restrict a repair to one contiguous disagreement run with observed flanks."""
    if eligibility is None:
        eligibility={}
    eligibility.update(missing_anchor=int(not np.isfinite(anchor)),disagreement_runs=0,
                       longer_than_three_cells=0,insufficient_flanking_agreement=0,eligible_runs=0)
    if not np.isfinite(anchor):
        return baseline.copy()
    use = np.isin(actor["part"],(0,1,2))
    axial=actor["xyz"][:,0]-anchor
    index=np.floor(axial/12.).astype(int)
    differs=use & (reorganized>0) & (reorganized!=baseline)
    result=baseline.copy()
    potential=[]
    if not differs.any():
        return result
    changed=np.unique(index[differs])
    runs=np.split(changed,np.flatnonzero(np.diff(changed)>1)+1)
    eligibility["disagreement_runs"]=len(runs)
    for body in runs:
        if len(body)>3:
            eligibility["longer_than_three_cells"]+=1
            continue
        flank=[(index==body[0]-1)&use,(index==body[-1]+1)&use]
        if not all(s.any() and ((reorganized[s]>0)&(reorganized[s]==baseline[s])).mean()>=.8 for s in flank):
            eligibility["insufficient_flanking_agreement"]+=1
            continue
        eligibility["eligible_runs"]+=1
        change=differs & np.isin(index,body)
        potential.append((int(change.sum()),int(body[0]),change))
    if potential:
        _,_,take=max(potential,key=lambda r:r[:2])
        result[take]=reorganized[take]
    return result


def incumbent_attachment(actor, base, anchor, gap, step):
    out=base.copy()
    if not np.isfinite(anchor):
        return out
    usable=np.isin(actor["part"],(0,1,2))
    if not np.any(usable & (base==5)):
        return out
    centers={k:float(np.median(actor["xyz"][usable & (base==k),0])) for k in range(1,6)
             if np.count_nonzero(usable & (base==k))>=4}
    possible={k:abs(anchor-gap-x) for k,x in centers.items() if 2<=anchor-x<=70}
    if not possible:
        return out
    attach=min(possible,key=possible.get)
    if possible[attach]>max(10.,.65*step):
        return out
    for k in centers:
        rank=5+k-attach
        out[usable & (base==k)]=rank if rank<=5 else 0
    return out
