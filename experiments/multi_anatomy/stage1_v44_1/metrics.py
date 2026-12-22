from .common import *
from scipy.spatial import cKDTree
from scipy.special import comb
from ..stage1_v43_1.analysis import paired
def rows(raw,pose):
    a=np.full((len(pose['frame']),150),255,np.uint8)
    i=np.searchsorted(pose['frame'],raw['frame'])
    np.testing.assert_array_equal(pose['frame'][i],raw['frame'])
    a[i,raw['pixel_col']]=raw['pixel_row']
    return a

def measure(a,level,ref,surface,target):
    ev=score.evidence(a,level,ref)
    stats=score.tally(a,level,ref,ev)[0]
    seen,(part,owner,side),joint,ix=ev
    lum=ref['part']<3
    pred=np.where(seen,a['part'][ix.clip(0)],4)
    cm=np.bincount(5*ref['part'].astype(int)+np.where(np.isin(pred,[0,1,2,3]),pred,4),minlength=25).reshape(5,5)
    s=surface if surface.ndim==3 else np.stack([surface,surface,np.ones_like(surface)],-1)
    c=score.surface_outcomes(target,s)
    group=a['group'] if 'group' in a else a['membership']
    g=group[ix.clip(0)]
    active=seen&lum&(g>=0)
    both,counts=np.unique(np.stack([g[active],ref['owner'][active]],1),axis=0,return_counts=True)
    pairs=lambda n:int(np.sum(n.astype('int64')*(n-1)//2))
    # Recall denominator includes every pair with the same reference vertebra.
    grouping=[pairs(counts),pairs(np.unique(g[active],return_counts=True)[1]),pairs(np.unique(ref['owner'][lum],return_counts=True)[1])]
    return dict(scopes=stats,confusion=cm.tolist(),group=grouping,surface=[c[k] for k in ['context_accepted_within_1mm','context_qualified_accepted','context_references_within_1mm','references']],
        numbered=int((seen&lum&(level[ix.clip(0)]>0)).sum()),level_correct=int((owner&lum).sum()),
        side_correct=int((side&seen&np.isin(ref['part'],[0,1])).sum()),lateral_support=int((seen&np.isin(ref['part'],[0,1])).sum()))

def summary(rows):
    from collections import Counter
    out={}
    for domain in ['lumbar','full']:
        a=[r['scopes'][domain] for r in rows]
        total={k:sum(v[k] for v in a) for k in a[0]}
        acc=np.array([v['joint']/v['den'] for v in a])
        out[domain]=dict(counts={k:v for k,v in total.items() if k not in ('old','retained','gained','damaged','damage_off_support','damage_on_shared_support','common_support')},macro=float(acc.mean()),below=[int(sum(acc<t)) for t in [.2,.5,.8]])
    cm=np.sum([r['confusion'] for r in rows],axis=0)
    div=lambda a,b:(a/np.maximum(b,1))
    p=div(cm.diagonal(),cm.sum(0))[:4];r=div(cm.diagonal(),cm.sum(1))[:4]
    harmonic=lambda p,r:2*p*r/np.maximum(p+r,1e-10)
    out['classes']=np.stack([p,r,harmonic(p,r)],1).tolist()
    t,n,h,k=np.sum([r['surface'] for r in rows],0)
    out['surface_F1']=harmonic(t/max(1,n),h/max(1,k))
    h,p,r=np.sum([r['group'] for r in rows],0);out['group_PRF']=[h/max(1,p),h/max(1,r),harmonic(h/max(1,p),h/max(1,r))]
    for k in ('numbered','level_correct','side_correct','lateral_support'):out[k]=sum(r[k] for r in rows)
    return out
