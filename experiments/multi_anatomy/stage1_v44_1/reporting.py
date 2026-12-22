"""Score matched bins, separating within-stage denominators and pooled versus macro uncertainty."""
from .metrics import *
from .tables import quantities,emit
from ..stage1_v42.lineage.relations import model_raw
from workflows.multi_anatomy.stage1_landmark_v34_repair import read_map
from itertools import combinations
import csv

OUT=Path(__file__).parent
def extra(actor,lev,ref):
    seen,(_,_,_),correct,idx=score.evidence(actor,lev,ref)
    dom=ref['part']<3
    named=seen&dom&(lev[idx.clip(0)]>0)
    true=ref['owner']
    groups=lev[idx[named]]
    pairs=lambda a:int(np.sum(a.astype('int64')*(a-1)//2))
    counts=lambda x: np.unique(x,return_counts=True,axis=0)[1]
    jointly=counts(np.stack([groups,true[named]],1))
    l5=seen&dom&(lev[idx.clip(0)]==5)
    vote=np.bincount(true[l5].astype(int),minlength=6)
    supported=bool(np.any(dom&(true==5)))
    return dict(anonymous=[pairs(jointly),pairs(counts(groups)),pairs(counts(true[dom]))],
        l5=[int(supported and vote[5]>max(vote[:5])),int(supported and l5.any()),int(supported)],
        l5_bin=[int(vote[5]),int(l5.sum()),int((dom&(true==5)).sum())]),correct

def common_actors(bank,folder,case,fold):
    a,_=read_map(Path(folder['maps'][case]).with_suffix('.npz'))
    yield 'V34',dict(a,xyz=a['xyz_mm']),a['levels'][0]
    for key,base in [('A','scratch'),('dual-small','dual')]:
        r=PREV/base;src=r/f'fold-{fold}/outer';card=read(src/'ancestry.json')['cases'][case]
        path=src/'actor'/f'{case}.npz'
        assert not set(card['upstream_fit'])&set(bank.roster(fold,'test')+bank.roster(fold,'validation'))
        verified(path,card['actor_sha256']);a=arrays(path)
        yield key,a,a['incumbent_levels']
    for key,d in [('V431',V431/'sim/43043'/str(fold)/'F'),('V44',V44/'sim'/str(fold))]:
        path=d/f'{case}.npz'
        h=next(c['hash'] for c in read(d/'outer.json') if c['case']==case)
        verified(path,h);a=arrays(path)
        yield key,a,a['levels']
    a=arrays(ROOT/'canonical/dual'/f'fold-{fold}'/f'{case}.npz')
    yield 'dual-expanded',a,a['incumbent_levels']
    a=arrays(ROOT/'composed'/str(fold)/f'{case}.npz')
    yield 'refit-composed',a,a['incumbent_levels']

def describe(rows,extended):
    out=summary(rows)
    total=lambda key:np.sum([r[key] for r in extended],axis=0).astype(int)
    for key in ['anonymous','l5','l5_bin']:
        out[key]=total(key).tolist()
    return out

def paired_diff(x,y,n,g):
    d=np.asarray(x)-np.asarray(y);n=np.asarray(n)
    return dict(net=int(d.sum()),macro=float((d/n).mean()),macro_ci=np.quantile((d/n)[g].mean(1),[.025,.975]).tolist(),
        pooled=float(d.sum()/n.sum()),pooled_ci=np.quantile(d[g].sum(1)/n[g].sum(1),[.025,.975]).tolist(),
        improved=int((d>0).sum()),worse=int((d<0).sum()),tied=int((d==0).sum()))

def main():
    bank,m=inventory();cases=read(ROOT/'shared.json')
    card=sealed(SHARED/'sonogym-v34/repair/actor_seal.json')
    grouped={};masks={};agg={};delta={};donor_effect={}
    for f in range(5):
        d=read(ROOT/'canonical/dual'/f'fold-{f}'/'score.json')
        composite=read(ROOT/'composed'/str(f)/'score.json')
        for c,r in d.items():
            cases[c]['dual-expanded']=r
            cases[c]['refit-composed']=composite[c]
            ref=score.verified_arrays(DATA/'stage1-model-b-v17-20261211/evaluation'/f'{c}.npz','reference_sha256')[0]
            local={};extras={}
            for key,a,level in common_actors(bank,card,c,f):
                if key=='dual-small':
                    obs=arrays(PREV/'dual/measured'/c/'observations.npz')
                    cases[c][key]=measure(a,level,ref,rows(model_raw(obs),bank.public(c)[1]),bank._labels(c)['target'])
                extras[key],local[key]=extra(a,level,ref)
                assert local[key][ref['part']<3].sum()==cases[c][key]['scopes']['lumbar']['joint']
            trunk=Path(card['maps'][c]).parents[1].name
            before=read_map(SHARED/'sonogym-v32/inventory'/trunk/c/'E0-S1.npz')[0]
            old=score.evidence(dict(before,xyz=before['xyz_mm']),before['levels'][0],ref)[2]
            lum=ref['part']<3;new=local['V34']
            donor_effect[c]=[int((old&lum).sum()),int((new&lum).sum()),int((new&~old&lum).sum()),int((old&~new&lum).sum()),int(lum.sum())]
            grouped[c]=extras;masks[c]=(local,lum)
    keys=sorted(next(iter(cases.values())))
    ids=sorted(cases);sample=np.random.default_rng(61).integers(len(ids),size=(10000,len(ids)))
    for k in keys:agg[k]=describe([cases[c][k] for c in ids],[grouped[c][k] for c in ids])
    for a,b in combinations(keys,2):
        entry={}
        for domain in ('lumbar','full'):
            counts=lambda k:[cases[c][k]['scopes'][domain]['joint'] for c in ids]
            n=[cases[c][a]['scopes'][domain]['den'] for c in ids]
            assert sum(n)=={'lumbar':28138,'full':82788}[domain]
            e=paired_diff(counts(a),counts(b),n,sample)
            g=l=0
            for x,lum in masks.values():
                scope=lum if domain=='lumbar' else np.ones_like(lum)
                g+=int((scope&x[a]&~x[b]).sum());l+=int((scope&x[b]&~x[a]).sum())
            assert e['net']==g-l;e.update(gains=g,losses=l);entry[domain]=e
        delta[a+' minus '+b]=entry
    tr=read(ROOT/'exact-score.json');assert set(tr)==set(m['cases'])
    ext=[]
    for c in sorted(tr):
        f=ROOT/'extra'/c;ref=arrays(f/'fixed-exact.npz');a=arrays(f/'frozen-policy.npz')
        ext.append(extra(a,a['levels'],ref)[0])
    expansion=describe(list(tr.values()),ext)
    g=np.random.default_rng(61).integers(len(tr),size=(10000,len(tr)))
    for domain in ('lumbar','full'):
        n=np.array([tr[c]['scopes'][domain]['den'] for c in sorted(tr)])
        v=np.array([tr[c]['scopes'][domain]['joint'] for c in sorted(tr)])
        expansion[domain]['pooled_ci']=np.quantile(v[g].sum(1)/n[g].sum(1),[.025,.975]).tolist()
        expansion[domain]['macro_ci']=np.quantile((v/n)[g].mean(1),[.025,.975]).tolist()
    emit(OUT,dict(shared44={k:[quantities(cases[c][k],grouped[c][k]) for c in ids] for k in keys},
                  additional33={'frozen-transfer':[quantities(tr[c],e) for c,e in zip(sorted(tr),ext,strict=True)]}),sample)
    result=dict(shared=agg,contrasts=delta,expansion=expansion,
        shared_anatomies=len(ids),added_anatomies=len(tr),bootstrap_seed=61,bootstrap_draws=10000)
    old,new,gain,damage,den=np.array([donor_effect[c] for c in ids]).T
    assert new.sum()-old.sum()==gain.sum()-damage.sum()
    result['historical_final_donor_effect']=dict(before=int(old.sum()),after=int(new.sum()),gains=int(gain.sum()),losses=int(damage.sum()),**paired_diff(new,old,den,sample))
    save(OUT/'aggregate.json',result)
if __name__=='__main__':main()
