"""Aggregate within identity before cluster inference. Private rows stay in artifacts."""
from collections import defaultdict, Counter
import itertools
import numpy as np
from .common import *
from ..stage1_v43.real import report
from ..stage1_v42.anatomy.train import historical_gate


def paired(x,y):
    x,y=np.array(x),np.array(y)
    d=y-x
    rng=np.random.default_rng(43801)
    n=len(d)
    draws=rng.integers(n,size=(10000,n))
    ci=np.quantile(d[draws].mean(1),[.025,.975])
    if n<=15:
        signs=np.array(list(itertools.product((-1,1),repeat=n)))
        p=float((abs(signs@d)>=abs(d.sum())-1e-12).mean())
    else:
        signs=rng.choice([-1,1],size=(100000,n))
        p=float((1+sum(abs(signs@d)>=abs(d.sum())-1e-12))/100001)
    return dict(n=n,old=float(x.mean()),new=float(y.mean()),delta=float(d.mean()),ci=ci.tolist(),
                worst=float(y.min()),worst_delta=float(d.min()),p=p,improved=int((d>0).sum()),worse=int((d<0).sum()))


def real():
    _,scans=rt.read_scans(ARGS,torch.device('cpu'))
    verify={s['entry']['scan']:s for s in scans}
    repeats=[43043,43143,43243] if json.loads((ROOT/'calibration.json').read_text())['repeat'] else [43043]
    totals={}
    ledger={}
    training={}
    for label in ('tracked','direct'):
        for seed in repeats if label=='tracked' else [43043]:
            path=ROOT/str(seed)/label
            link=path/'fits/wide_replay'
            source=(OLD/'real' if seed==43043 else ROOT/str(seed)/'wide')/'fits/wide_replay'
            if not link.exists():
                link.symlink_to(source.resolve(),target_is_directory=True)
            assert link.resolve()==source.resolve()
            data,audit,recovery,_=report.verified_entries(path,verify)
            assert audit['paired_evaluated_folds']==9
            key=label+str(seed)
            ledger[key]=dict(recovered=recovery,frames=audit['matched_frames'])
            extra=Counter()
            fits=[]
            for f in sorted((path/'fits/mixed_f').glob('fold_*/fit.json')):
                r=json.loads(f.read_text())
                fits.append(r)
                if label=='tracked':
                    extra.update(json.loads(f.with_name('extra.json').read_text()))
            ledger[key].update(extra)
            ledger[key].update(centers=sum(f['real_centers'] for f in fits),sim=sum(f['simulator_frames'] for f in fits),
                above90=sum(f['exact'][0]>.9 for f in fits),seconds=sum(f['seconds'] for f in fits))
            training[key]=dict(train_loss=np.mean([[e['losses']['real_surface'] for e in f['history']] for f in fits],0).tolist(),
                calibration=np.mean([[e['exact'][1] for e in f['history']] for f in fits],0).tolist())
            totals[label,seed]=data
    result={}
    for p in rt.PROTOCOLS:
        rows={}
        for mode in ['complete','paired_tracked','paired_tracked_2d','fallback']:
            for label,seeds in [('tracked',repeats),('direct',[43043]),('tracked_first',[43043])]:
                key=label.split('_')[0]
                people=sorted({i for a,i,pr,m in totals[key,43043] if pr==p and m==mode})
                if not people:
                    continue
                def get(arm,view):
                    counts=np.stack([[totals[key,s][arm,i,p,view] for i in people] for s in seeds])
                    macro=np.mean([rt.ratios(c) for c in counts],0)
                    pooled=rt.ratios(counts.sum(1)).mean(0)
                    return macro,pooled
                a,ap=get('wide_replay',mode)
                b,bp=get('mixed_f',mode)
                out=dict(wide=ap.tolist(),candidate=bp.tolist(),prf=b.mean(0).tolist(),paired=paired(a[:,2],b[:,2]))
                if mode=='paired_tracked':
                    off,_=get('mixed_f','paired_tracked_2d')
                    out['on_off']=paired(off[:,2],b[:,2])
                if label=='direct':
                    tracked=np.stack([rt.ratios(totals['tracked',43043]['mixed_f',i,p,mode]) for i in people])
                    out['tracked_minus_direct']=paired(b[:,2],tracked[:,2])
                rows[label+'_'+mode]=out
        result[p]=rows
    save(ROOT/'real-summary.json',dict(protocols=result,ledger=ledger,curves=training,seeds=repeats))
    print('REAL VERIFIED',len(totals))


def sim():
    out={}
    for arm in ['F','G','K1','pool']:
        byseed=[]
        cases=defaultdict(list)
        for seed in [43043,43143,43243]:
            paths=sorted((ROOT/'sim'/str(seed)).glob('*/'+arm+'/outer.json'))
            if not paths:
                continue
            rows=[r for p in paths for r in json.loads(p.read_text())]
            assert len(rows)==len({r['case'] for r in rows})==44
            result={'seed':seed}
            for name in ['V43','A','V34']:
                for scope,den in [('lumbar',28138),('full',82788)]:
                    table=[r['contrasts'][name][scope] for r in rows]
                    agg={k:sum(r[k] for r in table) for k in table[0]}
                    assert agg['den']==den and agg['joint']-agg['old']==agg['gained']-agg['damaged']
                    agg['below20']=sum(r['joint']<.2*r['den'] for r in table)
                    result[name+scope]=agg
            guards=[]
            for r in rows:
                v=r['contrasts']['V34']['lumbar']
                guards.append((dict(cohort=r['cohort'],joint=v['joint'],den=v['den']),r['guards']))
                cases[r['case']].append(r)
            result['guards']=bool(historical_gate(guards))
            result['exact_anchor']=sum(all(v['anchor_ok'] for v in r['guards'].values()) for r in rows)
            result['surface']=dict(sum((Counter(r['attribution']) for r in rows),Counter()))
            byseed.append(result)
        if cases:
            contrasts={}
            for name in ['V43','A','V34']:
                for scope in ['lumbar','full']:
                    def means(field):
                        return [np.mean([r['contrasts'][name][scope][field]/r['contrasts'][name][scope]['den'] for r in group])
                                for group in cases.values()]
                    contrasts[name+scope]=paired(means('old'),means('joint'))
            out[arm]=dict(seeds=byseed,comparisons=contrasts)
    save(ROOT/'sim-summary.json',out)

if __name__=='__main__':
    import sys
    if 'real' in sys.argv:
        real()
    if 'sim' in sys.argv:
        sim()
