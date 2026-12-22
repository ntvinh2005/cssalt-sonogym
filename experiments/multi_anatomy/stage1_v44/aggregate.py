"""Verify held decisions and export non-identifying summaries only."""
from collections import Counter,defaultdict
from pathlib import Path
import sys,json
import torch
import numpy as np
from .train import ROOT,rt,V431,ARGS,save,digest,verified,score
from .data import OLD
from ..stage1_v43_1.analysis import paired,historical_gate
from ..stage1_v43_1.stages import reference
from ..stage1_v43.real.report import COMPLETE_FRAMES,TRACKED_FRAMES


def read(path):
    return json.loads(path.read_text())


def anatomy():
    receipts=[]
    guards=[]
    packets=[]
    for f in range(5):
        path=ROOT/'sim'/str(f)
        fit=read(path/'completed.json')
        verified(path/f"{fit['selection']}.pt",fit['checkpoint'])
        verified(ROOT/'manifest.json',fit['manifest'])
        packets.append(fit)
        for r in read(path/'outer.json'):
            case=r['case']
            p=path/f'{case}.npz'
            verified(p,r['hash'])
            a=score.arrays(p)
            ref=reference(case)
            seen,fields,correct,_=score.evidence(a,a['levels'],ref)
            v=r['contrasts']['V34']['lumbar']
            assert v['joint']==int(correct[ref['part']<3].sum())
            assert r['contrasts']['V34']['full']['joint']==int(correct.sum())
            guards.append((dict(cohort=r['cohort'],joint=v['joint'],den=v['den']),r['guards']))
            receipts.append(r)
    assert len(receipts)==len(set(r['case'] for r in receipts))==44
    result=dict(legacy=bool(historical_gate(guards)),
        exact=sum(all(v['anchor_ok'] for v in r['guards'].values()) for r in receipts))
    for scope,den in [('lumbar',28138),('full',82788)]:
        result[scope]={}
        for name in ('V431','A','V34'):
            table=[r['contrasts'][name][scope] for r in receipts]
            agg=dict(sum((Counter(t) for t in table),Counter()))
            for k in table[0]:
                agg.setdefault(k,0)
            assert agg['den']==den and agg['joint']-agg['old']==agg['gained']-agg['damaged']
            agg['retention']=agg['retained']/agg['old']
            agg['below20']=sum(t['joint']<.20*t['den'] for t in table)
            agg['worst_net']=min(t['gained']-t['damaged'] for t in table)
            x,y,d=np.array([[t[k] for t in table] for k in ('old','joint','den')])
            ix=np.random.default_rng(43801).integers(44,size=(10000,44))
            agg['pooled_delta_ci']=np.quantile((y-x)[ix].sum(1)/d[ix].sum(1),[.025,.975]).tolist()
            agg['macro']=paired(x/d,y/d)
            result[scope][name]=agg
    assert result['lumbar']['V34']['old']==23272 and result['lumbar']['A']['old']==12343
    result['training']=[dict(step=t['step'],selection=t['selection'],hash=t['checkpoint'],parent=t['initial'],
         inner=[[r['step'],r['counts']['joint'],r['counts']['den'],r['macro']] for r in t['rows']],
         loss=[r['loss'] for r in t['curves']],peak=t['peak'],coverage=t['coverage'],
         parameters=t['parameters'],exposure=t['exposures']) for t in packets]
    save(ROOT/'simulation.json',result)
    print('SIM',result['lumbar']['V34']['joint'],result['full']['V34']['joint'],result['legacy'])


def real():
    _,scans=rt.read_scans(ARGS,torch.device('cpu'))
    lookup={s['entry']['scan']:s for s in scans}
    totals=defaultdict(lambda:np.zeros(4,np.int64))
    paths={'Wide':OLD/'real/fits/wide_replay','V431':V431/'43043/tracked/fits/mixed_f',
           'MT':ROOT/'real/fits/mixed_f'}
    scopes={}
    training=[]
    for f in range(9):
        roles=None
        for arm,root in paths.items():
            p=root/f'fold_{f:02d}'
            info,card=read(p/'fit.json'),read(p/'evaluation.json')
            verified(p/'best.pt',card['checkpoint_sha256'])
            assert card['checkpoint_sha256']==info['checkpoint_sha256']
            assert info['seed']==43043+1009*f and info['roles']['fold']==f
            if roles is None:
                roles=info['roles']
            assert roles==info['roles']
            if arm=='MT':
                training.append(info)
                verified(p/'trace.json',info['trace'])
                assert read(p/'trace.json')['real']==json.loads(json.dumps(rt.real_trace(scans,roles['train'],384,4,info['seed'])))
                assert info['initial']==read(ROOT/'sim'/str(f%5)/'completed.json')['checkpoint']
            file=p/'predictions.npz'
            verified(file,card['predictions_sha256'])
            with np.load(file) as out:
                for r in card['rows']:
                    who,scan,protocol,mode=(r[k] for k in ('subject','scan','protocol','mode'))
                    s=lookup[scan]
                    assert who==roles['test']==s['entry']['subject'] and protocol==s['entry']['protocol']
                    prefix=scan+'__'+mode+'__'
                    frames=out[prefix+'frame']
                    assert len(frames)==len(set(frames))==r['frames']
                    indices={k:i for i,k in enumerate(s['native_frames'])}
                    ix=np.array([indices[k] for k in frames])
                    assert np.isin(ix,s['indices']).all()
                    if mode=='complete':
                        np.testing.assert_array_equal(ix,s['indices'])
                    tensors=[torch.from_numpy(out[prefix+k]) for k in ('depth','mass','none')]
                    assert info['exact'][0]==r['cutoff']
                    counts=rt.events(s['trace'],ix,*tensors).counts(r['cutoff'])
                    np.testing.assert_array_equal(counts,r['counts'])
                    key=arm,who,protocol,mode,scan
                    assert key not in scopes
                    scopes[key]=tuple(frames.tolist())
                    totals[key[:-1]]+=counts
    def group(arm):
        return {k[1:]:v for k,v in scopes.items() if k[0]==arm}
    assert group('MT')==group('Wide')==group('V431')
    result={}
    for p in rt.PROTOCOLS:
        result[p]={}
        for mode,expected in [('complete',COMPLETE_FRAMES[p]),('paired_tracked',TRACKED_FRAMES[p]),
                              ('fallback',COMPLETE_FRAMES[p]-TRACKED_FRAMES[p])]:
            n=sum(len(v) for (_,protocol,m,_),v in group('MT').items() if (p,mode)==(protocol,m))
            assert n==expected
            if not n:
                continue
            people=sorted({i for (i,pr,m,_) in group('MT') if (p,mode)==(pr,m)})
            def values(arm,m=mode):
                return np.stack([totals[arm,i,p,m] for i in people])
            metrics={k:rt.ratios(values(k)) for k in paths}
            per={k:dict(macro=v.mean(0).tolist(),pooled=rt.ratios(values(k).sum(0)).tolist(),
                counts=values(k).sum(0).tolist()) for k,v in metrics.items()}
            stats={k:paired(v[:,2],metrics['MT'][:,2]) for k,v in metrics.items() if k!='MT'}
            if mode=='paired_tracked':
                stats['context_off']=paired(rt.ratios(values('MT','paired_tracked_2d'))[:,2],metrics['MT'][:,2])
            result[p][mode]=dict(frames=n,metrics=per,contrasts=stats)
            if mode=='complete':
                print('REAL',p,stats['Wide'])
    result['training']=dict(hashes=sorted(i['checkpoint_sha256'] for i in training),
        peak=max(i['peak'] for i in training),selected=sorted(i['selection']+1 for i in training),
        exposure=dict(sum((Counter(t['real']) for t in training),Counter())),
        gradient_min=np.min([g for t in training for g in t['gradients']],0).tolist(),
        loss=np.mean([[h['loss'] for h in t['history']] for t in training],0).tolist(),
        validation=np.mean([[h['exact'][1] for h in t['history']] for t in training],0).tolist())
    save(ROOT/'human.json',result)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        {'sim':anatomy,'real':real}[task]()
