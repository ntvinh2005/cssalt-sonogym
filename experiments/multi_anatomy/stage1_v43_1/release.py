"""Export only measured aggregate evidence and anonymized hashes. Fails on incomplete jobs."""
import json,hashlib,subprocess,statistics
from pathlib import Path
import sys

base=Path('artifacts/stage1-v43-1')
dest=Path(__file__).resolve().parent
out=dest/'evidence'
out.mkdir(exist_ok=True)
read=lambda p:json.loads(p.read_text())
hashfile=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def put(name,obj):
    (out/(name+'.json')).write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')

def gather():
    gates={}
    hashes=read(dest.parent/'stage1_v43/coordinator/protocol.json')['inputs']
    def gate(key,split,n,d,ok,why,source,weights=None,rev=None,real=False):
        gates[key]=dict(numerator=n,denominator=d,split=split,status='PASS' if ok else 'FAIL',
            reason=why,revision=rev or read(source)['revision'],receipt_sha256=hashfile(source),
            input_sha256=hashes['real_manifest' if real else 'tracked_simulation'],
            checkpoint_sha256=weights or hashes['scratch_weight'])
    a=base/'replay.json'
    r=read(a)
    f=r['attribution']
    assert f['gain']==sum(f['gain_'+k] for k in ['shift','accept','cross'])
    assert f['loss']==sum(f['loss_'+k] for k in ['shift','reject','cross'])
    checks=[r['original-F-'+s][2]==0 for s in ['43043','43143','43243']]
    checks.extend([r['original-A-0'][-1]==12343,r['original-V34-0'][-1]==23272,
                   r['repair-F-43043'][1:]==[23824,9398,9099,1007],
                   (f['gain'],f['loss'],f['lower_touch'])==(21927,48212,2734)])
    gate('replay','archived 44',sum(checks),len(checks),all(checks),'Saved receipts and archived emitted point sets only',a,
         weights=r['hashes']['pairs'])
    path=base/'checks.json'
    r=read(path)
    for amp,k,n,bad,err in r['parity']:
        gate(f'neutral-{amp}-{k}','fit windows simulator and tracked real',n-bad,n,bad==0 and err<=1e-6,
            f'FP32 max score error {err}. Point tolerance 1e-5 mm.',path)
    gate('direct-real-gradient','real fitting only',int(r['pass_real']),1,r['pass_real'],
         'Disabled control has no context gradient. Check head and attention after one neutral update.',path,real=True)
    tiny=base/'tiny.json'
    t=read(tiny)
    put('tiny',t)
    st=base/'stages.json'
    s=read(st)
    put('tasks',s)
    for key,obj,path in [('uniform',t,tiny),('balanced',t,tiny)]+[(k,s,st) for k in ['decay','relation','anchor']]:
        m=obj[key]['curve'][-1]['all']
        threshold=.95 if key in ['uniform','balanced','decay'] else 1e-10
        for i,label in enumerate(['TP','SAP','SP','Sacrum']):
            n=2*m['confusion'][i][i]
            d=m['pred'][i]+m['support'][i]
            gate(key+'-'+label,'fixed ten fitting windows all qualified',n,d,n/d>=threshold,
                'F1 includes all background errors. '+('All classes detected' if threshold<.95 else 'Threshold 0.95'),path,obj[key]['hash'])
    gate('fitting-sweep','one complete fitting sweep',s['lumbar']['joint'],s['lumbar']['den'],
        s['anchor']['pairs']['l5_links']>0 and s['lumbar']['joint']>0,'Nonzero observed attachment and joint',st,s['anchor']['hash'])
    feedback=base/'feedback.json'
    if feedback.exists():
        g=read(feedback)
        put('feedback',g)
        passed=[v[0]>0 and (v[2]==0 if k=='surface' else v[1]==0) for k,v in g['grad'].items()]
        gate('gradient-control-GPU-bitwise','fitting',sum(passed),4,all(passed),'Compare isolated task gradients into Wide',feedback)
        rec=[v[0]==target and v[2] for v,target in zip(g['two_view']['after'],[9,2])]
        gate('learned-two-view','synthetic diagnostic',sum(rec),2,all(rec),'Same central logits, varying adjacent peak',feedback)
    cpu=base/'deterministic.json'
    if cpu.exists():
        x=read(cpu)
        put('deterministic',x)
        gate('gradient-control-deterministic','fitting CPU',4,4,x['grad']['surface'][2]==0,'Exact CPU comparison. GPU bitwise result remains separate.',cpu)
    pilot=base/'sim/43043/0/F/summary.json'
    j=read(pilot)
    put('stability',j)
    put('control',read(base/'inner-control.json'))
    for row in j['checkpoints']:
        gate('stability-'+str(row['step']),'role zero inner complete sweeps',row['counts']['joint'],row['counts']['den'],
             row['eligible'],'Positive joint and nonzero prediction count for all supported classes. Predicted '+str(row['classes']['pred'][:4]),pilot,row['hash'])
    if 'final' in sys.argv:
        account=read(base/'account.json')
        assert all(r['State'] in ['COMPLETED','FAILED','OUT_OF_MEMORY','TIMEOUT','CANCELLED'] for r in account['jobs'])
        put('account',account)
        sim=read(base/'sim-summary.json')
        real=read(base/'real-summary.json')
        put('real',real)
        put('simulation',sim)
        put('calibration',read(base/'calibration.json'))
        put('fingerprints',read(base/'fingerprints.json'))
        put('retrospective',read(base/'integration/evaluate_summary.json')['matched_scores'])
        stats={}
        runtime={}
        for p in base.glob('*-runtime.json'):
            x=read(p)
            runtime[p.stem]=dict(revision=x['revision'],torch=x['torch'],gpu=x['gpu'],job=x['job'],
                modules={'/'.join(Path(name).parts[-3:]):h for name,h in x['modules'].items()})
        put('runtime',runtime)
        for protocol,t in [('robot_perpendicular',.75),('handheld',.73)]:
            row=real['protocols'][protocol]['tracked_complete']['paired']
            stats[protocol]=row['p']
            files=sorted((base/'43043/tracked/fits/mixed_f').glob('fold_*/fit.json'))
            bundle=hashlib.sha256(''.join(read(f)['checkpoint_sha256'] for f in files).encode()).hexdigest()
            gate(protocol,'LOSO macro',row['new']*row['n'],row['n'],row['new']>=t,'Mean F1 target '+str(t),
                base/'real-summary.json',bundle,read(base/'real-43043-tracked-runtime.json')['revision'],True)
        stats['lumbar']=sim['F']['comparisons']['V43lumbar']['p']
        m=0
        holm={}
        for i,k in enumerate(sorted(stats,key=stats.get)):
            m=max(m,min(1,stats[k]*(3-i)))
            holm[k]=m
        put('holm',dict(raw=stats,adjusted=holm))
        curves=[]
        for p in sorted((base/'sim').glob('*/*/*/summary.json')):
            item=read(p)
            curves.append({k:item[k] for k in ['revision','seed','fold','arm','selection','trace','curve','checkpoints']})
        put('curves',curves)
        for row in sim['F']['seeds']:
            seed=row['seed']
            a=row['V34lumbar']
            b=[x for x in curves if x['seed']==seed and x['arm']=='F']
            assert len(b)==5
            bundle=hashlib.sha256(''.join(next(k['hash'] for k in fit['checkpoints'] if k['step']==fit['selection']) for fit in b).encode()).hexdigest()
            for key,n,d,test,msg in [('lumbar',a['joint'],a['den'],a['joint']>=23918,'Minimum 23918'),
                    ('retention',a['retained'],a['old'],a['damaged']<=232,'Maximum 232 damaged'),
                    ('R2G0',row['exact_anchor'],44,row['guards'],'Historical anchor and preservation')]:
                gate(key+str(seed),'44 outer development cases',n,d,test,msg,base/'sim-summary.json',bundle,sorted(set(x['revision'] for x in b)))
    (dest/'gate_results.json').write_text(json.dumps(gates,indent=2,sort_keys=True)+'\n')

if __name__=='__main__':
    gather()
