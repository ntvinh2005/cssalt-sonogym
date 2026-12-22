"""Export case-free training receipts, runtime parity, and elapsed allocation costs."""
from .common import *
from collections import Counter
from datetime import datetime
import csv,sys,subprocess,re

DEST=Path(__file__).parent
def scheduler(jobs):
    fields=['JobIDRaw','JobName','State','ExitCode','ElapsedRaw','AllocCPUS','AllocTRES','Start','End','TotalCPU']
    raw=subprocess.check_output(['sacct','--noheader','-P','-j',','.join(jobs),'--format='+','.join(fields)],text=True)
    records=[];events=[]
    for bits in csv.reader(raw.splitlines(),delimiter='|'):
        r=dict(zip(fields,bits))
        if r['JobIDRaw'] not in jobs:continue
        r['State']=r['State'].split(' by ')[0]
        hours=int(r['ElapsedRaw'])/3600
        days,sep,duration=r['TotalCPU'].rpartition('-')
        seconds=0.
        for clock_part in duration.split(':'):seconds=60*seconds+float(clock_part)
        r['used_cpu_hours']=24*int(days or 0)+seconds/3600
        tres=dict(s.split('=') for s in r['AllocTRES'].split(',') if '=' in s)
        cpus=int(r['AllocCPUS']);gpus=int(tres.get('gres/gpu',0))
        r.update(cpu_hours=cpus*hours,gpu_hours=gpus*hours)
        if hours:
            for edge,delta in [('Start',1),('End',-1)]:
                events.append((datetime.fromisoformat(r[edge]),delta,delta*cpus,delta*gpus))
        log=ROOT/(r['JobIDRaw']+'.log')
        if log.exists():
            first=log.open().readline().split()
            if len(first)>=3 and re.fullmatch('[a-f0-9]{40}',first[0]) and first[1]==r['JobIDRaw']:
                r.update(source_revision=first[0],stage=' '.join(first[2:]),log_sha256=digest(log))
        records.append(r)
    assert set(jobs)=={r['JobIDRaw'] for r in records}
    g=c=pc=pg=0
    for _,_,dc,dg in sorted(events):
        c+=dc;g+=dg;pc=max(pc,c);pg=max(pg,g)
    assert pc<=4 and pg<=2
    return dict(records=records,peak_cpu=pc,peak_l4=pg,used_cpu_hours=sum(r['used_cpu_hours'] for r in records),cpu_hours=sum(r['cpu_hours'] for r in records),gpu_hours=sum(r['gpu_hours'] for r in records))
def main():
    bank,m=inventory()
    a=read(ROOT/'policy-parity.json');b=read(ROOT/'verified-reference.json')
    assert len(a)==16 and len(b)==33
    mismatches=Counter();cases=Counter()
    for dif in a.values():
        for k,v in dif.items():
            cases[k]+=1;mismatches[k]+=sum(v.values()) if isinstance(v,dict) else v
    native=Counter()
    for v in b.values():native.update(v['native_differences'])
    audit=dict(replay_cases=44,replayed_joint=23272,transfer_archive_cases=dict(cases),transfer_archive_mismatches=dict(mismatches),
        physically_rebuilt_references=len(b),identical_initial_fixed=sum(v['fixed_equal'] for v in b.values()),native_label_differences=dict(native),
        max_transform_shift_mm=max(v['max_shift_mm'] for v in b.values()),
        max_transform_rotation_error=max(v['max_rotation_error'] for v in b.values()),
        canonical_training_reference_hash=digest(ROOT/'verified-reference.json'))
    checkpoints=[];folds=[]
    for i in range(5):
        root=ROOT/'canonical/dual'/f'fold-{i}'
        cards=[]
        for p in sorted((root/'semantic').glob('*/fit.json')):
            r=read(p);verified(p.parent/'E3/checkpoint.pt',r['checkpoint_sha256'])
            cards.append(dict(block=p.parent.name,sha256=r['checkpoint_sha256'],fitting_count=len(r['fit']),updates=r['updates'],seed=r['seed']))
        assert len(cards)==5
        e=read(root/'e2.json')
        su=read(ROOT/'surface-fit'/str(i)/'result.json')
        sf=dict((k,su[k]) for k in ['selected','threshold','checkpoint','exposures','counts','updates','seed'])
        sf.update(active=len(su['active']),roster_count=len(su['fit']))
        folds.append(dict(fold=i,jlong=cards,e2_sha256=digest(root/'e2.json'),e2_fitting_count=len(e['direct_fit']),surface=sf,
            test=len(bank.roster(i,'test')),validation=len(bank.roster(i,'validation'))))
    ledger=scheduler(sys.argv[1:])
    save(DEST/'execution.json',dict(folds=folds,checks=audit,slurm=ledger,expanded_roles_sha256=digest(ROOT/'expanded.json'),
        shared_receipt_sha256=digest(ROOT/'shared.json'),expansion_receipt_sha256=digest(ROOT/'exact-score.json')))
if __name__=='__main__':main()
