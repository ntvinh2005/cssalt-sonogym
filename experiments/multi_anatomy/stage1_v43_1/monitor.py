"""Track campaign accounting, including crashes and overlap. No login-node computation."""
import argparse, subprocess, json, time
from pathlib import Path
from datetime import datetime

def query(ids):
    fields='JobIDRaw,JobName,State,ExitCode,Start,End,ElapsedRaw,AllocCPUS,AllocTRES,TotalCPU'
    result=subprocess.check_output(['sacct','-X','-j',','.join(ids),'-nP','--format='+fields],text=True)
    rows=[]
    events=[]
    for ln in result.splitlines():
        r=dict(zip(fields.split(','),ln.split('|')))
        if r['JobIDRaw'] not in ids:
            continue
        gpu=sum(int(x.split('=')[1]) for x in r.pop('AllocTRES').split(',') if x.startswith('gres/gpu='))
        cpu=int(r['AllocCPUS'])
        r['gpu']=gpu
        rows.append(r)
        if r['State']!='PENDING' and r['Start']!='Unknown':
            events.extend([(r['Start'],1,cpu,gpu),(r['End'],-1,-cpu,-gpu)])
    cpus=gpus=pc=pg=0
    for t,_,c,g in sorted(events):
        cpus+=c
        gpus+=g
        pc=max(cpus,pc)
        pg=max(gpus,pg)
    assert pg<=2 and pc<=4
    return dict(jobs=rows,peak_cpu=pc,peak_l4=pg,
        allocated_cpu_hours=sum(int(r['ElapsedRaw'])*int(r['AllocCPUS']) for r in rows)/3600,
        allocated_gpu_hours=sum(int(r['ElapsedRaw'])*r['gpu'] for r in rows)/3600)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('ids',nargs='+')
    parser.add_argument('--wait',action='store_true')
    args=parser.parse_args()
    root=Path('artifacts/stage1-v43-1')
    while True:
        summary=query(args.ids)
        (root/'account.json').write_text(json.dumps(summary,indent=2))
        active=[]
        for row in summary['jobs']:
            job=row['JobIDRaw']
            if row['State'] not in ['COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL']:
                active.append(job)
            path=root/(job+'.log')
            lines=path.read_text().splitlines() if path.exists() else []
            print(job,row['State'],row['ElapsedRaw'],sum(s.startswith('COMPLETE ') for s in lines),
                  lines[-1][:100] if lines else '',flush=True)
        if not active or not args.wait:
            break
        time.sleep(60)
