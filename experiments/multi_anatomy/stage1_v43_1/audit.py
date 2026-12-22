"""Archived replay. Match any qualified beam within a radius of two half-mm pixels."""
from collections import Counter
from pathlib import Path
import csv, hashlib, json, os
import numpy as np

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def attribution(t,s):
    y=s.astype(int)
    pos=(t>=0)&(t<200)
    def hits(channel,rank=None):
        valid=(t>=0)&(y[:,:,channel]!=255)
        if rank is not None:
            valid &= (y[:,:,2]>1)==rank
        same=valid&(abs(y[:,:,channel]-t)<=2)
        anyhit=same.copy()
        for i in (-2,-1,1,2):
            v=np.roll(valid,i,1)
            v[:, :i if i>0 else 0]=False
            if i<0: v[:,i:]=False
            anyhit |= v & ((np.roll(y[:,:,channel],i,1)-t)**2+i*i<=4)
        return pos&anyhit,pos&same
    a,x=hits(0)
    b,z=hits(1)
    lower,_=hits(1,True)
    top,_=hits(1,False)
    gain=b&~a
    loss=a&~b
    return Counter({k:int(v.sum()) for k,v in dict(reference=pos,gain=gain,loss=loss,
        gain_accept=gain&z&(y[:,:,0]==255),gain_shift=gain&z&(y[:,:,0]!=255),gain_cross=gain&~z,
        loss_reject=loss&x&(y[:,:,1]==255),loss_shift=loss&x&(y[:,:,1]!=255),loss_cross=loss&~x,
        lower_touch=gain&lower,only_lower_emitted=gain&lower&~top).items()})

if __name__=='__main__':
    old=Path(os.environ['OLD43'])
    receipt={'revision':os.environ['REV'],'hashes':{}}
    for mode,path in [('original',old/'simulation'),('repair',old/'repair/balanced')]:
        p=path/'report/fixed_cases_private.csv'
        receipt['hashes'][mode]=digest(p)
        rows=list(csv.DictReader(p.open()))
        for arm in ['F','A','V34']:
            for seed in sorted({r['seed'] for r in rows if r['arm']==arm}):
                sub=[r for r in rows if r['arm']==arm and r['region']=='lumbar' and r['seed']==seed]
                assert len({r['case'] for r in sub})==len(sub)==44
                receipt[f'{mode}-{arm}-{seed}']=[sum(int(r[k]) for r in sub) for k in
                    ['den','measured','part_correct','side_correct_after_part','joint']]
    total=Counter()
    hashes=[]
    for p in sorted((old/'simulation/seed-43043').glob('fold-*/F/actors/*.npz')):
        label=old/'simulation_data/labels'/p.name
        for f,key in [(p,'actor_sha256'),(label,'labels_sha256')]:
            h=digest(f)
            assert h==json.loads(f.with_suffix('.json').read_text())[key]
            hashes.append(h)
        with np.load(p) as a,np.load(label) as b:
            np.testing.assert_array_equal(a['surface_frame'],b['frame'])
            total.update(attribution(b['target'].astype(int),a['surface']))
    assert len(hashes)==88
    receipt['hashes']['pairs']=hashlib.sha256(''.join(hashes).encode()).hexdigest()
    receipt['attribution']=total
    print(receipt)
    Path('artifacts/stage1-v43-1/replay.json').write_text(json.dumps(receipt,indent=2))
