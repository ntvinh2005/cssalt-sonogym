"""Recompute held semantic confusion on fixed reference points and verify selected checkpoint routing."""
from collections import Counter,defaultdict
import json
import numpy as np
from .common import *
from .stages import reference
from .tiny import metrics
from .analysis import paired
from .audit import attribution
from ..stage1_v43.real import report


def verify():
    bank=Bank(BLUE,FOLDS,OLD/'simulation_data')
    rows=defaultdict(dict)
    output={}
    for seed,arms in [(43043,['F','G','K1','pool']),(43143,['F']),(43243,['F'])]:
        trace={}
        for arm in arms:
            total=np.zeros((5,5),dtype=np.int64)
            counts=Counter()
            joints={}
            lanes=Counter()
            for fold in range(5):
                path=ROOT/'sim'/str(seed)/str(fold)/arm
                summary=json.loads((path/'summary.json').read_text())
                score.verified(path/'trace.json',summary['trace'])
                assert trace.setdefault(fold,summary['trace'])==summary['trace']
                windows=json.loads((path/'trace.json').read_text())
                fit={c for batch in windows for c,i in batch}
                assert fit==set(bank.roster(fold))
                best=max(summary['checkpoints'],key=lambda x:(x['counts']['joint'],x['macro'],-x['step']))
                assert best['step']==summary['selection']
                score.verified(path/f"step-{best['step']}.pt",best['hash'])
                outer=json.loads((path/'outer.json').read_text())
                assert {r['case'] for r in outer}==set(bank.roster(fold,'test'))
                for row in outer:
                    c=row['case']
                    p=path/f'{c}.npz'
                    score.verified(p,row['hash'])
                    a=score.arrays(p)
                    r=reference(c)
                    mask=r['part']<3
                    seen,fields,correct,m=score.evidence(a,a['levels'],r)
                    pred=np.where(seen,a['part'][m.clip(min=0)],4) if len(a['xyz']) else np.full(len(m),4)
                    total+=np.bincount(5*r['part'].astype(int)+pred,minlength=25).reshape(5,5)
                    d=row['contrasts']['V43']['lumbar']
                    assert int((correct&mask).sum())==d['joint'] and mask.sum()==d['den']
                    assert int((correct&mask).sum())-d['old']==d['gained']-d['damaged']
                    assert int(fields[0][mask].sum())==d['part_correct']
                    truth=score.surface_target(bank,c,a).astype(int)
                    counts.update(attribution(truth,a['surface']))
                    lanes.update(anchors=int(a['anchor_valid']),numbered=int((a['levels']>0).sum()),
                        new_links=int((a['levels']==5).any()),rays=int(a['raw_count']))
                    joints[c]=(correct[mask],d['den'])
            assert len(joints)==44 and total.sum()==82788
            output[f'{arm}-{seed}']=dict(semantic_reference_recall=metrics(total)['recall'][:4],
                projected_confusion_including_missing=total.tolist(),surfaces=dict(counts),support=dict(lanes))
            rows[seed][arm]=joints
    contrasts={}
    for other in ('G','K1','pool'):
        a,b=rows[43043][other],rows[43043]['F']
        names=sorted(a)
        paired_scores=paired([a[c][0].mean() for c in names],[b[c][0].mean() for c in names])
        gain=sum(int((b[c][0]&~a[c][0]).sum()) for c in names)
        damage=sum(int((~b[c][0]&a[c][0]).sum()) for c in names)
        contrasts['F_minus_'+other]=dict(gain=gain,damage=damage,net=gain-damage,paired=paired_scores)
    save(ROOT/'independent-check.json',dict(held=output,contrasts=contrasts))
    print('Fixed bins rechecked',len(output))

if __name__=='__main__':
    verify()
