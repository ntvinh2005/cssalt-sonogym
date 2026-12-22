"""Fixed denominator inference after selection. Adapt V43.1 outer guards."""
from types import SimpleNamespace
from pathlib import Path
import json,sys
import numpy as np
from .train import setup,ROOT,selected,infer,V431,SHARED,score,rt,save,verified
from .data import PREV,BLUE


def run(bank,fold):
    target=ROOT/'sim'/str(fold)
    if (target/'outer.json').exists():
        return
    v34=SHARED/'sonogym-v34/repair'
    verified(v34/'actor_seal.json',score.V34_SEAL)
    official=score.sealed(v34/'actor_seal.json')['maps']
    source=V431/'sim/43043'/str(fold)/'F'
    prior_rows={r['case']:r for r in json.loads((source/'outer.json').read_text())}
    assert set(prior_rows)==set(bank.roster(fold,'test'))
    net,meta=selected(bank,fold)
    verified(target/'trace.json',meta['trace'])
    assert set(r[0] for r in json.loads((target/'trace.json').read_text()))==set(bank.roster(fold))
    rows=[]
    for case in bank.roster(fold,'test'):
        p=target/f'{case}.npz'
        proof=p.with_suffix('.json')
        if proof.is_file():
            receipt=json.loads(proof.read_text())
            assert receipt['checkpoint']==meta['checkpoint']
            verified(p,receipt['hash'])
            a=score.arrays(p)
        else:
            a=infer(bank,case,net,'cuda')
            score.save_arrays(p,a)
            save(proof,dict(checkpoint=meta['checkpoint'],hash=rt.digest(p)))
        ref,card=score.verified_arrays(BLUE/'artifacts/stage1-model-b-v17-20261211/evaluation'/f'{case}.npz','reference_sha256')
        verified(source/f'{case}.npz',prior_rows[case]['hash'])
        earlier=score.arrays(source/f'{case}.npz')
        np.testing.assert_array_equal(a['surface_frame'],earlier['surface_frame'])
        prior=score.evidence(earlier,earlier['levels'],ref)
        blocked=set(bank.roster(fold,'test'))|set(bank.roster(fold,'validation'))
        inputs={k:bank.cases[case]['files'][k] for k in ('images.npy','rays.npz')}
        hard=score.archived_a(PREV/'scratch',case,fold,blocked,inputs,bank.frame_count(case))
        path=Path(official[case]).with_suffix('.npz')
        old,legacy_meta=score.verified_arrays(path)
        hist=score.evidence(dict(old,xyz=old['xyz_mm']),old['levels'][0],ref)
        np.testing.assert_array_equal(hist[-1],ref['E0_fixed_index'])
        contrasts={}
        for key,before in [('V431',prior),('A',score.evidence(*hard,ref)),('V34',hist)]:
            contrasts[key],seen,correct=score.tally(a,a['levels'],ref,before)
        anchor=legacy_meta['records'][0].get('anchor') or {}
        xyz=np.asarray(anchor.get('anchor_xyz') or [np.nan]*3)*[-1.,1.,1.]
        exact=bool(a['anchor_valid'] and anchor.get('valid') and np.array_equal(a['anchor_xyz_world'],xyz)
                   and np.array_equal(a['xyz'],old['xyz_mm']))
        legacy=score.historical_masks(SimpleNamespace(official=v34,legacy=SHARED/'sonogym-v32/inventory'),case,path,ref)
        guards={k:score.preservation(correct,seen,good,measured,ref['part']<3,exact and ok)
                for k,(measured,good,ok) in legacy.items()}
        assert contrasts['V431']['lumbar']['old']==prior_rows[case]['contrasts']['V34']['lumbar']['joint']
        rows.append(dict(case=case,fold=fold,cohort=card['cohort'],hash=rt.digest(p),contrasts=contrasts,
            guards=guards))
    save(target/'outer.json',rows)
    print('SCORED SIM',fold,len(rows))


if __name__=='__main__':
    bank=setup('score')
    for f in map(int,sys.argv[1:]):
        run(bank,f)
