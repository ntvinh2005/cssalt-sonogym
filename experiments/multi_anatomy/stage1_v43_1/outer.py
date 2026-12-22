"""Complete cross-fits after role-zero gates. Preserve raw predictions before guards."""
import json,sys
import numpy as np
from .simulation import train,base,reference
from .common import *
from ..stage1_v42.anatomy.train import historical_gate
from .audit import attribution


def baseline(bank,fold,seed,case,ref,root):
    path=score.arm_path(OLD/'repair/balanced' if seed==43043 else root,seed,fold,'F')
    if seed==43043:
        p=path/'actors'/f'{case}.npz'
        meta=json.loads(p.with_suffix('.json').read_text())
        score.verified(p,meta['actor_sha256'])
        score.verified(path/'selected.pt',meta['checkpoint_sha256'])
        assert meta['inputs']=={k:bank.cases[case]['files'][k] for k in ('images.npy','rays.npz')}
        a=score.arrays(p)
    else:
        net=model.legacy.SonoFormer('F').to(DEV)
        net.load_state_dict(torch.load(path/'selected.pt',map_location=DEV,weights_only=True)['model'])
        score.readout=model.legacy.readout
        a=score.infer(bank,case,net.eval(),'cuda')
        score.save_arrays(root/f'{seed}-{case}.npz',a)
    return score.evidence(a,a['levels'],ref)


def run(arms,seed,limits):
    bank,state=setup(f'outer-{seed}-{arms[0]}')
    root=ROOT/'sim'/str(seed)
    v34=SHARED/'sonogym-v34/repair'
    score.verified(v34/'actor_seal.json',score.V34_SEAL)
    official=score.sealed(v34/'actor_seal.json')['maps']
    control=ROOT/'historical'
    pilot=json.loads((ROOT/'sim/43043/0/F/summary.json').read_text())
    assert max(pilot['checkpoints'],key=lambda r:(r['counts']['joint'],r['macro']))['eligible']
    for fold in range(5):
        if seed!=43043:
            base.losses=balanced
            args=SimpleNamespace(output=control,pilot=False,initial=ARGS.initial,folds=FOLDS,protocol=score.PROTOCOL)
            if not (score.arm_path(control,seed,fold,'F')/'completed.json').exists():
                base.fit(args,json.loads(score.PROTOCOL.read_text()),bank,fold,seed,'F',DEV)
        for arm in arms:
            target=root/str(fold)/arm
            if (target/'outer.json').exists():
                continue
            if not (target/'summary.json').exists():
                train(bank,state,fold,seed,arm,limits,target)
            trace=json.loads((target/'summary.json').read_text())
            chosen=next(r for r in trace['checkpoints'] if r['step']==trace['selection'])
            checkpoint=target/f"step-{chosen['step']}.pt"
            score.verified(checkpoint,chosen['hash'])
            net=model.Refiner('E' if arm=='pool' else 'F',k=1 if arm=='K1' else 3).to(DEV)
            net.load_state_dict(torch.load(checkpoint,map_location=DEV,weights_only=True))
            net.eval()
            rows=[]
            for case in bank.roster(fold,'test'):
                assert all(case!=c for batch in json.loads((target/'trace.json').read_text()) for c,_ in batch)
                score.readout=model.readout
                a=score.infer(bank,case,net,'cuda')
                p=target/f'{case}.npz'
                score.save_arrays(p,a)
                ref,card=score.verified_arrays(BLUE/'artifacts/stage1-model-b-v17-20261211/evaluation'/f'{case}.npz','reference_sha256')
                prior=baseline(bank,fold,seed,case,ref,control)
                blocked=set(bank.roster(fold,'test'))|set(bank.roster(fold,'validation'))
                inputs={k:bank.cases[case]['files'][k] for k in ('images.npy','rays.npz')}
                hard=score.archived_a(PREV/'scratch',case,fold,blocked,inputs,bank.frame_count(case))
                path=Path(official[case]).with_suffix('.npz')
                old,meta=score.verified_arrays(path)
                hist=score.evidence(dict(old,xyz=old['xyz_mm']),old['levels'][0],ref)
                np.testing.assert_array_equal(hist[-1],ref['E0_fixed_index'])
                contrasts={}
                for key,before in [('V43',prior),('A',score.evidence(*hard,ref)),('V34',hist)]:
                    contrasts[key],seen,correct=score.tally(a,a['levels'],ref,before)
                anchor=meta['records'][0].get('anchor') or {}
                xyz=np.asarray(anchor.get('anchor_xyz') or [np.nan]*3)*[-1.,1.,1.]
                exact=bool(a['anchor_valid'] and anchor.get('valid') and np.array_equal(a['anchor_xyz_world'],xyz)
                           and np.array_equal(a['xyz'],old['xyz_mm']))
                legacy=score.historical_masks(SimpleNamespace(official=v34,legacy=SHARED/'sonogym-v32/inventory'),case,path,ref)
                guards={k:score.preservation(correct,seen,good,measured,ref['part']<3,exact and ok)
                        for k,(measured,good,ok) in legacy.items()}
                tags=score.surface_target(bank,case,a).astype(int)
                rows.append(dict(case=case,fold=fold,cohort=card['cohort'],hash=rt.digest(p),contrasts=contrasts,
                    guards=guards,attribution=attribution(tags,a['surface'])))
            save(target/'outer.json',rows)
            print('SCORED',arm,fold,len(rows))


if __name__=='__main__':
    run(sys.argv[2:],int(sys.argv[1]),json.loads(Path(__file__).with_name('lock.json').read_text())['steps'])
