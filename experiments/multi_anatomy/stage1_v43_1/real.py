"""Use V43's exact sampler, optimizer, calibration, inference and evaluator."""
from collections import Counter
import sys
from .common import *
from .checks import real_loss

def run(seed,arms):
    assert json.loads((ROOT/'checks.json').read_text())['pass_real']
    bank,_=setup(f'real-{seed}-{arms[0]}')
    roles,scans=load_real()
    cfg=dict(json.loads(ARGS.protocol.read_text())['real'],seed=seed)
    rt.hybrid=SimpleNamespace(SonoFormer=model.Refiner, readout=model.readout)
    rt.simulation_losses=simterms
    for label in arms:
        arm='wide_replay' if label=='wide' else 'mixed_f'
        ARGS.output=ROOT/str(seed)/label
        for row in roles:
            fold=row['fold']
            name=ARGS.output/'fits'/arm/f'fold_{fold:02d}'
            stats=Counter()
            rt.real_loss=lambda m,a,s,b:real_loss(m,a,s,b,.5 if label=='tracked' else 0,stats)
            rt.train_fold(ARGS,cfg,arm,row,bank,scans,DEV)
            if stats:
                save(name/'extra.json',dict(stats))
            fit=json.loads((name/'fit.json').read_text())
            if arm=='mixed_f':
                base=OLD/'real' if seed==43043 else ROOT/str(seed)/'wide'
                wide=json.loads((base/'fits/wide_replay'/name.name/'fit.json').read_text())
                for key in ('roles','seed','trace_sha256','initial_sha256','updates','policy'):
                    assert fit[key]==wide[key],key
            if not (name/'evaluation.json').exists():
                rt.evaluate_fold(ARGS,arm,row,scans,DEV)
            print('COMPLETE',label,fold,fit['updates'],fit['seconds'])

if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2:])
