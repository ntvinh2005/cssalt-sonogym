from pathlib import Path
import json, os, inspect
from types import SimpleNamespace
import torch
from ..stage1_v43.real import train as rt
from ..stage1_v43.simulation_data.bank import Bank
from ..stage1_v43.simulation import score
from ..stage1_v43.repair import losses_balanced as balanced
from ..stage1_v43.hybrid import losses, pool
from . import model

ROOT=Path('artifacts/stage1-v43-1')
OLD,BLUE,SHARED,FOLDS,PREV=[Path(os.environ[key]) for key in ('OLD43','BLUE','SHARED','FOLDS','PREV')]
V40=SHARED/'cssalt-sonogym-v40'
ARGS=SimpleNamespace(v4=SHARED/'cssalt-sonogym-model-a-v4',v40=V40,
    external=BLUE/'experiments/multi_anatomy/cavalcanti_zero_shot',
    data=Path.home()/'sonogym-sim2real/experiments/multi_anatomy/cavalcanti_zero_shot/data',
    historical=BLUE,anatomy_folds=FOLDS,simulator_artifacts=OLD/'simulation_data',
    initial=PREV/'scratch.pt',initial_receipt=PREV/'scratch_receipt.json',
    roles=V40/'artifacts/stage1-v40/model_a_adaptation/cache/manifest.json',
    context=SHARED/'cssalt-sonogym-v41/artifacts/stage1-v41/temporal_detector/context',
    pilot=False,protocol=score.PROTOCOL)
DEV=torch.device('cuda')
def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)
def setup(tag):
    torch.set_num_threads(2)
    torch.manual_seed(43043)
    bank=Bank(BLUE,FOLDS,OLD/'simulation_data')
    for f in range(5):
        sets=[set(bank.roster(f,r)) for r in ['fit','validation','test']]
        assert sum(map(len,sets))==len(set.union(*sets))==44
        state,h=rt.checkpoint(ARGS,bank,f)
    mods=[model,model.legacy,pool,losses,balanced,rt,score,Bank,rt.load,rt.categorical_loss,model.decode,rt.events]
    sources={str(p):rt.digest(p) for p in [Path(inspect.getfile(m)) for m in mods]}
    save(ROOT/(tag+'-runtime.json'),dict(revision=os.environ['REV'],modules=sources,
        job=os.environ['SLURM_JOB_ID'],torch=torch.__version__,gpu=torch.cuda.get_device_name(),init=h))
    return bank,state
def load_real():
    manifest,scans,inventory,_=rt.load(ARGS,DEV)
    roles=rt.matching_roles(manifest,ARGS.roles)
    assert len(roles)==9 and len(scans)==17 and sum(len(s['indices']) for s in scans)==5707
    for r in roles:
        assert len(set([r['test'],r['validation'],*r['train']]))==9 and len(r['train'])==7
    return roles,scans
def simterms(o,t,p,w):
    # Association is trained on candidate locations, not the decoded winner copied onto K slots.
    q=dict(o,xyz=o['candidate_xyz'])
    terms=balanced.simulation_losses(q,t,p,w)
    # Pixel corrections are trained directly by corrected full-distribution likelihood.
    terms['surface']=.5*(losses._categorical(o['base_probability'],t)+losses._categorical(o['probability'],t))+.25*terms['validity']
    return terms
