"""Expanded, nested J-Long + E2 comparator with an anatomy-independent detector."""
from .metrics import *
from types import SimpleNamespace
import torch
import fcntl
import sys
from ..stage1_v42.lineage import semantic as sem,relations as rel
from ..stage1_v42.lineage.dual import load_simulator_actor
from .prepare import rec

def main():
    torch.set_num_threads(1)
    bank,m=inventory()
    _,_,h,_,_=load_simulator_actor(PREV.parent)
    canonical='exact' in sys.argv[1:]
    base=ROOT/'canonical' if canonical else ROOT
    selected={int(s) for s in sys.argv[1:] if s!='exact'}
    base.mkdir(parents=True,exist_ok=True)
    with (base/'input.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        folds,foldpath=stage(bank,m,h,base,canonical)
    root=base/'dual'
    args=SimpleNamespace(detector='dual',out=base,folds=foldpath,historical=DATA)
    run(bank,h,root,folds,foldpath,args,selected)

def stage(bank,m,h,base,canonical):
    root=base/'dual'
    checks=read(ROOT/'verified-reference.json') if canonical else {}
    for name in ('measured','supervision'):
        (root/name).mkdir(parents=True,exist_ok=True)
        for c in bank.cases:
            path=root/name/c
            if not path.exists():path.symlink_to((PREV/'dual'/name/c).resolve(),target_is_directory=True)
    for c in m['cases']:
        src=ROOT/'extra'/c
        entry=read(src/'complete.json')
        label='native-exact.npz' if canonical else 'reference.npz'
        if canonical:
            assert c in checks
            entry[label]=digest(src/label)
            np.testing.assert_array_equal(arrays(src/label)['vertex'],arrays(src/'dual.npz')['vertex'])
        for f,role,target in [('dual.npz','measured','observations.npz'),(label,'supervision','reference.npz')]:
            verified(src/f,entry[f])
            folder=root/role/c;folder.mkdir(parents=True,exist_ok=True)
            if not (folder/target).exists():(folder/target).symlink_to((src/f).resolve())
        save(root/'measured'/c/'actor.json',dict(observations_sha256=entry['dual.npz'],checkpoint_sha256=h))
        save(root/'supervision'/c/'supervision.json',dict(reference_sha256=entry[label],actor_sha256=entry['dual.npz']))
    folds=sem.roles(FOLDS)
    for f in folds:
        f['fit']=sorted(f['fit']+list(m['cases']))
        assert len(f['fit'])==m['after'][f['fold']] and not set(f['fit'])&(set(f['test'])|set(f['validation']))
    foldpath=base/'expanded.json';save(foldpath,folds)
    return folds,foldpath

def run(bank,h,root,folds,foldpath,args,selected):
    graph=sealed(DATA/'stage1-model-b-v16-1-20261210/protocol.json');solver=sealed(DATA/'stage1-model-b-v16-0-20261210/protocol.json')
    settings=(*rel.config(),graph,solver)
    from itertools import combinations
    # An outer E2 fit consumes four singly omitted J-Long predictions.
    # No downstream learned router needs the doubly/triply omitted fits.
    sem.roles=lambda path:read(path) if path==foldpath else None
    sem.combinations=lambda items,n:combinations(items,n) if n<=1 else ()
    for f in folds:
        i=f['fold'];folder=root/f'fold-{i}';dest=folder/'score.json'
        if (selected and i not in selected) or dest.exists():continue
        args.fold=[i];sem.semantic(args)
        split=sem.blocks(f);record=rel.fit_e2(args,f,split,folder,(),settings)
        assert set(record['direct_fit'])==set(f['fit']) and record['model'] is not None
        save(folder/'e2.json',rel.encode_json(record))
        result={}
        for c in f['test']:
            pred,_,deps,_=rel.sealed_prediction(args,folder,(),c,set(f['test']+f['validation']))
            src=arrays(root/'measured'/c/'observations.npz')
            assert read(root/'measured'/c/'actor.json')['checkpoint_sha256']==h
            a,details=rel.decode_baseline(pred,src,record,settings)
            ref=score.verified_arrays(DATA/'stage1-model-b-v17-20261211/evaluation'/f'{c}.npz','reference_sha256')[0]
            raw=rel.model_raw(src);pose=bank.public(c)[1]
            result[c]=measure(a,a['incumbent_levels'],ref,rows(raw,pose),bank._labels(c)['target'])
            np.savez_compressed(folder/(c+'.npz'),**a)
        save(dest,result);print('Refit scored',i,len(result),flush=True)
if __name__=='__main__':main()
