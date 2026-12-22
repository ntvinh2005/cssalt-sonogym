from .metrics import *
from workflows.multi_anatomy.stage1_landmark_v34_repair import read_map,generate,DONORS
def main():
    bank,_=inventory()
    path=SHARED/'sonogym-v34/repair/actor_seal.json'
    verified(path,score.V34_SEAL)
    card=sealed(path)
    allrows={}
    for fold in range(5):
        v44=V44/'sim'/str(fold);v431=V431/'sim/43043'/str(fold)/'F'
        for case in bank.roster(fold,'test'):
            p=Path(card['maps'][case]); archived,meta=read_map(p.with_suffix('.npz'))
            folder=SHARED/'sonogym-v32/inventory'/p.parents[1].name/case
            base,bcard=read_map(folder/'E0-S1.npz')
            donors=[read_map(folder/(name+'.npz')) for name in DONORS if (folder/(name+'.npz')).exists()]
            lev,*_=generate(base,bcard,donors,card['candidate_generation'])
            np.testing.assert_array_equal(lev,archived['levels'])
            source=Path(bcard['source']['source']); actor=sealed(source/'actor.json')
            recon=Path(actor['reconstruction_dir']); proof=sealed(recon/'actor.json')
            verified(recon/'columns.npz',proof['files']['columns.npz'])
            ray=arrays(recon/'columns.npz')
            pose=bank.public(case)[1]
            np.testing.assert_array_equal(ray['frame'],pose['frame'])
            surface=np.where((ray['confidence']>=proof['threshold'])&(ray['confidence']>ray['none']),ray['row'],255)
            ref,_=score.verified_arrays(DATA/'stage1-model-b-v17-20261211/evaluation'/f'{case}.npz','reference_sha256')
            t=bank._labels(case)['target']
            row={'V34':measure(dict(base,xyz=base['xyz_mm']),lev[0],ref,surface,t)}
            a,l=score.archived_a(PREV/'scratch',case,fold,set(bank.roster(fold,'test'))|set(bank.roster(fold,'validation')),{k:bank.cases[case]['files'][k] for k in ['rays.npz','images.npy']},len(t))
            pred=arrays(PREV/'scratch/measured'/case/'observations.npz')
            row['A']=measure(a,l,ref,rows({k[4:]:v for k,v in pred.items() if k.startswith('raw_')},pose),t)
            for name,folder in [('V431',v431),('V44',v44)]:
                h=next(r['hash'] for r in read(folder/'outer.json') if r['case']==case)
                p=folder/f'{case}.npz';verified(p,h);a=arrays(p)
                row[name]=measure(a,a['levels'],ref,a['surface'],t)
            allrows[case]=row
        print('Shared fold',fold,flush=True)
    assert sum(r['V34']['scopes']['lumbar']['joint'] for r in allrows.values())==23272
    save(ROOT/'shared.json',allrows)
if __name__=='__main__':main()
