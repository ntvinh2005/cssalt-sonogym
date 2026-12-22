"""Apply fold-refitted historical surface CNN, nested semantic net and relation head on identical scans."""
from .metrics import *
from ..stage1_v42.lineage import semantic as sem,relations as rel
from workflows.multi_anatomy.stage1_landmark_v12_train import prediction
from workflows.multi_anatomy.stage1_landmark_v11_model import JointAnatomicalModel
import torch

def main():
    bank,m=inventory()
    settings=(*rel.config(),sealed(DATA/'stage1-model-b-v16-1-20261210/protocol.json'),sealed(DATA/'stage1-model-b-v16-0-20261210/protocol.json'))
    for f in range(5):
        src=ROOT/'surface-fit'/str(f);surface=read(src/'result.json')
        verified(src/'checkpoint.pt',surface['checkpoint'])
        folder=ROOT/'canonical/dual'/f'fold-{f}';base=folder/'semantic/all'
        weights=base/'E3/checkpoint.pt';fit=read(base/'fit.json')
        verified(weights,fit['checkpoint_sha256'])
        e2=read(folder/'e2.json')
        roster=set(bank.roster(f))|m['cases'].keys()
        assert set(fit['fit'])==roster==set(surface['fit'])==set(e2['direct_fit'])
        exclude=set(bank.roster(f,'test')+bank.roster(f,'validation'))
        for c,ancestor in e2['source_ancestry'].items():
            assert not set(ancestor['upstream_fit'])&(exclude|{c})
        device=torch.device('cuda');net=JointAnatomicalModel().to(device).eval()
        net.load_state_dict(torch.load(weights,map_location=device,weights_only=True))
        assert not fit['det_influence']
        decoder=dict(decoder=read(sem.V91),decoder_factor=1.)
        result={};dst=ROOT/'composed'/str(f);dst.mkdir(parents=True,exist_ok=True)
        for c in bank.roster(f,'test'):
            x=arrays(src/(c+'.npz'))
            pred=prediction(dict(xyz=x['xyz'],vertex_index=x['vertex']),decoder,net,device)
            a,_=rel.decode_baseline(pred,x,e2,settings)
            ref=score.verified_arrays(DATA/'stage1-model-b-v17-20261211/evaluation'/f'{c}.npz','reference_sha256')[0]
            result[c]=measure(a,a['incumbent_levels'],ref,x['surface'],bank._labels(c)['target'])
            np.savez_compressed(dst/(c+'.npz'),**a)
        save(dst/'score.json',result)
        print('Composed outer fit',f,len(result),flush=True)
if __name__=='__main__':main()
