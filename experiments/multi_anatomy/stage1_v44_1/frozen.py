"""Replay the historical transferable E0 route through the S1 side assignment."""
from .metrics import *
from ..stage1_v42.lineage.relations import model_raw
from workflows.multi_anatomy.stage1_landmark_v17_actor import context
from workflows.multi_anatomy.stage1_landmark_v12_train import load_joint,prediction
from workflows.multi_anatomy.stage1_model_a_v2_actor import numbering,P2,maps
from workflows.multi_anatomy.stage1_landmark_v29 import frames,labels
from workflows.multi_anatomy.stage1_landmark_v29_data import PROTOCOL as V29
from workflows.multi_anatomy.stage1_landmark_v30 import fill_only
import torch
def actor(obs,net,split,state,prior):
    pred=prediction(dict(xyz=obs['xyz'],vertex_index=obs['vertex']),split,net,torch.device('cpu'))
    graph,dec=numbering(pred,model_raw(obs),obs['raw_to_fused'],*state,record_rejections=True)
    level,_,side,_=maps(pred,dec['arms'][P2]['numbering'])
    pred.update(level=level,side=side)
    _,_,_,proposed=frames(pred,graph,prior,read(V29))['B2']
    s=fill_only(pred['semantic'],proposed,labels(pred)[:,2])
    return dict(xyz=obs['xyz'],part=pred['semantic'],side=s,levels=level,membership=pred['membership'])
def main():
    bank,m=inventory()
    src=DATA/'stage1-model-b-v13-9-20261208/models/J-Long/J1'
    ck=src/'checkpoint.pt';verified(ck,sealed(src/'training.json')['checkpoint_sha256'])
    split=sealed(DATA/'stage1-model-b-v11-1-20261207/split.json')
    assert not set(m['cases'])&set(sealed(src/'training.json')['training'])
    torch.set_num_threads(1);net=load_joint(ck,torch.device('cpu'))
    state=context(DATA,'retrospective');prior=sealed(SHARED/'sonogym-v30/e0_offsets/final.json')
    output={}
    for c,item in sorted(m['cases'].items()):
        folder=ROOT/'extra'/c
        stamp=read(folder/'complete.json');verified(folder/'ma0.npz',stamp['ma0.npz'])
        obs=arrays(folder/'ma0.npz')
        a=actor(obs,net,split,state,prior)
        np.savez_compressed(folder/'E0S1.npz',**a)
        verified(folder/'fixed.npz',stamp['fixed.npz'])
        ref=arrays(folder/'fixed.npz');pose=arrays(V44/'bank'/c/'data.npz')
        output[c]=measure(a,a['levels'],ref,rows(model_raw(obs),pose),pose['target'])
        print('Frozen branch',len(output),flush=True)
    save(ROOT/'frozen.json',output)
if __name__=='__main__':main()
