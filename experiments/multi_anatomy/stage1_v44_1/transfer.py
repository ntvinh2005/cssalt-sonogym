"""Transfer only the original emitted donor votes. Non-emitted alternatives cannot vote."""
from .frozen import *
from .prepare import pack
from workflows.multi_anatomy import stage1_model_a_v2_actor as ma
from workflows.multi_anatomy import stage1_landmark_v26 as v26
from workflows.multi_anatomy import stage1_landmark_v31_actor as v31

from workflows.multi_anatomy.stage1_landmark_v34_repair import generate,read_map
from workflows.multi_anatomy.stage1_landmark_v17_data import measured
from functools import lru_cache


@lru_cache(None)
def weights():
    device=torch.device('cpu')
    split=sealed(DATA/'stage1-model-b-v11-1-20261207/split.json')
    state=sealed(SHARED/'sonogym-v26/lineage.json')['checkpoints']['final']
    models={k: v26.network(Path(v['path']),v['sha256'],device) for k,v in state['models'].items() if k in ('E3','JLong')}
    assert state['selected']=='E3'
    directory=ma.source(DATA)[2]
    j0=sealed(DATA/'stage1-model-b-v11-1-20261207/models.json')['models']['J1-D16']
    verified(Path(j0['checkpoint']),j0['sha256'])
    jh=load_joint(Path(j0['checkpoint']),device)
    models['Primary']=v26.network(Path(state['models']['E3']['path']),state['models']['E3']['sha256'],torch.device('cuda'))
    return split,models,jh,ma.load_head(directory,'hard')

def donor(obs,name,stage):
    split,models,jh,head=weights()
    d0=name in ('Official-S1','E0-S1')
    geom=dict(xyz=obs['xyz'],vertex_index=obs['vertex'])
    raw=model_raw(obs);ix=obs['raw_to_fused']
    if d0:
        model=jh if name=='Official-S1' else models['JLong']
        pred=prediction(geom,split,model,torch.device('cpu'))
        if name=='Official-S1':
            pred=ma.transfer(pred,pred['embedding'],head,read(ma.GRAPH))[0]
        pred['raw_to_fused']=ix
    else:
        if name=='B2-S1':
            prob,embed,_=v31.predict_model(SHARED/'sonogym-v31','final','B2',12,geom)
        else:
            key={'JLong-S1':'JLong','Primary-S1':'Primary','E3-S1':'E3'}[name]
            model=models[key]
            old_precision=torch.get_float32_matmul_precision()
            try:
                if key=='Primary':torch.set_float32_matmul_precision('high')
                src=prediction(geom,split,model,next(model.parameters()).device)
            finally:
                torch.set_float32_matmul_precision(old_precision)
            prob,embed=src['probability'],src['embedding']
        pred=v31.decode_scene(DATA,SHARED/'sonogym-v31','final',obs['xyz'],ix,prob,embed)
    prior=sealed(SHARED/('sonogym-v30/e0_offsets' if d0 else 'sonogym-v29/priors')/'final.json')
    if name=='Official-S1':
        result=ma.official(pred,raw,ix,DATA,stage)
        x=ma.positions(obs['xyz'],ma.config()[1]); visits=dict(map=ix,lane=raw['lane'],frame=raw['frame'])
        prob=pred['probability'];anchor=ma.sacral_support(x,prob,ma.config()[1])
        graph=dict(nodes=ma.descriptors(x,pred['semantic'],prob,pred['membership'],visits,anchor,ma.config()[1]),anchors=[anchor])
    else:
        graph,decision=numbering(pred,raw,ix,*context(DATA,stage),record_rejections=name!='E0-S1')
        result=decision['arms'][P2]['numbering']
    level,_,side,_=maps(pred,result)
    pred.update(level=level,side=side)
    _,_,_,new=frames(pred,graph,prior,read(V29))['B2']
    side=fill_only(pred['semantic'],new,labels(pred)[:,2])
    return dict(xyz_mm=obs['xyz'],vertex=obs['vertex'],membership=pred['membership'],part=pred['semantic'],side=side,levels=level[None]),dict(mode=name,records=[dict(eligible=True,rank=None,anchor=result['anchor'],id='emitted')])

def run(c,clouds,stage,checkdir=None):
    ds={}
    modes=['E0-S1','Official-S1','JLong-S1','E3-S1','B2-S1','Primary-S1']
    diff={}
    for name in modes:
        value,card=donor(clouds[int(name not in modes[:2])],name,stage)
        ds[name]=(value,card)
    if checkdir is not None:
        for name,(a,m) in ds.items():
            b,_=read_map(checkdir/(name+'.npz'))
            diff[name]={k:int(np.count_nonzero(v!=(b[k][:1] if k=='levels' else b[k]))) if v.shape==(b[k][:1] if k=='levels' else b[k]).shape else -1 for k,v in a.items()}
    base,card=ds['E0-S1'];cfg=sealed(SHARED/'sonogym-v34/repair/actor_seal.json')['candidate_generation']
    levels,_,_=generate(base,card,list(ds.values()),cfg)
    return dict(base,xyz=base['xyz_mm'],levels=levels[0]),diff

def main():
    torch.set_num_threads(1)
    bank,m=inventory()
    old=SHARED/'sonogym-v32/inventory/final'
    # Verify identical frozen donor votes on the historical final (calibration and retrospective) routes.
    parity={}
    for folder in sorted(p for p in old.iterdir() if p.is_dir()):
        base,meta=read_map(folder/'E0-S1.npz')
        c=folder.name
        paths=[Path(sealed(Path(meta['source']['source'])/'actor.json')['reconstruction_dir']),DATA/'stage1-model-a-v3-20261211/reconstruction/A2'/c]
        clouds=[pack(measured(path)[0]) for path in paths]
        a,diff=run(c,clouds,meta['cohort'],folder)
        original=read_map(SHARED/'sonogym-v34/repair/actors/final'/c/'Repair.npz')[0]['levels'][0]
        diff['final_mismatch']=int(np.count_nonzero(original!=a['levels']))
        parity[c]=diff
        save(ROOT/'final-parity.json',parity)
        print('Archived donor parity',len(parity),diff['final_mismatch'],flush=True)
    result={}
    for c in sorted(m['cases']):
        folder=ROOT/'extra'/c
        seals=read(folder/'clouds.json')
        for k,hash in seals.items():verified(folder/(k+'.npz'),hash)
        obs=[arrays(folder/(k+'.npz')) for k in ('D0','D1')]
        a,_=run(c,obs,'retrospective')
        np.savez_compressed(folder/'transfer.npz',**a)
        pose=arrays(V44/'bank'/c/'data.npz')
        verified(folder/'fixed.npz',read(folder/'complete.json')['fixed.npz'])
        result[c]=measure(a,a['levels'],arrays(folder/'fixed.npz'),rows(model_raw(obs[0]),pose),pose['target'])
        save(ROOT/'frozen-transfer.json',result)
        print('Scored frozen transfer',len(result),flush=True)
if __name__=='__main__':main()
