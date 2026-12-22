"""Reapply the archived F7 and A2 frozen operating points to public tracked frames."""
from .prepare import source, public_frames, pack, normalize, torch, rec, SurfaceUNet, SimpleNamespace
from .common import *
from workflows.multi_anatomy.stage1_multilane_clouds import image_points,stack
from workflows.multi_anatomy.stage1_model_a_v3 import initialize
from workflows.multi_anatomy.stage1_model_a_v2 import columns

@torch.inference_mode()
def main():
    bank,m=inventory()
    base=DATA/'stage1-3d-landmark-detection-20261204'
    cfg=sealed(base/'model_a_data/protocol.json')
    folder=base/'model_a/F7'
    seal=sealed(folder/'frozen.json')
    verified(base/'model_a_data/protocol.json',seal['protocol_sha256'])
    ma=SurfaceUNet().cuda().eval()
    verified(folder/'checkpoint.pt',seal['checkpoint_sha256'])
    ma.load_state_dict(torch.load(folder/'checkpoint.pt',weights_only=True))
    directory=DATA/'stage1-model-a-v3-20261211'
    a2=sealed(directory/'full_d28_fits.json')['A2']
    ck=directory/'fits/final/A2/checkpoint.pt';verified(ck,a2['checkpoint'])
    wide=initialize('A2',None).eval()
    wide.load_state_dict(torch.load(ck,weights_only=True))
    v3=rec.configuration()
    assert not (set(seal['training_side'])|set(a2['split']['fit']))&m['cases'].keys()
    for i,c in enumerate(sorted(m['cases'])):
        dst=ROOT/'extra'/c
        frames=[t for t in public_frames(source.V/'cases'/c/'acquisitions'/(c+'_raster')/'public') if 'lane_id' in t[0]]
        images=normalize(np.stack([t[1] for t in frames]))
        points=[]
        for start in range(0,len(images),cfg['batch_size']):
            batch=images[start:start+cfg['batch_size']].cuda()
            rows,scores,nones=rec.decode(ma(batch).softmax(1),round(cfg['neighborhood_mm']/cfg['spacing_mm']))
            for j,(r,s,n) in enumerate(zip(rows.cpu().numpy(),scores.cpu().numpy(),nones.cpu().numpy())):
                metadata,_,snapshot=frames[start+j]
                x=np.flatnonzero((s>=seal['threshold'])&(s>n))
                points.append(image_points(snapshot,r[x],x,s[x],metadata))
        np.savez_compressed(dst/'D0.npz',**pack(stack(points)))
        pose={}
        with np.load(V44/'bank'/c/'data.npz') as p:
            pose={k:p[k] for k in rec.PUBLIC_RAY}
        np.testing.assert_array_equal(pose['frame'],[t[0]['frame_sequence'] for t in frames])
        sample=SimpleNamespace(batch=lambda ix:(images[ix].half().float().cuda(),None))
        d=columns(wide,sample,np.arange(len(images)),v3)
        np.savez_compressed(dst/'D1.npz',**pack(rec.raw_cloud(pose,d,a2['threshold'],v3)))
        save(dst/'clouds.json',{k:digest(dst/(k+'.npz')) for k in ['D0','D1']})
        print('Historical detector pair',i+1,flush=True)
if __name__=='__main__':main()
