"""Independent fixed-reference construction and observation packing on expansion sweeps."""
from .common import *
import torch
from types import SimpleNamespace
from ..stage1_v44 import cache as source
from ..stage1_v42.lineage import reconstruct as rec,dual
from workflows.multi_anatomy.stage1_learned_surface import SurfaceUNet,normalize
from workflows.multi_anatomy.stage1_model_a_v2_evaluate import Geometry,reduction,anatomy_geometry,side_labels,project
from workflows.multi_anatomy.stage1_multilane_actor import public_frames
from ..stage1_v43_1.common import ARGS

def pack(raw):
    fused=rec.fuse(raw,1.5)
    ix=rec.fusion_membership(raw,fused,1.5)
    n=len(fused['xyz_mm'])
    cf=np.zeros(n,np.float32);np.maximum.at(cf,ix,raw['score'])
    pairs=np.unique(np.column_stack([ix,raw['lane']]),axis=0)
    return dict(xyz=fused['xyz_mm'],vertex=np.arange(n),raw_to_fused=ix,vertex_confidence=cf,vertex_lanes=np.bincount(pairs[:,0],minlength=n),vertex_observations=np.bincount(ix,minlength=n),**{'raw_'+k:v for k,v in raw.items()})

@torch.inference_mode()
def infer(model,images,pose,threshold):
    decoded=[rec.decode(model(torch.as_tensor(x,device='cuda').float()).softmax(1),2) for x in np.array_split(images,(len(images)+15)//16)]
    dec=[torch.cat(items).cpu().numpy() for items in zip(*decoded)]
    return rec.raw_cloud(pose,dec,threshold,rec.configuration())

def main():
    bank,m=inventory()
    state=sealed(DATA/'stage1-model-a-v3-20261211/plan.json')['ancestry']['F7']
    ck=Path(state['checkpoint']);verified(ck,state['sha256']);verified(ck.parent/'frozen.json',state['seal'])
    assert set(state['dependency']).isdisjoint(m['cases'])
    ma=SurfaceUNet().cuda().eval();ma.load_state_dict(torch.load(ck,weights_only=True))
    net,actor,h,weight,_=dual.load_simulator_actor(PREV.parent)
    net.load_state_dict(torch.load(weight,weights_only=True))
    for c,info in sorted(m['cases'].items()):
        dest=ROOT/'extra'/c
        if (dest/'complete.json').exists():continue
        dest.mkdir(parents=True,exist_ok=True)
        src=source.V/'cases'/c
        ras=src/'acquisitions'/(c+'_raster')
        pose=arrays(V44/'bank'/c/'data.npz');verified(V44/'bank'/c/'data.npz',info['files']['data.npz'])
        images=[];frames=[]
        for meta,image,snap in public_frames(ras/'public'):
            if 'lane_id' in meta:
                images.append(image);frames.append(meta['frame_sequence'])
                if len(frames)==1:
                    first=snap
        np.testing.assert_array_equal(pose['frame'],frames)
        images=normalize(np.stack(images)).numpy()
        for mode,model,photos,cut in [('ma0',ma,images,read(ck.parent/'frozen.json')['threshold']),('dual',actor,images.astype(np.float16),.45)]:
            obs=pack(infer(model,photos,{k:pose[k] for k in rec.PUBLIC_RAY},cut))
            np.savez_compressed(dest/(mode+'.npz'),**obs)
        # Reference-only path follows Geometry.__init__ and native(). No actor has access to it.
        label=src/'packages'/c/'combined_label_map.nii.gz'
        seg=V44/'segments'/c/(c+'.nii.gz')
        verified(seg,info['segmentation']);verified(label,info['volume'])
        g=Geometry.__new__(Geometry)
        g.sim=source.nib.load(label);g.seg=source.nib.load(seg)
        vol=np.asarray(g.sim.dataobj,dtype=np.uint8)
        meta=source.read_jsonl(ras/'privileged/annotations.jsonl')[frames[0]]
        rot=np.asarray(first.rotation)@np.asarray(meta['human_to_ee_rotation_columns']).T
        off=np.asarray(first.position_mm)-rot@(1000*np.array(meta['human_to_ee_position_m']))
        raw=np.load(ras/'privileged/raw_labels.npz')['raw_labels']
        # Positive target guarantees a matched first cortical interface. For native transfer
        # include every matched R2 interface, including ambiguous or masked echoes.
        cfg=read(source.BASELINE);rules=read(Path(cfg['echo_rule_source']))
        ff=[];cc=[];yy=[]
        for i,(_,image,_) in enumerate((v for v in public_frames(ras/'public') if 'lane_id' in v[0])):
            plane=raw[frames[i]];hit=np.isin(plane,source.BONE_CODES);y=hit.argmax(0)
            depth,_,q=source.cortical_peaks(image,rules)
            cols=np.flatnonzero(hit.any(0)&(q&(abs(depth[:,None]-y)<=cfg['oracle_echo_match_depth_pixels'])).any(0))
            ff.extend([i]*len(cols));cc.extend(cols);yy.extend(y[cols])
        f,x,y=map(np.asarray,[ff,cc,yy])
        g.r2=source.ray_cloud(pose,f,y,x,np.ones(len(x)))
        g.r2['level']=raw[pose['frame'][f],y,x]
        g.proposal,g.valid,g.boundary,g.owners=source.owner_labels(g.r2,g.sim,vol,g.seg,dict(native_to_base_rotation=rot,native_to_base_translation_mm=off),ras,source.V5CFG)
        g.valid &= np.isin(g.r2['level'],source.CODES)
        _,g.mid=anatomy_geometry(vol,g.sim.affine)
        ann=dict(label=g.proposal,level=g.r2['level'],owner_ijk=g.owners)
        side_labels(ann,g.sim.affine,g.mid,source.V5CFG['boundary_side_deadband_mm'])
        z=pose['target'][f,x];part=g.proposal;side=ann['side'];owner=g.r2['level']
        ok=np.flatnonzero((z>=0)&(z<200)&g.valid&~g.boundary&np.isin(part,[0,1,2,3])&((side>=0)|(part==3)))
        xyz=project(pose,z[ok],x[ok],f[ok]);ix=reduction(xyz,owner[ok].astype(int)*16+part[ok]*4+side[ok]+1)
        j=ok[ix]
        np.savez_compressed(dest/'fixed.npz',xyz=xyz[ix],part=part[j],side=side[j],owner=np.where(part[j]==3,0,32-owner[j]))
        g.tree=source.cKDTree(source.exterior_faces(vol,np.isin(vol,source.BONE_CODES))[0]@rot.T+off)
        obs=arrays(dest/'dual.npz');r={k[4:]:v for k,v in obs.items() if k.startswith('raw_') and k!='raw_to_fused'}
        fu=rec.fuse(r,1.5);native,_=g.native(r,fu,dict(raw_to_fused=obs['raw_to_fused']))
        np.savez_compressed(dest/'reference.npz',vertex=obs['vertex'],**{k:native[k] for k in ['part','side','owner','truth','joint','sacrum','lumbar']})
        save(dest/'complete.json',{p.name:digest(p) for p in dest.glob('*.npz')})
        print('Expansion reference',len(ix),flush=True)
if __name__=='__main__':main()
