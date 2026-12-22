"""Build tracked training shards from authenticated V4 acquisition rasters."""
import json,time
import numpy as np
import nibabel as nib
from scipy.spatial import cKDTree
from run_stage1_confirmation import read_jsonl
from workflows.multi_anatomy.stage1_multilane_actor import public_frames
from workflows.multi_anatomy.stage1_landmark_v150 import pose_check
from workflows.multi_anatomy.stage1_multilane_evaluate import exterior_faces,SPACING
from workflows.multi_anatomy.stage1_landmark_v5_data import BONE_CODES,owner_labels,transfer,reject_conflicting_voxels
from workflows.multi_anatomy.stage1_landmark_v6_data import fusion_membership,V5CFG
from workflows.multi_anatomy.stage1_landmark_v81_data import ownership,CODES
from workflows.multi_anatomy.stage1_learned_labels import supervision,BASELINE
from workflows.multi_anatomy.stage1_learned_surface import normalize
from workflows.multi_anatomy.stage1_multilane_clouds import fuse,cortical_peaks
from ..stage1_v43.simulation_data.prepare import ray_cloud
from .inventory import *


def cache(c):
    dest=ROOT/'bank'/c
    receipt=dest/'complete.json'
    if receipt.exists():
        info=json.loads(receipt.read_text())
        for f,h in info['files'].items():
            verified(dest/f,h)
        return info
    dest.mkdir(exist_ok=True,parents=True)
    source=V/'cases'/c
    card=sealed(source/'capture.json')
    for f,h in card['files'].items():
        if '_raster/' in f:
            verified(source/f,h)
    raster=source/'acquisitions'/(c+'_raster')
    priv=raster/'privileged'
    poses=read_jsonl(priv/'annotations.jsonl')
    with np.load(priv/'raw_labels.npz') as data:
        raw=data['raw_labels']
    seg=ROOT/'segments'/c/(c+'.nii.gz')
    verified(seg,json.loads((seg.parent/'receipt.json').read_text())['hash'])
    label=source/'packages'/c/'combined_label_map.nii.gz'
    sim=nib.load(label)
    volume=np.asarray(sim.dataobj,dtype=np.uint8)
    hi=np.array(volume.shape)-1
    u,v=np.meshgrid((np.arange(150)-75)*.5,np.arange(200)*.5)
    cfg=json.loads(BASELINE.read_text())
    rules=json.loads(Path(cfg['echo_rule_source']).read_text())
    tolerance=cfg['oracle_echo_match_depth_pixels']
    obs=[]
    lookup=np.isin(np.arange(256),BONE_CODES)
    for meta,image,snap in public_frames(raster/'public'):
        if 'lane_id' not in meta:
            continue
        i=meta['frame_sequence']
        pose=poses[i]
        if not obs:
            rot=np.asarray(snap.rotation)@np.asarray(pose['human_to_ee_rotation_columns']).T
            offset=np.asarray(snap.position_mm)-rot@(1000*np.array(pose['human_to_ee_position_m']))
        pose_check(meta,pose,snap,rot,offset)
        assert pose['raw_label_archive_index']==i and image.shape==(200,150)
        basis=rot.T@np.asarray(snap.rotation)
        origin=(np.asarray(snap.image_origin_mm)-offset)@rot
        local=(origin+u[...,None]*basis[:,0]+v[...,None]*basis[:,2])/SPACING
        inside=((local>=0)&(local<=hi)).all(2)
        agrees=volume[tuple(np.clip(local,0,hi).astype(int).transpose(2,0,1))]==raw[i]
        hit=lookup[raw[i]]&inside
        depth,_,qualified=cortical_peaks(image,rules)
        matched=hit.any(0)&(qualified&(abs(depth[:,None]-hit.argmax(0))<=tolerance)).any(0)
        target,interface,_=supervision(image,hit,inside,agrees,matched,rules,tolerance)
        obs.append((i,meta['lane_id'],snap.image_origin_mm,snap.rotation,target,interface,matched,normalize(image[None]).numpy()[0].astype(np.float16)))
    frame,lane,origin,basis,target,interface,matched,images=map(np.asarray,zip(*obs))
    assert len(frame)>=32 and np.isfinite(images).all() and (np.diff(frame)>0).all()
    np.testing.assert_allclose(np.linalg.det(basis),1.,atol=1e-4)
    original=V/'banks/fit'/c
    if (original/'seal.json').exists():
        files=sealed(original/'seal.json')['files']
        for name in ['original.npy','rays.npz','targets_original.npy']:
            verified(original/name,files[name])
        np.testing.assert_array_equal(images,np.load(original/'original.npy',mmap_mode='r'))
        np.testing.assert_array_equal(target,np.load(original/'targets_original.npy'))
        with np.load(original/'rays.npz') as packet:
            for k,x in zip(['frame','lane','origin','basis'],[frame,lane,origin,basis]):
                np.testing.assert_allclose(packet[k],x,rtol=0,atol=1e-5)
    pose=dict(frame=frame,lane=lane,origin=origin,basis=basis)
    f,x=np.where(matched)
    y=interface[f,x]
    r2=ray_cloud(pose,f,y,x,np.ones(len(x)))
    r2['level']=raw[frame[f],y,x]
    proposal,valid,boundary,owners=owner_labels(r2,sim,volume,nib.load(seg),
        dict(native_to_base_rotation=rot,native_to_base_translation_mm=offset),raster,V5CFG)
    valid &= np.isin(r2['level'],CODES)
    faces,*_=exterior_faces(volume,np.isin(volume,BONE_CODES))
    tree=cKDTree(faces@rot.T+offset)
    positive=(target>=0)&(target<200)
    f,x=np.where(positive)
    cloud=ray_cloud(pose,f,target[f,x],x,np.ones(len(x)))
    fused=fuse(cloud,1.5)
    membership=fusion_membership(cloud,fused,1.5)
    a,b=(transfer(z,r2,proposal,valid,boundary,owners,tree,V5CFG) for z in (cloud,fused))
    reject_conflicting_voxels(cloud,fused,a,b,1.5)
    ids=ownership(fused,r2,valid,a,b,membership,1.5)[0].astype(int)
    lumbar=(ids>=27)&(ids<=31)
    code=np.where(lumbar&np.isin(b['label'],[0,1,2]),b['label'],np.where(ids==25,3,-1))
    part=np.full(target.shape,-1,np.int8)
    owner=np.zeros_like(part)
    part[f,x]=code[membership]
    owner[f,x]=np.where(lumbar&(code>=0),32-ids,0)[membership]
    assert np.all((owner>=0)&(owner<=5)) and np.all((part<0)|positive)
    np.save(dest/'images.npy',images)
    np.savez(dest/'data.npz',**pose,target=target,part=part,owner=owner)
    info=dict(frames=len(frame),lanes=len(np.unique(lane)),positive=int(positive.sum()),none=int((target==200).sum()),
        unknown=int((target==-100).sum()),parts=[int((part==i).sum()) for i in range(4)],
        levels=[int((owner==i).sum()) for i in range(1,6)],verified_original=(original/'seal.json').exists(),
        capture=digest(source/'capture.json'),volume=digest(label),segmentation=digest(seg),
        files={n:digest(dest/n) for n in ['images.npy','data.npz']})
    save(receipt,info)
    return info


if __name__=='__main__':
    roster=json.loads((ROOT/'inventory.json').read_text())
    bank=Bank(BLUE,FOLDS,OLD/'simulation_data')
    cases={}
    failures=[]
    for i,c in enumerate(roster['eligible']):
        start=time.time()
        try:
            row=cache(c)
        except Exception as e:
            import traceback
            traceback.print_exc()
            failures.append(c)
            if len(failures)>=2 and not cases:
                break
            continue
        cases[c]=row
        print('SHARD',i+1,row['frames'],row['parts'],row['levels'],round(time.time()-start,1))
    if failures:
        raise RuntimeError(f'{len(failures)} failed shards, inspect log before resuming')
    counts=[len(bank.roster(f)) for f in range(5)]
    for f in range(5):
        assert set(cases).isdisjoint(bank.cases)
    assert all(r['positive']>0 for r in cases.values())
    manifest=ROOT/'manifest.json'
    save(manifest,dict(cases=cases,inventory=digest(ROOT/'inventory.json'),folds=digest(FOLDS),before=counts,
                       after=[n+len(cases) for n in counts],revision=os.environ['REV']))
    print('FROZEN',digest(manifest),counts,len(cases),sum(x['frames'] for x in cases.values()))
