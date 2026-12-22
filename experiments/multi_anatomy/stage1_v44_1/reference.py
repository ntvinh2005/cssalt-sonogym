"""Replay the original inside-volume ray mask and per-frame snapshot projection."""
from .prepare import *
from .metrics import measure,rows
from workflows.multi_anatomy.stage1_multilane_clouds import image_points,stack
from ..stage1_v42.lineage.relations import model_raw
def main():
    _,m=inventory();results={};checks={}
    u,v=np.meshgrid((np.arange(150)-75)*.5,np.arange(200)*.5)
    config=read(source.BASELINE);rules=read(Path(config['echo_rule_source']))
    for c,info in sorted(m['cases'].items()):
        folder=ROOT/'extra'/c;src=source.V/'cases'/c;ras=src/'acquisitions'/(c+'_raster')
        g=Geometry.__new__(Geometry)
        g.sim=source.nib.load(src/'packages'/c/'combined_label_map.nii.gz')
        g.seg=source.nib.load(V44/'segments'/c/(c+'.nii.gz'))
        vol=np.asarray(g.sim.dataobj,dtype=np.uint8);bound=np.array(vol.shape)-1
        poses=source.read_jsonl(ras/'privileged/annotations.jsonl')
        raw=np.load(ras/'privileged/raw_labels.npz')['raw_labels']
        iface=[];first=None;max_shift=max_rotation=0.
        for (meta,image,snap),priv,plane in zip(public_frames(ras/'public'),poses,raw,strict=True):
            assert all(meta[k]==priv[k] for k in ('frame_sequence','frame_sha256','session_id'))
            rot=np.asarray(snap.rotation)@np.asarray(priv['human_to_ee_rotation_columns']).T
            off=np.asarray(snap.position_mm)-rot@(1000*np.asarray(priv['human_to_ee_position_m']))
            if first is None:first=(rot,off)
            shift=np.linalg.norm(off-first[1]);rotation_error=np.linalg.norm(rot-first[0])
            assert shift<=.02 and rotation_error<=1e-5, 'Patient-to-base transform drift'
            max_shift=max(max_shift,float(shift));max_rotation=max(max_rotation,float(rotation_error))
            if 'lane_id' not in meta:continue
            basis=rot.T@np.asarray(snap.rotation)
            origin=(np.asarray(snap.image_origin_mm)-off)@rot
            native=(origin+u[...,None]*basis[:,0]+v[...,None]*basis[:,2])/source.SPACING
            inside=((native>=0)&(native<=bound)).all(2)
            hit=np.isin(plane,source.BONE_CODES)&inside
            col=np.flatnonzero(hit.any(0));y=hit.argmax(0)[col]
            depth,conf,q=source.cortical_peaks(image,rules)
            match=q[:,col]&(abs(depth[:,None]-y)<=config['oracle_echo_match_depth_pixels'])
            keep=match.any(0);col=col[keep];y=y[keep]
            s=np.max(np.where(match[:,keep],conf[:,col],0),axis=0)
            iface.append(dict(image_points(snap,y,col,s,meta),level=plane[y,col]))
        rot,off=first
        g.r2=stack(iface,{'level':('u1',())}.items())
        g.proposal,g.valid,g.boundary,g.owners=source.owner_labels(g.r2,g.sim,vol,g.seg,dict(native_to_base_rotation=rot,native_to_base_translation_mm=off),ras,source.V5CFG)
        g.valid &= np.isin(g.r2['level'],source.CODES)
        _,g.mid=anatomy_geometry(vol,g.sim.affine)
        ann=dict(label=g.proposal,level=g.r2['level'],owner_ijk=g.owners)
        side_labels(ann,g.sim.affine,g.mid,source.V5CFG['boundary_side_deadband_mm'])
        pose=arrays(V44/'bank'/c/'data.npz')
        x=g.r2['pixel_col'];f=np.searchsorted(pose['frame'],g.r2['frame'])
        np.testing.assert_array_equal(pose['frame'][f],g.r2['frame'])
        z=pose['target'][f,x];part=g.proposal;side=ann['side'];owner=g.r2['level']
        ok=np.flatnonzero((z>=0)&(z<200)&g.valid&~g.boundary&np.isin(part,[0,1,2,3])&((side>=0)|(part==3)))
        xyz=project(pose,z[ok],x[ok],f[ok]);j=reduction(xyz,owner[ok]*16+part[ok]*4+side[ok]+1)
        k=ok[j];ref=dict(xyz=xyz[j],part=part[k],side=side[k],owner=np.where(part[k]==3,0,32-owner[k]))
        old=arrays(folder/'fixed.npz')
        g.tree=source.cKDTree(source.exterior_faces(vol,np.isin(vol,source.BONE_CODES))[0]@rot.T+off)
        obs=arrays(folder/'dual.npz');raw=model_raw(obs)
        native,_=g.native(raw,rec.fuse(raw,1.5),dict(raw_to_fused=obs['raw_to_fused']))
        labels=arrays(folder/'reference.npz')
        native_delta={k:int(np.count_nonzero(native[k]!=v)) for k,v in labels.items() if k!='vertex'}
        checks[c]=dict(fixed_equal=all(np.array_equal(v,old[k]) for k,v in ref.items()),native_differences=native_delta,bins=len(k),max_shift_mm=max_shift,max_rotation_error=max_rotation)
        np.savez_compressed(folder/'fixed-exact.npz',**ref)
        np.savez_compressed(folder/'native-exact.npz',vertex=obs['vertex'],**{k:native[k] for k in native_delta})
        a=arrays(folder/'frozen-policy.npz');obs=arrays(folder/'D0.npz')
        results[c]=measure(a,a['levels'],ref,rows(model_raw(obs),pose),pose['target'])
        print('Checked physical reference',len(results),checks[c],flush=True)
    save(ROOT/'verified-reference.json',checks);save(ROOT/'exact-score.json',results)
if __name__=='__main__':main()
