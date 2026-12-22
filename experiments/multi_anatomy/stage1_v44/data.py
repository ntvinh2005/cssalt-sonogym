"""Role-isolated simulator bank and raw tracked acquisition windows."""
from functools import lru_cache
from zipfile import ZipFile
from pathlib import Path
import json
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from ..stage1_v43_1.common import ARGS,OLD,BLUE,SHARED,PREV,FOLDS,Bank,rt,save,DEV
from ..stage1_v43.real.cohort import REBASE,view_labels
from ..stage1_v41.temporal_detector.prepare_context import verified_pose,frame,archive_candidate,evaluation_module
from ..stage1_v39.structure.archives import digest,verified
from .inventory import ROOT
from .network import summary


class Expanded(Bank):
    def __init__(self):
        super().__init__(BLUE,FOLDS,OLD/'simulation_data')
        self.seal=digest(ROOT/'manifest.json')
        manifest=json.loads((ROOT/'manifest.json').read_text())
        assert manifest['folds']==digest(FOLDS)
        self.extra=manifest['cases']
        assert set(self.extra).isdisjoint(self.cases)
        for f in range(5):
            assert len(self.roster(f))==manifest['after'][f]
            assert set(self.roster(f)).isdisjoint(set(self.roster(f,'validation'))|set(self.roster(f,'test')))

    def roster(self,fold,role='fit'):
        original=super().roster(fold,role)
        return original+tuple(sorted(self.extra)) if role=='fit' else original

    @lru_cache(maxsize=40)
    def expanded(self,c):
        folder=ROOT/'bank'/c
        for f,h in self.extra[c]['files'].items():
            verified(folder/f,h)
        with np.load(folder/'data.npz') as pack:
            return dict(pack)

    @lru_cache(maxsize=88)
    def public(self,c):
        if c not in self.extra:
            return super().public(c)
        a=self.expanded(c)
        return np.load(ROOT/'bank'/c/'images.npy',mmap_mode='r'),{k:a[k] for k in ('frame','origin','basis','lane')}

    def _labels(self,c):
        if c not in self.extra:
            return super()._labels(c)
        a=self.expanded(c)
        return {k:a[k] for k in ('target','part','owner')}

    @lru_cache(maxsize=88)
    def summary(self,c):
        x,a=self.public(c)
        return summary(x,a['origin'],a['basis'])


def cover(bank,c):
    """Overlap 16 frames, emit each target once from a central subwindow."""
    n=bank.frame_count(c)
    starts=np.unique(np.minimum(np.arange(0,n-16,16),n-32))
    edges=[0]+[(i+j+32)//2 for i,j in zip(starts,starts[1:])]+[n]
    for i,start in enumerate(starts):
        frames=np.arange(edges[i],edges[i+1])
        yield np.arange(start,start+32),frames-start,frames


def tracked(scans):
    _,ev,tracker,_=evaluation_module(ARGS.v4/'experiments/multi_anatomy/stage1_model_a_v4/vendor/cavalcanti_v3.py',ARGS.external)
    ev.DATA=tracker.DATA=ARGS.data
    manifest=ev.manifest()
    for s in scans:
        if not s['context'].eligible.any():
            continue
        row=s['entry']
        name=row['scan']
        dest=ROOT/'real-data'/name
        path=dest/'complete.json'
        if not path.exists():
            dest.mkdir(parents=True,exist_ok=True)
            archive=archive_candidate(ARGS.data,name+'.raw.zip')
            ev.verify(archive,manifest[name]['raw_md5'])
            raster=ev.Raster(row['modality'])
            with ZipFile(archive) as native:
                members={int(Path(k).stem):k for k in native.namelist() if k.endswith('.png') and Path(k).stem.isdigit()}
                transforms,times,status=verified_pose(tracker,row,raster,native,members)
                assert status=='validated_pose_time'
                n=len(transforms)
                images=np.lib.format.open_memmap(dest/'images.npy',mode='w+',dtype='f2',shape=(n,200,150))
                for i in range(n):
                    images[i]=frame(native,members[i],raster,ev)
                images.flush()
            rot=transforms[:,:3,:3]
            origin=transforms[:,:3,3]+rot@s['trace'].center_mm
            basis=rot@REBASE
            seconds,gap=times
            packet=summary(images,origin,basis,s['trace'].valid.cpu().numpy())
            np.savez(dest/'tracking.npz',origin=origin.astype('f'),basis=basis.astype('f'),
                     interval=np.cumsum(np.r_[0,np.diff(seconds)>gap]),**packet)
            save(path,dict(raw=manifest[name]['raw_md5'],files={f:digest(dest/f) for f in ['images.npy','tracking.npz']}))
        card=json.loads(path.read_text())
        assert card['raw']==manifest[name]['raw_md5']
        for f,h in card['files'].items():
            verified(dest/f,h)
        images=np.load(dest/'images.npy',mmap_mode='r')
        with np.load(dest/'tracking.npz') as a:
            s['packet']=dict(a)
        s['raw']=images
        eligible=np.flatnonzero(s['context'].eligible)
        np.testing.assert_array_equal(images[s['native_frames'][eligible]],s['images'][eligible].cpu().numpy())


def inputs(scan,i):
    assert scan['context'].eligible[i]
    packet=scan['packet']
    center=int(scan['native_frames'][i])
    ids=np.flatnonzero(packet['interval']==packet['interval'][center])
    ids=ids[np.argsort(abs(ids-center),kind='stable')[:32]]
    assert ids[0]==center
    basis=packet['basis'][ids]
    origin=packet['origin'][ids]
    # Relative rotations remain proper for reflected raster bases.
    views=view_labels(origin,Rotation.from_matrix(basis@basis[0].T))
    return dict(image=torch.as_tensor(scan['raw'][ids],device=DEV).float()[:,None],
                valid=scan['trace'].valid.expand(len(ids),-1,-1),origin=torch.as_tensor(origin,device=DEV),
                basis=torch.as_tensor(basis,device=DEV),view_id=torch.as_tensor(views,device=DEV))
