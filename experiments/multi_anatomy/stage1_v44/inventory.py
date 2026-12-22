"""Seal eligible study metadata. Never open clinical records or reserve volumes."""
import os, json, subprocess, time
from pathlib import Path
from ..stage1_v39.structure.archives import verified, sealed, digest
from ..stage1_v43.simulation_data.prepare import derivative_lineage
from ..stage1_v43_1.common import Bank, BLUE, PREV, OLD, FOLDS, save

V=Path(os.environ['V4'])
ROOT=Path('artifacts/stage1-v44')
RT=Path(os.environ['RUNTIME'])
def inventory():
    cohort=sealed(V/'cohort.json')
    parts=sealed(V/'partitions.json')
    meta=sealed(V/'provenance/anatomy_inventory.json')
    index={r['case_id']:r for r in meta['accepted']}
    bank=Bank(BLUE,FOLDS,OLD/'simulation_data')
    previous=json.loads((PREV/'scratch_receipt.json').read_text())
    verified(PREV/'inventory.json',previous['inventory_sha256'])
    inv=json.loads((PREV/'inventory.json').read_text())
    assert not previous['fitted_ancestors'] and set(previous['fitting'])==set(cohort['new_training'])
    source=derivative_lineage(bank,PREV,inv,set(previous['fitting']))
    prior=sealed(BLUE/'artifacts/stage1-model-b-v10-1-20261207/dependency_audit.json')
    forbidden=set(prior['reserved_metadata_only'])|set(bank.cases)|set(parts['held'])
    assert set(cohort['fit_28'])|set(cohort['historical_held'])==set(bank.cases)
    assert set(parts['fitting']).isdisjoint(forbidden)
    unique=set()
    chosen=[]
    for c in sorted(parts['fitting']):
        r=index[c]
        assert not r['reasons']
        keys={r[k] for k in ['ct_sha256','l5_fingerprint','normalized_ct_fingerprint','sacrum_sha256']}
        assert None not in keys and len(keys)==4 and not unique.intersection(keys)
        unique.update(keys)
        assert r['ct_sha256'] not in prior['raw_ct_sha256'] and r['l5_fingerprint'] not in prior['canonical_l5_fingerprints']
        folder=V/'cases'/c
        if not (folder/'capture.sha256').exists():
            continue
        cap=sealed(folder/'capture.json')
        prep=sealed(folder/'preparation.json')
        verified(folder/'preparation.json',cap['preparation_sha256'])
        file=f'privileged/ct_inputs/{c}_0000.nii.gz'
        verified(folder/file,prep['files'][file])
        verified(V/'native'/c/'ct.nii.gz',r['ct_sha256'])
        detail=cap['sessions']['raster']
        print('coverage',detail['valid_raster_samples'],detail['lanes_with_observations'])
        if detail['valid_raster_samples']>=32 and detail['lanes_with_observations']>=2:
            chosen.append(c)
    assert set(previous['fitting'])<=set(chosen)
    save(ROOT/'inventory.json',dict(eligible=chosen,prior=source,ct= digest(V/'provenance/anatomy_inventory.json'),
        folds=digest(FOLDS),cohort=digest(V/'cohort.json'),initial=digest(PREV/'scratch.pt')))
    print('ELIGIBLE CAPTURES',len(chosen))
    return chosen


def segment(cases):
    spine=RT/'external/Spine_Subregions/V1'
    model=spine/'nnUNet_results/nnUNet/3d_fullres/Task005/nnUNetTrainerV2__nnUNetPlansv2.1'
    verified(model/'plans.pkl','cf75b36a5b495866aaf15ccacd6335fff5998d9c2b054638a32832b1f93e5462')
    verified(model/'fold_0/model_final_checkpoint.model','a36759a0e8965192b2a88e874e5a77ad64a6cf011d148c22a93f6a8ee4aad875')
    verified(model/'fold_0/model_final_checkpoint.model.pkl','5067e4b13e224cdadb4b0ef17279cd8300270b3e0f6008145888554dc50de748')
    env=dict(os.environ,nnUNet_raw_data_base=str(spine/'nnUNet_raw'),nnUNet_preprocessed=str(spine/'nnUNet_preprocessed'),RESULTS_FOLDER=str(spine/'nnUNet_results'))
    env.pop('PYTHONPATH',None)
    for i,c in enumerate(cases):
        folder=ROOT/'segments'/c
        if (folder/'receipt.json').exists():
            verified(folder/f'{c}.nii.gz',json.loads((folder/'receipt.json').read_text())['hash'])
            continue
        tmp=folder/'input'
        tmp.mkdir(parents=True,exist_ok=True)
        source=V/'cases'/c/'privileged/ct_inputs'/f'{c}_0000.nii.gz'
        if not (tmp/source.name).exists():
            (tmp/source.name).symlink_to(source)
        start=time.time()
        # SimpleITK rejects even small non-orthogonal sforms. Preserve the
        # physical field with an independent resampling, never relabel the affine.
        import nibabel as nib
        import numpy as np
        from nibabel.processing import resample_from_to
        ct=nib.load(source)
        axes=ct.affine[:3,:3]/nib.affines.voxel_sizes(ct.affine)
        error=float(np.max(abs(axes.T@axes-np.eye(3))))
        corrected=error>1e-6 or any('orthonormal' in f.read_text() for f in folder.glob('*.log'))
        output=folder
        if corrected:
            u,_,v=np.linalg.svd(axes)
            affine=ct.affine.copy()
            affine[:3,:3]=(u@v)*nib.affines.voxel_sizes(ct.affine)
            center=(np.array(ct.shape)-1)/2
            affine[:3,3]+= (ct.affine[:3,:3]-affine[:3,:3])@center
            tmp=folder/'orthogonal'
            tmp.mkdir(exist_ok=True)
            output=folder/'inference'
            nib.save(resample_from_to(ct,(ct.shape,affine),order=1,cval=-1024),tmp/source.name)
        with (folder/(os.environ['SLURM_JOB_ID']+'.log')).open('w') as f:
            subprocess.run([RT/'envs/nnunet-v1-spine-subregions/bin/nnUNet_predict','-i',tmp,'-o',output,'-t','005','-m','3d_fullres','-tr','nnUNetTrainerV2','-p','nnUNetPlansv2.1','-f','0','--num_threads_preprocessing','1','--num_threads_nifti_save','1','-chk','model_final_checkpoint'],check=True,env=env,stdout=f,stderr=subprocess.STDOUT)
        if corrected:
            predicted=nib.load(output/f'{c}.nii.gz')
            nib.save(resample_from_to(predicted,ct,order=0),folder/f'{c}.nii.gz')
        seg=nib.load(folder/f'{c}.nii.gz')
        assert seg.shape==ct.shape and np.allclose(seg.affine,ct.affine,atol=.005)
        save(folder/'receipt.json',dict(orthogonal_resample=corrected,error=error,hash=digest(folder/f'{c}.nii.gz'),source=digest(source)))
        print('SEGMENT',i+1,len(cases),round(time.time()-start,1))

if __name__=='__main__':
    segment(inventory())
