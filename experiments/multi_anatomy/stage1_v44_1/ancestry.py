"""Separate documented study-level exclusions from patient-level identification."""
from .common import *


def main():
    bank,m=inventory();added=set(m['cases'])
    provenance=SHARED/'cssalt-sonogym-model-a-v4/artifacts/model-a-v4/provenance/anatomy_inventory.json'
    prior=DATA/'stage1-model-b-v10-1-20261207/dependency_audit.json'
    old=sealed(prior)
    meta={v['case_id']:v for v in sealed(provenance)['accepted']}
    v26=SHARED/'sonogym-v26/lineage.json';lineage=sealed(v26);stage=lineage['checkpoints']['final']
    components={}
    def record(name,p,ids):
        sealed(p)
        known=set(ids)
        components[name]=dict(documented_ids=len(known),overlap=len(known&added),receipt_sha256=digest(p))
    record('F7 fit, selection and calibration',v26,lineage['archived_a']['F7']['dependency'])
    record('V3 A2 surface detector',v26,stage['a2']['dependencies'])
    for name in ['E3','JLong']:
        x=stage['models'][name];verified(Path(x['path']),x['sha256'])
        record(name+' direct and inherited',v26,set(x['direct']+x['inherited']+x['upstream_A_dependencies']))
    root=DATA/'stage1-model-b-v11-1-20261207'
    p=root/'split.json';record('J0 and its fitting split',p,sealed(p)['training'])
    path=DATA/'stage1-model-b-v12-20261207/with-target/heads/hard.json'
    record('Official R2 hard graph, including target views',path,[c.split('/')[-1] for c in sealed(path)['cases']])
    path=DATA/'stage1-model-b-v13-5a-20261208/locked/refit/train.json'
    record('Official geometric and ranking priors',path,sealed(path)['parent_fit'])
    path=DATA/'stage1-model-b-v16-2-20261211/actor/retrospective/fitting.json'
    record('E2 relation fit',path,sealed(path)['fit'])
    s2=DATA/'stage1-model-b-v13-9-20261208/J-Long/historical/retrospective/S2/configuration.json'
    settings=sealed(s2)
    record('Pool ranker, measured anchor bias and numbering priors',s2,set(settings['fit'])|set(settings['validation'])|set(settings['prior']['fitting_ids']))
    path=DATA/'stage1-model-b-v16-3-20261211/development.json'
    record('H3 gate selection, historical development upper bound',path,stage['fold']['fit'])
    for name,key in [('V29 D1 bilateral offsets','sonogym-v29/priors'),('V30 D0 bilateral offsets','sonogym-v30/e0_offsets')]:
        path=SHARED/key/'final.json'; record(name,path,[r['sid'] for r in sealed(path)['fitting']])
    path=SHARED/'sonogym-v31/training/final/B2/training.json';record('B2 direct fit',path,sealed(path)['train'])
    path=SHARED/'sonogym-v25/selection.json';record('S1 confidence selection',path,sealed(path)['routes']['final']['fit_anatomies'])
    path=SHARED/'sonogym-v27/method_lock.json';record('V27 solver budget selection; development pool',path,stage['fold']['fit'])
    path=SHARED/'sonogym-v34/repair/actor_seal.json';record('V34 development universe (exposure, not all used in fitting)',path,sealed(path)['maps'].keys())
    # Include derivatives of all 44 benchmark cases, also those acquired after the earlier audit.
    hash_checks={}
    for key,lookup in [('ct_sha256','raw_ct_sha256'),('l5_fingerprint','canonical_l5_fingerprints')]:
        bycase={v:h for h,v in old[lookup].items()}
        native_hashes=set()
        for c in bank.cases:
            paths=[p for q in ('10','11') if (p:=DATA/f'stage1-model-b-v{q}-1-20261207/native'/c/'provenance.json').exists()]
            h=sealed(paths[0])[key] if paths else bycase[c]
            native_hashes.add(h)
        new={meta[c][key] for c in added}
        hash_checks[key]=dict(unique_expansion=len(new),unique_benchmark=len(native_hashes),
            expansion_vs_benchmark=len(new&native_hashes),expansion_vs_earlier_inventory=len(new&set(old[lookup])))
        assert len(new)==33 and len(native_hashes)==44
    collision=any(v['overlap'] for v in components.values()) or any(v['expansion_vs_benchmark'] or v['expansion_vs_earlier_inventory'] for v in hash_checks.values())
    assert not collision
    target=DATA/'stage1-model-b-v12-20261207/with-target/Graph-Hard.json'
    assert sealed(target)['target_views_used']
    sessions={}
    for c in added:
        p=provenance.parents[1]/'cases'/c/'capture.json'
        verified(p,m['cases'][c]['capture']);roles=tuple(sorted(sealed(p)['sessions']))
        sessions[str(roles)]=sessions.get(str(roles),0)+1
    save(Path(__file__).parent/'provenance.json',dict(components=components,source_hash_checks=hash_checks,
        verified_nonoverlap_at_study_and_fingerprint_level=33,known_exposed=0,strict_patient_unseen_verified=0,
        unresolved_patient_aliases=33,earlier_inventory_limitations=old['limitations'],captures=sessions,
        extra_frames=sum(x['frames'] for x in m['cases'].values()),fold_counts=m['after'],manifest_sha256=digest(V44/'manifest.json'),
        folds_sha256=digest(FOLDS),expansion_source_inventory_sha256=digest(provenance),target_graph_receipt_sha256=digest(target)))
if __name__=='__main__':main()
