"""Collect allowlisted aggregate evidence. No private paths, scans or unit-level metrics."""
from pathlib import Path
import json,hashlib,sys
from collections import Counter

root=Path('artifacts/stage1-v44')
phase=Path(__file__).parent


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def expansion():
    m=read(root/'manifest.json')
    assert digest(root/'manifest.json')==(root/'manifest.sha256').read_text().split()[0]
    cases=list(m['cases'].values())
    assert sum(c['verified_original'] for c in cases)==28
    assert all(c['frames']*150==c['positive']+c['none']+c['unknown'] for c in cases)
    return dict(manifest=digest(root/'manifest.json'),folds=m['folds'],inventory=m['inventory'],
                before=m['before'],after=m['after'],added=len(cases),
                original_detector=sum(c['verified_original'] for c in cases),
                **{k:sum(c[k] for c in cases) for k in ['frames','positive','none','unknown']},
                five_levels=sum(all(c['levels']) for c in cases),
                four_parts=sum(all(c['parts']) for c in cases),
                parts=[sum(a) for a in zip(*(c['parts'] for c in cases))],
                levels=[sum(a) for a in zip(*(c['levels'] for c in cases))],
                resampled=sum(read(p).get('orthogonal_resample',False) for p in (root/'segments').glob('*/receipt.json')))


def main():
    sim=read(root/'simulation.json')
    human=read(root/'human.json')
    ledger=read(root/'ledger.json')
    runtime=[]
    for pattern in ['simulation-*.json','score-*.json','real-*.json']:
        for p in sorted(root.glob(pattern)):
            card=read(p)
            runtime.append(dict(job=p.stem.split('-')[-1],revision=card['revision'],torch=card['torch'],
                gpu=card['gpu'],modules={str(Path(k).parent.name)+'/'+Path(k).name:v for k,v in card['code'].items()}))
    data=dict(inputs=expansion(),protocol=digest(phase/'protocol.json'),simulation=sim,human=human,
              runtime=runtime,ledger=ledger)
    out=json.dumps(data,indent=2,allow_nan=False)+'\n'
    assert all(s not in out for s in ['/home/','/blue/','/orange/','participant_id','subject_id','case_id'])
    (phase/'results.json').write_text(out)
    print('Release manifest',digest(phase/'results.json'))


if __name__=='__main__':
    main()
