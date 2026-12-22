"""Print short progress and record scheduler allocation including co-resident V43.1 jobs."""
from pathlib import Path
import json,sys
from ..stage1_v43_1.monitor import query

root=Path('artifacts/stage1-v44')
prior=['56292900','56291833','56293856']
jobs=list(dict.fromkeys([*sorted(p.stem for p in root.glob('*.log') if p.stem.isdigit()),*sys.argv[1:]]))
report=query(jobs)
for row in report['jobs']:
    job=row['JobIDRaw']
    path=root/(job+'.log')
    lines=path.read_text().splitlines() if path.exists() else []
    print(job,row['State'],row['ElapsedRaw'],lines[-1][:110] if lines else '-')
if all(r['State'] in ['COMPLETED','FAILED','OUT_OF_MEMORY','NODE_FAIL','TIMEOUT'] for r in report['jobs']):
    both=query(prior+jobs)
    report['peak_with_431']=[both[k] for k in ('peak_cpu','peak_l4')]
    (root/'ledger.json').write_text(json.dumps(report,indent=2)+'\n')
