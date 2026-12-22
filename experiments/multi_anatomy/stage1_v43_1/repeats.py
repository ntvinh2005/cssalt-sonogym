"""Decide repeats using calibration receipts only, never evaluation.json."""
import json
from pathlib import Path
import sys
from .common import ROOT,OLD,save

def calibration():
    mean={}
    for name,root,arm in [('tracked',ROOT/'43043/tracked','mixed_f'),('wide',OLD/'real','wide_replay')]:
        fits=[json.loads(p.read_text()) for p in sorted((root/'fits'/arm).glob('fold_*/fit.json'))]
        assert len(fits)==9
        mean[name]=sum(f['exact'][1] for f in fits)/len(fits)
    mean['repeat']=mean['tracked']>mean['wide']
    return mean

if __name__=='__main__':
    result=calibration()
    print('CALIBRATION',result)
    save(ROOT/'calibration.json',result)
    if result['repeat']:
        from .real import run
        for seed in [43143,43243]:
            run(seed,['wide','tracked'])
