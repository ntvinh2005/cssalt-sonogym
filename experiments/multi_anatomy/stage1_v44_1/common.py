from pathlib import Path
import json
import numpy as np
from ..stage1_v43_1.common import SHARED,BLUE,PREV,FOLDS,OLD,Bank,score,save
from ..stage1_v39.structure.archives import verified,digest,sealed,arrays
ROOT=Path('artifacts/stage1-v44-1')
DATA=BLUE/'artifacts'
V44=SHARED/'cssalt-sonogym-v44/artifacts/stage1-v44'
V431=SHARED/'cssalt-sonogym-v43-1/artifacts/stage1-v43-1'
def read(p):return json.loads(p.read_text())
def inventory():
    verified(V44/'manifest.json','777b3872519acde1da87fb150e0c37aaf4866a002a14cf5b4d1b662c650ad935')
    m=read(V44/'manifest.json')
    verified(FOLDS,m['folds'])
    bank=Bank(BLUE,FOLDS,OLD/'simulation_data')
    assert len(m['cases'])==33 and set(m['cases']).isdisjoint(bank.cases)
    return bank,m
