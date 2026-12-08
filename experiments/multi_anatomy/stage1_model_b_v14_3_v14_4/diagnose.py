from pathlib import Path
import os
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v6_data import sealed
from workflows.multi_anatomy.stage1_landmark_v134a_rules import key_of
from workflows.multi_anatomy.stage1_landmark_v134b_rules import Numbering
from workflows.multi_anatomy.stage1_landmark_v138_graph import cohorts
from workflows.multi_anatomy.stage1_landmark_v138_run import config, measured
from workflows.multi_anatomy.stage1_landmark_v141 import ARM, directories
from workflows.multi_anatomy.stage1_landmark_v143 import compare, DIAGNOSTIC

root=Path(os.environ["SG143_ROOT"]); out=Path(os.environ["SG143_OUT"])
v142=root/"stage1-model-b-v14-2-20261208"
v141=root/"stage1-model-b-v14-1-20261208"
_,inv,groups=cohorts(root)
audit=sealed(v142/"diagnosis.json")
rows={}
for sid in DIAGNOSTIC:
 role=audit[sid]["role"]
 fold=next((i for i,f in enumerate(inv["folds"]) if sid in f["validation"]),None)
 folder=f"fold-{fold}" if role=="D28" else role
 base,path,_=directories(root,role,fold)
 setup=sealed(path/"S2/configuration.json")
 n=Numbering(measured(base,sid,ARM),setup["prior"],*config())
 actor=sealed(v142/folder/"actor"/f"{sid}.json")
 anchor=sealed(v141/folder/"actor"/f"{sid}.json")
 raw=[{**h,"labels":dict(key_of(h))} for h in actor["pool"]]
 target=key_of({"labels":audit[sid]["best_propagated"]["levels"]})
 best=next(h for h in raw if key_of(h)==target)
 baseline=raw[actor["arms"]["B0"]["selected"]]
 numbers=compare(n,baseline,best,[n.anchor,*anchor["alternatives"]])
 rows[sid]=numbers
 print(sid,numbers,flush=True)
 n.clear()
receipt(out/"diagnosis.json",rows)
