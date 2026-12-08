from pathlib import Path
import os
import numpy as np
from workflows.multi_anatomy.stage1_landmark_v138_graph import cohorts, items
from workflows.multi_anatomy.stage1_landmark_v138_run import measured, config
from workflows.multi_anatomy.stage1_landmark_v92_evaluate import npz
from workflows.multi_anatomy.stage1_landmark_v6_data import sealed
from workflows.multi_anatomy.stage1_landmark_v131_run import case_context
from workflows.multi_anatomy.stage1_landmark_v13_rules import sacral_regions
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
root=Path(os.environ["V141_ROOT"]); out=Path(os.environ["V141_OUT"])
archive, inv, groups=cohorts(root)
sid="s1123"; base=root/"stage1-model-b-v13-9-20261208/J-Long"
item=next(items(root,archive,"D28",[sid]))
cfg=config()[1]
xyz,visits=case_context(item,cfg)
p=npz(base/"graph"/sid/"prediction.npz")
prob=p["probability"].copy(); prob[p["semantic"]==4]=0
regions=sacral_regions(xyz,prob,visits,cfg)
truth=sealed(base/"graph"/sid/"evaluation.json")["fitting"]["reference_edge"]
s=truth["s"]; print("reference",s,"archived",measured(base,sid,"J-Long")["anchor"]["s"])
for t in cfg["anchor_probabilities"]:
 support=(prob.argmax(axis=1)==3)&(prob[:,3]>=t)&(abs(xyz[:,0]-s)<=cfg["anchor_edge_tolerance_mm"])
 print(t,"points near reference",sum(support),"lane count",len(np.unique(visits["lane"][np.isin(visits["map"],np.flatnonzero(support))])))
for r in regions:
 print(r["s"],r["s"]-s,len(r["vertices"]),r["thresholds"],r["lanes"],r["valid"])
receipt(out/"s1123_anchor_audit.json",{"reference_edge":truth,"regions":regions,"within_reference_tolerance":{
 str(t):int(np.sum((prob.argmax(axis=1)==3)&(prob[:,3]>=t)&(abs(xyz[:,0]-s)<=cfg["anchor_edge_tolerance_mm"])))
 for t in cfg["anchor_probabilities"]}})
