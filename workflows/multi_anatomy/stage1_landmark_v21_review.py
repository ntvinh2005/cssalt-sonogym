"""Extend the existing replay with held detector and separate reference landmark layers."""

import argparse
from base64 import b64decode
import os
from pathlib import Path
from shutil import copy2, copytree

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v164_actor import point_labels, point_signature
from .stage1_landmark_v18 import map_from
from .stage1_landmark_v20_review import package
from .stage1_landmark_v21 import PROTOCOL
from .stage1_landmark_v81_data import json_value, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_a_v3_review import UI, js, packed, read_js


RELEASE="MODEL_B_V21_MODEL_C_INTEGRATION_REVIEW.zip"
AXIS=np.asarray([-1,1,1])


def viewer(root,out):
    plan=read_json(PROTOCOL)
    src=root/plan["v20"]/"review"/"viewer"
    target=out/"review"/"viewer"
    target.mkdir(parents=True,exist_ok=True)
    for k in ("cases","isaac-sim"):
        if not (target/k).exists():
            copytree(src/k,target/k,copy_function=os.link)
    for p in src.iterdir():
        if p.is_file():
            copy2(p,target/p.name)
    for k in ("index.html","viewer.js","viewer.css"):
        copy2(UI/k,target/k)
    p=target/"index.html"
    p.write_text(p.read_text().replace("<!-- review-configurations -->",'<script defer src="configurations.js"></script>'))
    cfg=read_js(src/"configurations.js","SONO_CONFIGS")
    cfg["labels"]["V21"]="V21 · Model C landmark audit"
    cfg["methods"]["E5"]=["V21 final map","Landmark-informed verification"]
    cfg["landmark"]={"V21":True}
    cfg["assignment"]["V21"]=True
    cfg["factor"]["V21"]=True
    result={}
    for sid in sorted(cfg["cases"]):
        a_path=out/"actor"/f"{sid}.json"
        current=sealed(a_path)
        ev=sealed(out/"evaluator"/f"{sid}.json")
        check(a_path,ev["actor_sha256"])
        v20_path=root/plan["v20"]/"actor"/a_path.name
        check(v20_path,current["v20_actor"])
        v20=sealed(v20_path)
        v19_path=root/plan["v19"]/"actor"/a_path.name
        check(v19_path,v20["input"]["v19_actor"])
        old=sealed(v19_path)
        prediction=Path(old["input"]["prediction"])
        check(prediction,old["input"]["prediction_sha256"])
        cloud=npz(prediction)
        source=root/plan["v19"]/"inventory"/a_path.name
        check(source,v20["input"]["inventory"])
        entry={r["identity"]:r for r in sealed(source)["maps"]}
        routed=cfg["routes"][sid]
        routed["V21"]=routed["V17-frozen"]
        cfg["cases"][sid].append("V21")
        folder=target/"cases"/sid
        data=read_js(folder/f'{routed["V21"]}.js',"SONO_CASE")
        np.testing.assert_array_equal(np.frombuffer(b64decode(data["vertex"]),dtype="<u4"),cloud["vertex_index"])
        np.testing.assert_array_equal(np.frombuffer(b64decode(data["xyz"]),dtype="<f4").reshape(-1,3),cloud["xyz_mm"])
        result_id=current["choices"]["E5"]
        levels=point_labels(cloud["membership"],map_from(entry[result_id]))
        if point_signature(cloud["vertex_index"],levels)!=entry[result_id]["point_sha256"]:
            raise ValueError("V21 replay point hash mismatch")
        known={f["sequence"] for f in data["frames"]}
        detected=current["detector"]
        frames={}
        for q in detected.get("accepted",[]):
            if q["frame"] not in known:
                raise ValueError("Model C frame has no matching scan frame")
            frames[q["frame"]]={"uv":q["uv"],"world":np.asarray(q["world"])*AXIS,"score":q["score"],"lane":q["lane"]}
        choose=current["choices"]
        preferred={k:choose[k] for k in ("O0","C1-local","C1-only","joint","E5")}
        records={str(k):current["landmark_scores"]["local"][str(k)] for k in set(preferred.values())}
        ev_method=ev["selection"]["E5"]
        method={"values":packed(levels,"u1"),"representation":"J-Long","anchor":data["methods"]["P2"]["anchor"],
                "correct":ev_method["native"],"assigned":ev_method["native_assigned"],
                "qualified":ev["denominators"]["native"]}
        obs=current["structured"]
        actor={"case":sid,"method":method,"selected":preferred,"scores":records,"reason":current["reason"],
               "availability":detected["availability"],"scope":detected["scope"],"frames":frames,
               "modes":[{**m,"center":np.asarray(m["center"])*AXIS} for m in detected.get("modes",[])],
               "dispersion":detected.get("dispersion"),"sacrum":current["s1_associations"],
               "endpoints":np.asarray(obs["endpoints"])*AXIS if obs else None}
        js(folder/"landmark-actor.js","SONO_LANDMARK_ACTOR",json_value(actor))
        visibility=ev["visibility"]
        truth={"case":sid,"frames":dict(zip(visibility.get("observed_frames",[]),visibility.get("observed_uv",[]))),
               "ideal": np.asarray(ev["geometry"]["ideal"]["endpoints"])*AXIS if ev["geometry"]["ideal"] else None,
               "observed":np.asarray(ev["geometry"]["observed"]["endpoints"])*AXIS if ev["geometry"]["observed"] else None,
               "counts":{k:visibility[k] for k in ("strict_fov","first_hit","echo","qualified")},
               "selected":{k:ev["selection"][k] for k in ("O1","O2","O3","O4","O4-local","O5-ideal","O5-observed")}}
        js(folder/"landmark-evaluator.js","SONO_LANDMARK_EVALUATOR",json_value(truth))
        result[sid]={"actor":file_sha256(folder/"landmark-actor.js"),"evaluator":file_sha256(folder/"landmark-evaluator.js"),
                     "geometry":routed["V21"],"points":len(levels),"output_sha256":entry[result_id]["point_sha256"]}
    js(target/"configurations.js","SONO_CONFIGS",cfg)
    guide=("# V21 Model C landmark audit\n\nOpen **viewer/index.html** from the extracted ZIP. Select "
           "**V21 · Model C landmark audit** under Reconstruction. Open **Anatomical factor graph** for "
           "held detections, alternatives, graph paths and decision evidence. The Scan panel shows both "
           "posterior margins when C1 passes its frame checks. Use Reference for evaluator-only ideal and "
           "echo-qualified margins. Cases outside the frozen held detector fold show their availability.\n")
    for p in (target/"START_HERE.md",out/"review"/"START_HERE.md"):
        p.write_text(guide)
    receipt(out/"review"/"manifest.json",{"cases":result,"protocol":file_sha256(PROTOCOL),
                                         "viewer_config":file_sha256(target/"configurations.js")})
    print("Verified landmark replay maps and frame indices",len(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("action",choices=("viewer","package"))
    p.add_argument("--destination",type=Path)
    a=p.parse_args()
    if a.action=="viewer":
        viewer(a.root,a.out)
    else:
        package(a.out,RELEASE,PROTOCOL,"PHASE1_MODEL_B_V21*",("bridge",), destination=a.destination)
