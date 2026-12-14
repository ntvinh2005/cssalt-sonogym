"""Conditional four-solve V27 transfer using the frozen signed geometric model."""

from pathlib import Path

import numpy as np
from scipy.special import softmax

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v134b_rules import Numbering
from .stage1_landmark_v138_run import config
from .stage1_landmark_v164_actor import P1A, P2, point_labels
from .stage1_landmark_v17_actor import context
from .stage1_landmark_v17_data import measured
from .stage1_landmark_v26 import phase_cases
from .stage1_landmark_v27 import PROTOCOL, add_candidates, original_start, rerank
from .stage1_landmark_v27_solver import generate, precedence
from .stage1_landmark_v29_evaluate import reference
from .stage1_landmark_v29_metrics import compare_fixed, fields
from .stage1_landmark_v30 import original
from .stage1_landmark_v30_evaluate import verified
from .stage1_landmark_v30_graph import revised_nodes
from .stage1_landmark_v81_data import receipt
from .stage1_model_a_v2_actor import measurement


def run(root,out,v17,plan,cfg,shard,workers):
    gate = sealed(out/"fitting_gate.json")
    arm=gate["selected_graph"]
    if arm is None:
        print("No graph qualifies for solver transfer",flush=True)
        return
    v27 = read_json(PROTOCOL)
    for fold,sid in phase_cases(plan,"held")[shard::workers]:
        a,r=verified(out,"held","Selected",fold,sid)
        pred,card,inventory,_,info=original(root,out,v17,plan,"Selected",fold,sid,"held")
        setup,_,_,solver,_,cap=context(root,fold if fold!="final" else card["cohort"])
        raw,_,mapping=measured(Path(card["reconstruction_dir"]))
        _,_,observations=measurement(pred,raw,mapping)
        n=Numbering(observations,setup["prior"],*config())
        nodes=revised_nodes(n.by_id,a["S0"],a["local"] if arm=="G3" else None,n.prior,cfg["graph"])
        edges=[tuple(e) for e in r["graph"][arm]["edges"]]
        spacing=n.prior["spacing"]
        expected=np.array([(nodes[i]["s_common"]-nodes[j]["s_common"])/spacing for i,j in edges])
        p=softmax(-.5*((np.arange(-4,5)-expected[:,None])/.5)**2,axis=1)
        h=info["landmark"]
        trials=generate(nodes,edges,p,card["anchors"],[] if h.get("ambiguous",True) else h.get("hypotheses",[]),
                        n.prior,n.priors,solver,cap,v27,v27["initial_attempts"])
        pool=add_candidates(n,card,pred,inventory,trials,precedence(nodes,spacing,v27))
        # Complete and score all proposals using the original frozen Numbering feature contract.
        start=original_start(n,setup,card["anchors"],card["baseline_numbering"])
        rank=rerank(n,card,pred,setup,solver,pool,start)
        receipt(out/"generated"/fold/f"{sid}.json",{"sid":sid,"arm":arm,"candidates":rank["candidates"],
                 "trials":trials,"old_count":len(inventory),"top":rank["arms"][P1A]["id"],"selected":rank["arms"][P2]["id"],
                 "gate":file_sha256(out/"fitting_gate.json")})
        n.clear()
        print(sid,arm,len(inventory),len(pool),flush=True)


def evaluate(root,out,v17,plan,cfg,shard,workers):
    if sealed(out/"fitting_gate.json")["selected_graph"] is None:
        return
    for fold,sid in phase_cases(plan,"held")[shard::workers]:
        g=sealed(out/"generated"/fold/f"{sid}.json")
        check(out/"fitting_gate.json",g["gate"])
        a,_=verified(out,"held","Selected",fold,sid)
        pred,_,_,arm,_=original(root,out,v17,plan,"Selected",fold,sid,"held")
        archive,_=reference(v17,sid)
        i=archive[f"{arm}_fixed_index"]
        owner=archive[f"{arm}_reference_level"]
        q=(owner>0)&(archive[f"{arm}_reference_part"]<3)
        result={}
        for c in g["candidates"]:
            l=point_labels(pred["membership"],{int(k):v for k,v in c["completed"].items()})
            z=fields(pred["semantic"],l,a[cfg["primary_recovery"]])
            *_,lumbar,joint=compare_fixed(i,z,archive)
            result[c["identity"]]={"native":int((q&(l==owner)).sum()),"fixed_joint":int((lumbar&joint).sum())}
        receipt(out/"generated_eval"/fold/f"{sid}.json",{"sid":sid,"model":g["arm"],"emitted":result[g["selected"]],
                "top":result[g["top"]],"joint_oracle":max(v["fixed_joint"] for v in result.values()),
                "native_oracle":max(v["native"] for v in result.values()),"candidates":len(result)})
