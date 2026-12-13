"""Connect frozen detected margins to measured groups and the frozen graph."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from run_stage1_confirmation import file_sha256,read_json
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v18 import PROTOCOL as V18,inputs,parameter_source
from .stage1_landmark_v21 import PROTOCOL as V21,scene
from .stage1_landmark_v21_factors import shifted
from .stage1_landmark_v22 import PROTOCOL as V22,fault_edges,measured_edges,pick,score_candidates,verify_lock
from .stage1_landmark_v22_graph import FactorTree,assemble,forests,normalize,pair_matrix,routes,single,unary
from .stage1_landmark_v23_association import ARMS,hypothesize,regions
from .stage1_landmark_v81_data import receipt

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v23/protocol.json")
LOCK = (PROTOCOL,V22,Path(__file__),Path(__file__).with_name("stage1_landmark_v23_association.py"))
AXIS = np.array([-1,1,1])
ARRAYS = {"pairs","lanes","endpoints","center","local","extent","fit_endpoint_offset","local_uncertainty_mm"}


def unpack(obs):
    return {k:np.asarray(v) if k in ARRAYS and v is not None else v for k,v in obs.items()}


def lock(out):
    path = out/"interface_lock.json"
    if not path.exists():
        receipt(path,{"files":{str(p.resolve().relative_to(Path.cwd())):file_sha256(p) for p in LOCK}})
    for p,digest in sealed(path)["files"].items():
        check(Path(p),digest)


def evidence(base,indices,hypothesis,cfg):
    """Budgeted unary factorization conditional on one shared association latent."""
    strength = .5*cfg["shared_absolute_nats"]*hypothesis["confidence"]/(1+hypothesis["cost"])
    prior = base.copy()
    for i, fraction in hypothesis["family_weights"].items():
        at = indices[int(i)]
        prior[at,5] *= np.exp(strength*fraction)
        prior[at] = normalize(prior[at])
    return prior


class FrozenGraph:
    def __init__(self,nodes,edges,anchors,prior,cfg):
        self.nodes = nodes
        self.edges = edges
        self.cfg = cfg
        self.indices = {i:k for k,i in enumerate(nodes)}
        spacing = prior["prior"]["spacing"]
        self.base = unary(nodes,anchors,prior,cfg)
        self.matrices = [pair_matrix(nodes,e,spacing,cfg) for e in edges]
        self.forests = forests(nodes,edges,cfg["forest_count"])
        self.trees = [FactorTree(nodes,assemble(nodes,edges,f,self.matrices,spacing,cfg)) for f in self.forests]
        self.null_forest = self.multi(self.base)
        self.paths = {}

    def multi(self,p):
        return np.mean([tree.infer(p) for tree in self.trees],axis=0)

    def forward(self,p,seed):
        if seed not in self.paths:
            self.paths[seed] = routes(self.nodes,self.edges,seed)
        path,previous = self.paths[seed]
        return single(p,self.edges,self.matrices,path,previous,self.indices)

    def infer(self,hypotheses):
        null = {"P3":self.base,"P4":self.base,"P5":self.null_forest}
        if not hypotheses:
            return {"nodes":list(self.nodes),"hypotheses":[],"belief":null,"null":null,"paths":{}}
        conditioned = {k:np.zeros_like(self.base) for k in null}
        path_null = np.zeros_like(self.base)
        for h in hypotheses:
            p = evidence(self.base,self.indices,h,self.cfg)
            weight = h["weight"]
            conditioned["P3"] += weight*p
            conditioned["P4"] += weight*self.forward(p,h["node"])
            conditioned["P5"] += weight*self.multi(p)
            path_null += weight*self.forward(self.base,h["node"])
        mass = sum(h["weight"] for h in hypotheses)
        if not np.isclose(mass,1-self.cfg["null_weight"]):
            raise ValueError("Landmark mixture does not conserve its probability mass")
        null["P4"] = path_null/mass
        for arm in null:
            conditioned[arm] += self.cfg["null_weight"]*null[arm]
        leading = max(hypotheses,key=lambda h:h["weight"])
        path,_ = self.paths[leading["node"]]
        return {"nodes":list(self.nodes),"hypotheses":hypotheses,"belief":conditioned,"null":null,"paths":path}


def guard(scores,base,proposal,hypotheses,observations,ambiguous,legacy,stress):
    """V22 guard with the associated group substituted for its single-node link."""
    tests = {}
    eligible = []
    for k,s in sorted(scores.items(),key=lambda kv:(-kv[1]["score"],kv[0])):
        if k==base:
            continue
        failures = []
        if s["score"]<=0:
            failures.append("no positive scene margin")
        if s["changed_mean"]<legacy["accepted_pair_margin"]:
            failures.append("changed mean below threshold")
        if s["common_fraction"]<legacy["min_common_measured_fraction"]:
            failures.append("insufficient common support")
        if s["support"]["removed"]:
            failures.append("removed assignments")
        if any(v<legacy["margin_null_kl_min_nats"] for v in s["information"].values()):
            failures.append("changed node information below threshold")
        if min(s["changed"].values(),default=0)<-legacy["node_regret_limit"]:
            failures.append("changed node margin below threshold")
        tests[k] = failures
        if not failures:
            eligible.append(k)
    if not hypotheses:
        return base,"no identity-verified joint correspondence",tests,{}
    if len(observations)!=1 or ambiguous:
        return base,"ambiguous correspondence",tests,{}
    if not eligible:
        return base,"insufficient independent change evidence",tests,{}
    cases = stress()
    for k in eligible:
        fails = [tag for tag,result in cases.items() if result[k]["changed_mean"]<legacy["accepted_pair_margin"]
                 or min(result[k]["changed"].values(),default=0)<-legacy["node_regret_limit"]]
        if not fails:
            return k,"robust marginal advantage",tests,{tag:s[k]["changed_mean"] for tag,s in cases.items()}
        tests[k].extend(f"stress {tag}" for tag in fails)
    return base,"uncertainty or graph stress veto",tests,{tag:s[proposal]["changed_mean"] for tag,s in cases.items()}


def scene_inputs(root,sid,v17,cfg):
    v21 = read_json(V21)
    legacy = read_json(V22)
    archive = root/cfg["v22"]
    old = sealed(archive/"actor"/f"{sid}.json")
    check(archive/"reasoning_lock.json",old["lock"])
    check(root/v21["v20"]/"actor"/f"{sid}.json",old["v20_actor"])
    v20,pred,card,stage,pool,nodes,_,_,digest = scene(root,v21,sid)
    if digest != old["v20_actor"] or stage!=old["stage"]:
        raise ValueError("Measured graph or candidate archive changed")
    fit = sealed(root/legacy["v21"]/"bridge"/f"{stage}.json")
    edges = measured_edges(root,sid,v20,card,v21)
    prior = parameter_source(root,v17,stage,"R2")[0]["prior"]
    support = regions(card["anchors"],pred["xyz_mm"]*AXIS,cfg)
    return old,pred,card,pool,nodes,fit,edges,prior,support


def canonical(raw):
    return {**raw,"members":[raw["node"]],"family_weights":{raw["node"]:1.},
            "sacrum":None,"cost_l5":raw["cost"],"cost_s1":None}


def case(root,out,sid,v17,cfg):
    started = perf_counter()
    legacy = read_json(V22)
    old,pred,card,pool,nodes,fit,edges,prior,support = scene_inputs(root,sid,v17,cfg)
    graph = FrozenGraph(nodes,edges,card["anchors"],prior,legacy)
    obs = [unpack(o) for o in old["observations"]]
    base = old["choices"]["P0"]
    results = {"J0":{"state":old["state"],"ranking":{k:old["choices"][k] for k in ("P3","P4","P5")},
                     "hypotheses":[canonical(h) for h in old["state"]["hypotheses"]]}}
    spacing = prior["prior"]["spacing"]
    def associate(arm,views,links,local_legacy=legacy):
        return hypothesize(arm,nodes,links,support,views,fit["offsets"],spacing,local_legacy,cfg)
    for arm in ARMS[1:]:
        h, audit, ambiguous = associate(arm,obs,edges)
        state = graph.infer(h)
        scores = {key:score_candidates(pool,base,nodes,state,key) for key in ("P3","P4","P5")}
        results[arm] = {"state":state,"audit":audit,"hypotheses":h,"ambiguous":ambiguous,
                        "ranking":{key:pick(s,base) for key,s in scores.items()},"scores":scores}
    best = results["J5"]
    p5 = best["scores"]["P5"]
    proposal = best["ranking"]["P5"]
    def stress():
        trials = {}
        distance = legacy["absolute_uncertainty_mm"]
        scenarios = [(f"axial/{d:+}",[shifted(o,[d,0,0]) for o in obs],edges,legacy) for d in (-distance,distance)]
        scenarios.extend((k,obs,fault_edges(edges,nodes,k),legacy) for k in
                         ("strongest_edge","dominant_track","fragment_edges","missing_intermediate"))
        if len(best["hypotheses"])>1:
            node = min(best["hypotheses"],key=lambda h:(h["cost"],h["node"]))["node"]
            scenarios.append(("alternate_association",obs,edges,{**legacy,"excluded_association_node":node}))
        for tag,views,links,setup in scenarios:
            hypotheses,_,_ = associate("J5",views,links,setup)
            fn = graph if links is edges else FrozenGraph(nodes,links,card["anchors"],prior,legacy)
            trials[tag] = score_candidates(pool,base,nodes,fn.infer(hypotheses),"P5")
        return trials
    emission,reason,failures,stress_receipt = guard(p5,base,proposal,best["hypotheses"],obs,best["ambiguous"],legacy,stress)
    choices = {"T0":base,"T1":old["choices"]["P3"],"T2":old["choices"]["P5"],"T3":best["ranking"]["P3"],
               "T4":proposal,"T5":emission}
    receipt(out/"actor"/f"{sid}.json",{"sid":sid,"stage":old["stage"],"cohort":old["cohort"],"choices":choices,
        "arms":results,"reason":reason,"failures":failures,"stress":stress_receipt,"counts":old["counts"],
        "v22_actor":file_sha256(root/cfg["v22"]/"actor"/f"{sid}.json"),"lock":file_sha256(out/"interface_lock.json"),
        "seconds":perf_counter()-started})
    print(sid,choices,reason,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("action",choices=("lock","actor"))
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--shard",type=int,default=0)
    args = parser.parse_args()
    lock(args.out)
    verify_lock(args.root/read_json(PROTOCOL)["v22"])
    if args.action=="actor":
        _,v17,manifest = inputs(args.root,V18)
        cfg = read_json(PROTOCOL)
        for sid in sorted(manifest["cases"])[args.shard::args.workers]:
            case(args.root,args.out,sid,v17,cfg)
