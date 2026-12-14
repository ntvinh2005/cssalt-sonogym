"""Replay frozen checkpoints with V25 routes and the original R2 numbering recipe."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v8_audit import PROTOCOL as V8
from .stage1_landmark_v11_data import V9
from .stage1_landmark_v11_model import JointAnatomicalModel, centered, geometry
from .stage1_landmark_v17 import decoder
from .stage1_landmark_v17_actor import context, infer
from .stage1_landmark_v17_data import FOLDS, V139, V3, archived_lineage, measured, paths
from .stage1_landmark_v18_evaluate import fixed_correct, measure, reference_counts
from .stage1_landmark_v25 import PROTOCOL as V25, V24, anchor_for, scene_coordinates, track_config
from .stage1_landmark_v25_routing import confidence_route
from .stage1_landmark_v25_1_evaluate import selected_map
from .stage1_landmark_v24_metrics import oracle, quality, semantics, instance_reference, fixed_oracles
from .stage1_landmark_v81_data import receipt, emit
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v131_run import qualified_anchor

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v26/protocol.json")
V17 = "stage1-model-b-v17-20261211"
ROUTES = ("S0", "S1")
CONTROLS = ("JLong", "E3", "E4", "Selected")
COHORTS = ("D28", "calibration", "retrospective")


def upstream(root):
    v17 = root/V17
    return v17, sealed(v17/"plan.json")


def phase_cases(plan, phase):
    if phase != "held":
        return [(f, s) for f in FOLDS for s in plan["splits"][f]["inner"]]
    return [(f, s) for f in (*FOLDS, "final") for s in plan["splits"][f]["held"]]


def v25_path(out):
    return out.parent/"sonogym-v25"


def config_v25(out):
    selection = sealed(v25_path(out)/"selection.json")
    check(V25, sealed(v25_path(out)/"protocol_lock.json")["files"][str(V25)])
    return selection, read_json(V25)


def lineage(root, out, plan, v17):
    inputs = [PROTOCOL, Path(__file__), Path(__file__).with_name("stage1_landmark_v26_evaluate.py"), V25]
    old = archived_lineage(root, plan)
    archive = root/V139/"models"/"J-Long"/"J1"/"checkpoint.pt"
    paths_a2 = {f: root/V3/"fits"/f/"A2"/"checkpoint.pt" for f in (*FOLDS, "final")}
    ck = {}
    for f, split in plan["splits"].items():
        a2 = plan["model_a"][f]
        check(paths_a2[f], a2["checkpoint"])
        original = sealed(v17/"fitting"/f"{f}.json")
        record = {}
        for model in ("JLong", "E3", "E4"):
            if model == "JLong":
                path, digest, direct, prior = archive, old["checkpoint"], old["direct"], old["dependencies"]
                upstream_a = []
            else:
                history = original["arms"][model]
                if set(history["fit"]) != set(split["fit"]) or set(history["inner"]) != set(split["inner"]):
                    raise ValueError("Original Model B route differs from the requested fold")
                path = v17/"fits"/f/model/"checkpoint.pt"
                digest, direct, prior = history["checkpoint"], history["fit"], history["inner"]
                a2_fit = {next(g for g in FOLDS if s in plan["splits"][g]["held"]) if f == "final" else f
                          for s in split["fit"]}
                upstream_a = sorted({s for g in a2_fit for s in plan["model_a"][g]["dependencies"]})
                if model == "E4":
                    upstream_a = sorted(set(upstream_a) | {
                        s for sid in split["fit"]
                        for s in plan["archive_model_a"][plan["cases"][sid]["baseline_fold"]]["dependency"]})
            check(path, digest)
            dependencies = sorted(set(direct) | set(prior) | set(upstream_a))
            overlap = sorted(set(dependencies) & set(split["held"]))
            if f == "final" and overlap:
                raise ValueError(f"Historical exposure for {model}: {overlap}")
            record[model] = {"path": str(path), "sha256": digest, "direct": direct, "inherited": prior,
                             "upstream_A_dependencies": upstream_a, "held_overlap": overlap,
                             "clean_inner": sorted(set(split["inner"]) - set(direct)) if model != "JLong"
                                            else sorted(set(split["inner"]) - set(dependencies))}
        ck[f] = {"models": record, "selected": original["selected"], "fold": split, "a2": a2}
    lock = {"files": {str(p): file_sha256(p) for p in inputs}, "checkpoints": ck, "archived_a": plan["archive_model_a"],
            "archived_b": old, "v17_plan_sha256": file_sha256(v17/"plan.json"),
            "v25_selection_sha256": file_sha256(v25_path(out)/"selection.json")}
    receipt(out/"lineage.json", lock)
    receipt(out/"protocol_lock.json", {"lineage": file_sha256(out/"lineage.json"), "code": lock["files"],
                                         "job": os.environ.get("SLURM_JOB_ID")})
    for f, r in ck.items():
        print(f, "held exposure", {m: k["held_overlap"] for m,k in r["models"].items()}, flush=True)


def frozen(out):
    lock = sealed(out/"protocol_lock.json")
    for p, h in lock["code"].items():
        check(Path(p), h)
    check(out/"lineage.json", lock["lineage"])
    return sealed(out/"lineage.json")


def cloud_for(root, v17, plan, fold, sid, phase, domain="D1"):
    if phase == "held":
        if sid not in plan["splits"][fold]["held"]:
            raise ValueError("Held replay uses an invalid anatomy")
    elif not fold.startswith("fold-") or sid not in plan["splits"][fold]["inner"]:
        raise ValueError("Development replay may open only inner validation anatomies")
    return paths(root,v17,fold,sid,domain)


def targets(v17, fold, sid, domain, cloud):
    file = v17/"targets"/fold/domain/f"{sid}.npz"
    card = sealed(file.with_suffix(".json"))
    check(file, card["sha256"])
    check(cloud/"actor.json", card["cloud_receipt"])
    if (card["stage"], card["anatomy"], card["domain"]) != (fold,sid,domain):
        raise ValueError("Target provenance differs from the requested fitting role")
    return npz(file), card


def network(path, digest, device):
    check(Path(path),digest)
    model = JointAnatomicalModel().to(device)
    if sum(p.numel() for p in model.parameters()) != 74648 or model.r2.radii != [4,8,16]:
        raise ValueError("Unexpected J-Long architecture")
    model.load_state_dict(torch.load(path,map_location=device,weights_only=True))
    return model.eval()


def model_card(state, fold, arm):
    stage = state["checkpoints"][fold]
    return stage["models"][stage["selected"] if arm == "Selected" else arm]


def route_threshold(out, fold):
    sel, spec = config_v25(out)
    key = sel["routes"][fold]["arms"]["S1"]
    if not key.startswith("S1/"):
        raise ValueError("Expected the frozen confidence-only arm")
    return spec["confidence"][int(key.split("/")[-1])]


def same_a2(root, v17, plan, fold, sid, phase):
    cloud = cloud_for(root,v17,plan,fold,sid,phase)
    raw,fused,mapping = measured(cloud)
    card = sealed(cloud/"inference.json")
    a = plan["model_a"][fold]
    if card["checkpoint"] != a["checkpoint"] or card["stage"] != fold:
        raise ValueError(f"{sid} does not use the frozen A2 fold")
    return cloud,raw,fused,mapping


def run_models(root,out,plan,v17,fold,sid,phase,models,device):
    cloud,raw,fused,mapping = same_a2(root,v17,plan,fold,sid,phase)
    xyz = fused["xyz_mm"]
    info = {"xyz_mm": xyz, "vertex_index": np.arange(len(xyz)), "raw_to_fused": mapping}
    threshold = route_threshold(out,fold)
    g = decoder(root)
    g0,factor = g["decoder"],g["decoder_factor"]
    recipe = fold if fold != "final" else plan["cases"][sid]["cohort"]
    state = context(root, recipe)
    store = out/phase/"actor"/fold
    loaded = {}
    points = coords = None
    owners = {}
    for arm,card in models.items():
        digest = card["sha256"]
        # The fitting-selected arm is an exact alias when its checkpoint is shared.
        source = owners.setdefault(digest,arm)
        if source != arm:
            continue
        if all((store/arm/r/sid/"actor.sha256").exists() for r in ROUTES):
            for r in ROUTES:
                a = sealed(store/arm/r/sid/"actor.json")
                check(store/arm/r/sid/"prediction.npz",a["sha256"])
                if a["model_b"] != digest:
                    raise ValueError("Previously sealed weights differ")
            continue
        if points is None:
            points = geometry(xyz,device)
            coords = torch.from_numpy(centered(xyz,read_json(V9))).to(device)
        model = network(card["path"],digest,device)
        with torch.inference_mode():
            logits, embedding = model(points,coords)
            probability, embedding = logits.softmax(-1).cpu().numpy(), embedding.cpu().numpy()
        pred = {**info,"probability":probability,"embedding":embedding}
        for route in ROUTES:
            selected = confidence_route(pred,g0,factor,threshold=threshold if route=="S1" else None)
            masked = {**pred,**{k:selected[k] for k in ("semantic","membership","centers_xyz_mm","center_part",
                "center_instance_id","center_support","center_status","center_accepted")},
                "decoder_eligible":selected["admitted"]}
            dest = store/arm/route/sid
            infer(dest,sid,plan["cases"][sid]["cohort"],fold,masked,cloud,digest,state)
            sha = emit(dest/"routing.npz",routing=selected["routing"])
            receipt(dest/"routing.json",{"sha256":sha,"fit":fold,"recipe":recipe,"model":arm,"route":route,
                     "confidence":threshold if route=="S1" else g0["semantic_min_probability"],
                     "source":str(cloud),"actor":file_sha256(dest/"actor.json")})
    names = {arm:owners[card["sha256"]] for arm,card in models.items()}
    receipt(out/phase/"routes"/fold/f"{sid}.json",{"models":names,"sha256":{m:c["sha256"] for m,c in models.items()},
             "job":os.environ.get("SLURM_JOB_ID")})
    return names


def score_case(root,out,v17,plan,fold,sid,phase,names):
    from .stage1_landmark_v26_evaluate import arm_score

    archive_path=v17/"evaluation"/f"{sid}.npz"
    archive_card=sealed(archive_path.with_suffix(".json"))
    check(archive_path,archive_card["reference_sha256"])
    cloud,raw,fused,mapping=same_a2(root,v17,plan,fold,sid,phase)
    plan_stage=sealed(v17/"fitting"/f"{fold}.json")["selected"]
    if phase=="held":
        archive=npz(archive_path)
        index=archive[f"{plan_stage}_fixed_index"]
        reference={k:archive[f"{plan_stage}_reference_{name}"] for k,name in (("owner","level"),("part","part"),("side","side"))}
        np.testing.assert_array_equal(archive[f"{plan_stage}_vertex_index"],np.arange(len(fused["xyz_mm"])))
    else:
        # Open only CT-derived physical bins on fitting-side cases. Prediction
        # outcomes from the other outer route are not read for model selection.
        with np.load(archive_path,allow_pickle=False) as x:
            archive={k:x[k] for k in ("xyz","owner","part","side")}
        reference,_=targets(v17,fold,sid,"D1",cloud)
        dist,i=cKDTree(fused["xyz_mm"]).query(archive["xyz"])
        index=np.where(dist<=2.,i,-1)
    reference["qualified"]=(reference["owner"]>0)&np.isin(reference["part"],(0,1,2))
    base_folder=out/phase/"actor"/fold/names["Selected"]
    pred=npz(base_folder/"S0"/sid/"prediction.npz")
    old_fixed=fixed_correct(pred,archive,index,pred["level"])
    s1=npz(base_folder/"S1"/sid/"prediction.npz")
    s1_mask=fixed_correct(s1,archive,index,s1["level"])
    if phase=="held":
        before=npz(out.parent/"sonogym-v25-1"/"evaluator"/f"{sid}.npz")
        # Sealed V25.1 references preserve exact original physical bins.
        np.testing.assert_array_equal(index>=0,archive[f"{plan_stage}_fixed_index"]>=0)
        baselines=(before["D0_fixed"], before["D1_fixed"], archive["E0_fixed_correct"],archive["E0_fixed_index"]>=0)
        matched_domains=(index>=0,index>=0,index>=0,archive["E0_fixed_index"]>=0)
    else:
        baselines=(old_fixed,s1_mask,old_fixed,index>=0)
        matched_domains=(index>=0,)*4
    x,visits=scene_coordinates(pred,raw,track_config(root)[2])
    truth,refs=instance_reference(pred,reference,raw,read_json(V8))
    payload={}
    for model,alias in names.items():
        payload[model]={}
        for route in ROUTES:
            folder=out/phase/"actor"/fold/alias/route/sid
            payload[model][route]=arm_score(folder,reference,truth,refs,raw,x,visits,index,archive,baselines,matched_domains,
                                          pred["level"],phase,root)
    receipt(out/phase/"evaluator"/fold/f"{sid}.json",{"sid":sid,"fold":fold,"cohort":plan["cases"][sid]["cohort"],
             "scores":payload,"archive":archive_card["reference_sha256"]})
    print(phase,fold,sid,{m:{r:(x["native"],x["lumbar"]) for r,x in k.items()} for m,k in payload.items()},flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("phase",choices=("lock","reassess","semantic","joint","held"))
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--shard",type=int,default=0)
    a=p.parse_args()
    v17,plan=upstream(a.root)
    if a.phase=="lock":
        lineage(a.root,a.out,plan,v17)
        return
    state=frozen(a.out)
    check(v17/"plan.json",state["v17_plan_sha256"])
    torch.set_num_threads(1)
    for fold,sid in phase_cases(plan,a.phase)[a.shard::a.workers]:
        if a.phase in ("semantic","joint"):
            from .stage1_landmark_v26_train import evaluated_arms
            models=evaluated_arms(a.out,fold,a.phase,state)
        elif a.phase=="held":
            from .stage1_landmark_v26_train import final_arms
            models=final_arms(a.out,fold,state)
        else:
            models={m:model_card(state,fold,m) for m in CONTROLS}
        names=run_models(a.root,a.out,plan,v17,fold,sid,a.phase,models,torch.device("cpu"))
        score_case(a.root,a.out,v17,plan,fold,sid,a.phase,names)


if __name__=="__main__":
    main()
