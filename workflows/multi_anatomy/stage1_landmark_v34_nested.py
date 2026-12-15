"""Restore bilateral geometry, H3 and V27 in the verified V33 nested stacks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v27 import add_candidates
from .stage1_landmark_v27_solver import generate, precedence
from .stage1_landmark_v29_data import PROTOCOL as V29
from .stage1_landmark_v29_geometry import fit_frame, side_labels
from .stage1_landmark_v30 import fill_only
from .stage1_landmark_v33_selector import candidates, run as run_selector, score_card
from .stage1_landmark_v17_data import measured
from .stage1_landmark_v134b_rules import Numbering
from .stage1_landmark_v138_run import config
from .stage1_landmark_v164_actor import H0, P2, point_labels, point_signature
from .stage1_landmark_v81_data import emit, receipt
from .stage1_model_a_v2_actor import measurement, numbering

BASE = Path("experiments/multi_anatomy")
FEATURES = ["repair_boundary_supported", "repair_boundary_signed_probability",
            "local_repair", "whole_reindexing"]
V33_PROTOCOL = BASE / "stage1_model_b_v33/protocol.json"
SOLVER = BASE / "stage1_model_b_v27/protocol.json"


def repair_candidates(card, data, inventory, cfg):
    """Replace connected disagreement groups on the split-local incumbent map."""
    base = {int(i):v for i,v in inventory[card["P2"]]["completed"].items()}
    edge, prob = card["edges"], card["probabilities"]["learned"]
    geometry = {n["id"]:n for n in card["nodes"]}
    output = []
    seen = {c["point_sha256"] for c in inventory}
    for source in inventory:
        donor = {int(i):v for i,v in source["completed"].items()}
        changes = {i for i in donor if donor[i] != base.get(i)}
        eligible = changes & geometry.keys()
        if not eligible:
            continue
        if set(base) <= changes:
            continue  # Keep the whole reindexing hypothesis in the original inventory.
        for region in sorted(eligible, key=lambda i: (-geometry[i]["point_count"],i))[:cfg["per_source_cap"]]:
            neighbors = {j if i==region else i for (i,j),p in zip(edge,prob,strict=True)
                        if region in (i,j) and i in eligible and j in eligible and max(p) >= cfg["strong_edge"]}
            neighborhood = [region] + sorted(neighbors)[:cfg["region_neighbor_cap"]]
            proposed = base | {i:donor[i] for i in neighborhood}
            boundary = [p[proposed[j]-proposed[i]+4] for (i,j),p in zip(edge,prob,strict=True)
                        if (i in neighborhood) != (j in neighborhood) and i in proposed and j in proposed]
            if not boundary or np.mean(boundary) < cfg["minimum_boundary_probability"]:
                continue
            level = point_labels(data["membership"],proposed)
            stamp = point_signature(data["vertex_index"],level)
            if stamp in seen:
                continue
            seen.add(stamp)
            output.append(dict(identity=len(inventory)+len(output),completed=proposed,point_sha256=stamp,
                               provenance=[dict(family="V34-repair",source_id=source["identity"], nodes=neighborhood)],
                               selector_features=[min(len(boundary),10)/10,float(np.mean(boundary)),1,0]))
            if len(output) == cfg["capacity"]:
                return output
    return output


def create_case(folder, sid, card, data, graph_fit, old, cfg):
    mapping = data["raw_to_fused"]
    raw, fused, m = measured(old/"reconstruction/A2"/sid)
    np.testing.assert_array_equal(fused["xyz_mm"],data["xyz_mm"])
    np.testing.assert_array_equal(m,mapping)
    fit = graph_fit["priors_and_s2"]
    solver = graph_fit["solver_protocol"]
    graph, decisions = numbering(data, raw, mapping, fit, graph_fit["signed_edges"],
                                 graph_fit["graph_protocol"], solver, True,
                                 cfg["h3_edge_penalty"],record_rejections=True)
    _,_,old_side,_ = maps(data,card["numbering"])
    frame = fit_frame(data["xyz_mm"],card["nodes"],card["anchors"],
                      json.loads(V29.read_text())["frame"], bilateral=True)
    local, uncertainty = frame.project(data["xyz_mm"])
    bilateral = fill_only(data["semantic"],side_labels(data["semantic"],local,uncertainty),old_side)
    result = {**card, "additional_feature_names": FEATURES, "candidates": list(card["candidates"])}
    known = {v["point_sha256"]:v["identity"] for v in result["candidates"]}
    h3_ids = set()
    for c in decisions["candidates"]:
        if not any(p["family"]=="H3" for p in c["provenance"]):
            continue
        stamp = c["point_sha256"]
        if stamp not in known:
            known[stamp] = len(result["candidates"])
            result["candidates"].append({**c,"identity":known[stamp]})
        h3_ids.add(known[stamp])
    h3_end = len(result["candidates"])
    _,_,observed = measurement(data,raw,mapping)
    model = Numbering(observed,fit["prior"],*config())
    v27 = json.loads(SOLVER.read_text())
    order = precedence(model.by_id,model.prior["spacing"],v27)
    trials = generate(model.by_id,[tuple(x) for x in graph["edges"]],
                      graph["probabilities"]["learned"],graph["anchors"],[],model.prior,model.priors,
                      solver,cfg["v27_edge_penalty"],v27,v27["initial_attempts"])
    structure = {**graph,"baseline_numbering":graph["arms"][H0]["numbering"]}
    result["candidates"] = add_candidates(model,structure,data,result["candidates"],trials,order)
    pre_repair = len(result["candidates"])
    incumbent = result["candidates"][card["P2"]]["completed"]
    for c in result["candidates"]:
        proposed = c["completed"]
        all_shared = incumbent and set(incumbent) <= set(proposed)
        shifts = {proposed[i]-incumbent[i] for i in incumbent} if all_shared else set()
        c["selector_features"] = [0,0,0,int(len(shifts)==1 and 0 not in shifts)]
    result["candidates"] += repair_candidates(result,data,result["candidates"],cfg)
    levels = np.stack([point_labels(data["membership"],c["completed"]) for c in result["candidates"]])
    np.testing.assert_array_equal(levels[:len(data["level"])],data["level"])
    if not np.array_equal(bilateral[data["semantic"] == 2],data["side"][data["semantic"] == 2]):
        raise ValueError("Bilateral geometry changed the SP identity")
    augmented = {**data,"side":bilateral,"level":levels}
    path = folder / "actors" / sid / "maps.npz"
    result["maps"] = emit(path, **augmented)
    result.update(inventory_cutoffs=[len(data["level"]),h3_end,pre_repair,len(levels)],
                  solver_trials=trials, bilateral_change=int((bilateral!=data["side"]).sum()),
                  source_actor=file_sha256(old/"actors"/sid/"actor.json"),
                  H3_only_proposals=sorted(h3_ids),
                  model_c="No independently qualified C3 route in this nested comparison.",
                  h3_proposed_emission=known.get(decisions["candidates"][decisions["arms"][P2]["id"]]["point_sha256"]))
    receipt(path.with_name("actor.json"),result)
    model.clear()
    print("nested",sid,result["inventory_cutoffs"],result["bilateral_change"],flush=True)
    return file_sha256(path.with_name("actor.json"))


def prepare(old,out,cfg,plan):
    previous = candidates(old,plan)
    receipt(out/"plan.json",plan)
    workers = min(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),4)
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        routes = {}
        for route, split in plan["routes"].items():
            root = old/route
            folder = out/route
            graph_file = root/"graph.json"
            graph = sealed(graph_file)
            if graph["fit"]!=split["fit"]:
                raise ValueError("A held anatomy entered anatomical graph fitting")
            receipt(folder/"graph.json",graph)
            saved, jobs = {}, {}
            for sid in split["targets"]:
                card,data,digest,key = previous[sid]
                if key!=route or sid in split["fit"]:
                    raise ValueError(f"Wrong nested source for {sid}")
                actor = folder/"actors"/sid/"actor.json"
                if actor.with_suffix(".sha256").exists():
                    finished = sealed(actor)
                    if finished["source_actor"]!=digest:
                        raise ValueError("Cannot resume a different upstream actor")
                    check(actor.with_name("maps.npz"),finished["maps"])
                    saved[sid] = file_sha256(actor)
                    continue
                jobs[sid] = pool.submit(create_case,folder,sid,card,data,graph,root,cfg)
            routes[route]=(split,folder,saved,jobs)
        for split,folder,saved,jobs in routes.values():
            for sid,job in jobs.items():
                saved[sid] = job.result()
            receipt(folder/"candidate_seal.json",dict(fit=split["fit"],actors=saved,
                                                     priors=file_sha256(folder/"graph.json")))


def compare(root,old,out,plan):
    previous = candidates(old,plan)
    current = candidates(out,plan)
    rows = []
    for phase, key in (("fitting","fit"),("validation","inner"),("opened_outer","held")):
        for sid in plan["roles"][key]:
            orig,raw,_,route = previous[sid]
            card,data,_,_ = current[sid]
            legacy = score_card(root,orig,raw,sid)["info"]
            both = score_card(root,card,data,sid)["info"]
            values = [x["lumbar"] for x in both]
            at = card["inventory_cutoffs"]
            values_orig_side = [r["lumbar"] for r in score_card(root,card,{**data,"side":raw["side"]},sid)["info"]]
            rows.append(dict(case=sid,phase=phase,route=route,den=both[0]["lumbar_den"],
                             original_p2=legacy[orig["P2"]]["lumbar"],bilateral_p2=values[card["P2"]],
                             original_oracle=max(r["lumbar"] for r in legacy),bilateral_oracle=max(values[:at[0]]),
                             h3_oracle=max(values[:at[1]]),v27_oracle=max(values[:at[2]]),
                             repair_oracle=max(values),repair_legacy_side_oracle=max(values_orig_side),
                             candidate_count=len(values),local_repairs=at[-1]-at[-2]))
    write_csv(out/"ablation.csv",rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","old","out","protocol"):
        parser.add_argument(name,type=Path)
    p = parser.parse_args()
    plan = sealed(p.old/"plan.json")
    cfg = json.loads(p.protocol.read_text())["nested"]
    prepare(p.old,p.out,cfg,plan)
    selector_cfg = {**json.loads(V33_PROTOCOL.read_text()),"additional_feature_names":FEATURES}
    run_selector(p.root,p.out,plan,selector_cfg)
    compare(p.root,p.old,p.out,plan)


if __name__ == "__main__":
    main()
