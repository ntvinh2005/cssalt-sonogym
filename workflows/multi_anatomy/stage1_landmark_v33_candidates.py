"""Fit each anatomical stack locally, then generate complete measured maps."""

from itertools import combinations
import os
from pathlib import Path

import numpy as np
import torch

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v9_model import supervision
from .stage1_landmark_v11_data import V9
from .stage1_landmark_v11_model import centered, geometry
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v131_run import qualified_anchor
from .stage1_landmark_v134b_priors import central_geometry, level_counts, overview, per_arm, qualified_owners
from .stage1_landmark_v134b_rules import Numbering
from .stage1_landmark_v135a_rank import altered, differences, fit as fit_ranker, scale_for, with_utilities
from .stage1_landmark_v138_run import config
from .stage1_landmark_v161_graph import topology
from .stage1_landmark_v162_relation import LEARNED, design, fit as fit_signed_edges
from .stage1_landmark_v164_actor import P1A, P2, point_labels, point_signature
from .stage1_landmark_v17 import Fit, decode_case, validation
from .stage1_landmark_v17_data import SPEC as V17_SPEC, V3, measured
from .stage1_landmark_v26_train import reliable_rays
from .stage1_landmark_v29_data import PROTOCOL as V29
from .stage1_landmark_v29_geometry import fit_frame, side_labels
from .stage1_landmark_v30 import fill_only
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v5_data import reject_conflicting_voxels, transfer
from .stage1_landmark_v6_data import V5CFG
from .stage1_model_a_v2_actor import measurement, numbering
from .stage1_model_a_v2_evaluate import Geometry


V91 = Path("experiments/multi_anatomy/stage1_model_b_v9_1/protocol.json")
V26 = Path("experiments/multi_anatomy/stage1_model_b_v26/protocol.json")
FORMS = Path("experiments/multi_anatomy")
NAME = "J-Long"


def scene(cloud, device):
    raw, fused, index = measured(cloud)
    xyz = fused["xyz_mm"]
    if not len(xyz):
        raise ValueError("The silhouette reconstruction produced no measured support")
    return {"xyz": xyz, "vertex_index": np.arange(len(xyz)),
            "shape": torch.as_tensor(centered(xyz, read_json(V9)), device=device),
            "geometry": geometry(xyz, device), "raw_to_fused": index}, raw, fused


def supervision_for(root, sid, raw, fused, index, source):
    path = root / V3 / "supervision" / sid / "rays.npz"
    check(path, source["files"]["rays.npz"])
    g = Geometry(root, sid, source, npz(path))
    ref, transfer_receipt = g.native(raw, fused, {"raw_to_fused": index})
    ref["transfer_receipt"] = transfer_receipt
    props = (g.r2, g.proposal, g.valid, g.boundary, g.owners, g.tree, V5CFG)
    tr, tf = (transfer(c, *props) for c in (raw, fused))
    conflicts = reject_conflicting_voxels(raw, fused, tr, tf, 1.5)
    q, supports = reliable_rays(raw, index, ref, tr, tf, read_json(V26))
    if np.any(q & conflicts):
        raise ValueError("Conflicting ray supervision admitted")
    return ref, q, supports


def fitting_scene(root, sid, cloud, out, device, source):
    row, raw, fused = scene(cloud, device)
    ref, trust, supports = supervision_for(root, sid, raw, fused, row["raw_to_fused"], source)
    target = ref["part"].astype(np.int64)
    scfg = read_json(V9)
    pairs = supervision(row["xyz"], ref["truth"], target, scfg["hard_negative_distance_mm"], 61)
    row.update(ref=ref, refs=ref["references"], target=torch.as_tensor(target, device=device),
               semantic_count=int((target >= 0).sum()),
               pairs=[(torch.as_tensor(at, device=device), torch.as_tensor(g, device=device), n,
                       torch.as_tensor(p, device=device), torch.as_tensor(q, device=device))
                      for at, g, n, p, q in pairs])
    sha = emit(out / f"{sid}.npz", **{k: ref[k] for k in ("part", "owner", "truth", "side")},
               verified_rays=trust, supporting_frames=supports)
    receipt(out / f"{sid}.json", {"arrays": sha, "actor": file_sha256(cloud / "actor.json"),
                                "source": source["source_hashes"], **ref["transfer_receipt"]})
    return row, raw


def fit_decoder(model, scenes, cfg):
    base = read_json(V91)
    values = []
    for factor in cfg["decoder_factors"]:
        setting = {"decoder": base, "decoder_factor": factor}
        values.append({"factor": factor, **validation(model, scenes, setting)})
    chosen = max(values, key=lambda x: (x["strict"], -abs(x["factor"] - 1)))
    return {"decoder": base, "decoder_factor": chosen["factor"]}, values


def fitting_evidence(pred, raw, ref):
    x, _, rec = measurement(pred, raw, pred["raw_to_fused"])
    good = {NAME: qualified_owners(pred, rec["rows"], ref)}
    centers = central_geometry(x, ref)
    return ({NAME: rec}, {"centers": centers, "owners": good,
                         "counts": {NAME: {str(i): hist for i, hist in level_counts(pred, ref).items()}},
                         "reference_edge": qualified_anchor(x, ref, config()[1]),
                         "qualified_targets": int((ref["lumbar"] & np.isin(ref["part"], range(3))).sum())})


def graph_parameters(records, cfg):
    graph_cfg = read_json(FORMS / "stage1_model_b_v16_1/protocol.json")
    solver_cfg = read_json(FORMS / "stage1_model_b_v16_0/protocol.json")
    priors = per_arm(records, NAME, overview(records), config()[0])
    graphs, pools, preferences, pair_sources = {}, {}, {}, {}
    for sid, (actor, ref) in records.items():
        n = Numbering(actor[NAME], priors, *config())
        pools[sid] = n.verification_pool()
        natural = with_utilities(pools[sid], ref, NAME)
        pairs = differences(natural, cap=96)
        pair_sources[sid] = {"natural": len(pairs), "controlled": 0}
        if not len(pairs):
            controls = with_utilities(altered(n, pools[sid]), ref, NAME)
            pairs = differences(natural, controls, cap=96)
            pair_sources[sid]["controlled"] = len(pairs)
        preferences[sid] = {"real": [pairs]}
        spacing = n.prior["spacing"]
        edge = set(topology(n.by_id, spacing, graph_cfg, solver_cfg, "E2"))
        owner = ref["owners"][NAME]
        eligible = list(combinations(sorted(owner), 2))
        if eligible:
            f, b, g = design(n.by_id, eligible, spacing, n.priors)
            truth = np.array([owner[j]-owner[i]+4 for i, j in eligible], dtype=int)
            graphs[sid] = (f, b, g, truth, np.array([x in edge for x in eligible]))
        n.clear()
    rank = fit_ranker(preferences, cfg["selector_regularization"], 0.)
    rank["pair_sources"] = pair_sources
    setup = {"prior": priors, "head": rank, "policy": [.25, "cautious"],
             "margin_unit": scale_for(pools.values(), rank)}
    edge_model = fit_signed_edges(graphs, .05, .3)
    signed = {"models": {LEARNED: edge_model}, "parameters": {LEARNED: [.05, 1.]},
              "confidence_threshold": .65}
    return setup, signed, graph_cfg, solver_cfg


def write_candidates(out, sid, pred, raw, checkpoint, cloud, states):
    dst = out / sid
    graph, decisions = numbering(pred, raw, pred["raw_to_fused"], *states, record_rejections=True)
    base = decisions["arms"][P2]
    level, _, old_side, _ = maps(pred, base["numbering"])
    frame = fit_frame(pred["xyz_mm"], graph["nodes"], graph["anchors"],
                      read_json(V29)["frame"], bilateral=False)
    local, uncertainty = frame.project(pred["xyz_mm"])
    geo = side_labels(pred["semantic"], local, uncertainty)
    side = fill_only(pred["semantic"], geo, old_side)

    arrays, records = [], []
    for c in decisions["candidates"]:
        labels = point_labels(pred["membership"], {int(i): j for i, j in c["completed"].items()})
        sig = point_signature(pred["vertex_index"], labels)
        if sig != c["point_sha256"]:
            raise ValueError("Inventory changed during completion")
        if c["identity"] != len(arrays):
            raise ValueError("Candidate identities must index the sealed array")
        arrays.append(labels)
        records.append(c)
    if not np.array_equal(arrays[base["id"]], level):
        raise ValueError("P2 fallback does not identify a complete inventory map")

    measured_sha = emit(dst / "maps.npz", **pred, side=side, level=np.stack(arrays),
                        lateral_mm=local[:, 1], side_uncertainty_mm=uncertainty)
    receipt(dst / "actor.json", {"anatomy": sid, "maps": measured_sha, "model_b": checkpoint,
                                "cloud": file_sha256(cloud / "actor.json"), "fit_graph": file_sha256(out.parent/"graph.json"),
                                "candidates": records, "P2": base["id"], "S2": decisions["arms"][P1A]["id"],
                                "P2_decisions": decisions["p2"], "nodes": graph["nodes"],
                                "edges": graph["edges"], "anchors": graph["anchors"],
                                "numbering": base["numbering"], "graph_arm": "H2",
                                "probabilities": graph["probabilities"], "solvers": graph["constrained"],
                                "frame": frame.describe([float(local[:, 0].min()), float(local[:, 0].max())])})
    print("Completed actor inventory", sid, len(level), len(arrays), flush=True)
    return file_sha256(dst / "actor.json")


def fit_and_generate(root, out, plan, cfg):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0")
    dataset = sealed(root / V3 / "dataset.json")
    all_targets = set(plan["roles"]["inner"] + plan["roles"]["held"])
    training_cfg = read_json(V17_SPEC)
    for route_name, route in plan["routes"].items():
        path = out / route_name
        if (path / "candidate_seal.json").exists():
            old = sealed(path / "candidate_seal.json")
            for sid, digest in old["actors"].items():
                check(path / "actors" / sid / "actor.json", digest)
            continue
        if set(route["fit"]) & (set(route["targets"]) | all_targets):
            raise ValueError("A nested nomination entered upstream fitting")
        route_plan = sealed(path / "plan.json")
        assert route_plan["fit"] == route["fit"]
        cloud = path / "reconstruction/A2"
        fit_a = sealed(path / "fits" / route_name / "A2/seal.json")
        if fit_a["split"]["fit"] != route["fit"] or fit_a["initialization"] is not None:
            raise ValueError("Model A dependencies diverge from the nested split")
        supervised = {sid: fitting_scene(root, sid, cloud / sid, path / "upstream_evaluator", device,
                                         dataset["cases"][sid]) for sid in route["fit"]}
        fit_b = Fit("E3", path / "fits-b", device, training_cfg, cfg["seed"])
        training = {sid: {"D1": s} for sid, (s, _) in supervised.items()}
        split = {"fit": route["fit"], "inner": [], "held": route["targets"]}
        chk = path / "fits-b/E3/training.json"
        if chk.exists():
            card_b = sealed(chk)
            if any(card_b[k] != v for k, v in split.items()):
                raise ValueError("Model B checkpoint differs from the nested split")
            check(fit_b.checkpoint, card_b["checkpoint"])
            fit_b.model.load_state_dict(torch.load(fit_b.checkpoint, map_location=device, weights_only=True))
        else:
            fit_b.advance(cfg["model_b_passes"], training, {}, {}, training_cfg, cfg["seed"], final=True)
            card_b = fit_b.seal(route_name, split, path / "plan.json")
        ckpt = card_b["checkpoint"]
        decoder, trials = fit_decoder(fit_b.model, {sid: s for sid, (s, _) in supervised.items()}, cfg)
        receipt(path / "decoder.json", {"fit": route["fit"], "chosen": decoder, "fitting_scores": trials})
        records = {sid: fitting_evidence(decode_case(fit_b.model, s, decoder), raw, s["ref"])
                   for sid, (s, raw) in supervised.items()}
        setup, signed, graph_cfg, solver_cfg = graph_parameters(records, cfg)
        receipt(path / "graph.json", {"fit": route["fit"], "priors_and_s2": setup, "signed_edges": signed,
                                      "graph_protocol": graph_cfg, "solver_protocol": solver_cfg,
                                      "model_c": "missing", "job": os.getenv("SLURM_JOB_ID")})
        states = (setup, signed, graph_cfg, solver_cfg, False, None)
        saved = {}
        for sid in route["targets"]:
            data, raw, _ = scene(cloud / sid, device)
            pred = decode_case(fit_b.model, data, decoder)
            saved[sid] = write_candidates(path / "actors", sid, pred, raw, ckpt, cloud / sid, states)
        receipt(path / "candidate_seal.json", {"fit": route["fit"], "targets": route["targets"], "actors": saved,
                                              "model_a": fit_a["checkpoint"], "model_b": ckpt,
                                              "priors": file_sha256(path / "graph.json"),
                                              "decoder": file_sha256(path / "decoder.json")})
