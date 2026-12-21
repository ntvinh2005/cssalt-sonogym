"""Prospective fixed within-image A2 pilot with reference-free candidate selection."""
import argparse
from collections import defaultdict
from pathlib import Path
from time import monotonic
from zipfile import ZipFile

import numpy as np
from scipy.spatial import cKDTree
import torch

from depth_candidates import candidates
from depth_candidates import acc, distances, fresh_totals, opened, point_array, summarize, true_peaks
from depth_candidates import write_csv, write_json
from historical_audit import interval
from score import checkpoint
from workflows.multi_anatomy.stage1_landmark_v6_data import sealed
from workflows.multi_anatomy.stage1_model_a_v2 import WideSurfaceUNet
from workflows.multi_anatomy.stage1_model_a_v3 import configuration


MODEL = "A"
METHODS = ("operational", "window_mass", "continuity", "continuity_and_morphology")
CONFIG = {
    "accept": .45,
    "window_radius_mm": 1.0,
    "peak_separation_min_mm": 2.0,
    "transition_free_mm": 1.0,
    "transition_scale_mm": 2.0,
    "transition_cap": 2.0,
    "visibility_transition_cost": .7,
    "morph_weight": 2.0,
    "shadow_weight": 1.0,
    "morph_bonus_cap": .75,
    "support_scans": "All 16 fixed annotated sweeps, with primary protocols reported separately",
    "simulation": "First four sorted historical-held and first four independent-held anatomies, 48 evenly spaced frames each",
}


def gather(image, rows, offsets):
    expanded = rows[..., None]+np.asarray(offsets)
    ci = np.arange(image.shape[2])[None, None, :, None]
    fi = np.arange(len(image))[:, None, None, None]
    return image[fi, np.clip(expanded, 0, image.shape[1]-1), ci]


def features(probabilities, normalized, valid, spacing):
    rows = true_peaks(probabilities, valid, spacing)
    depth = np.asarray(probabilities[:, :-1], dtype=np.float32)
    indices = round(CONFIG["window_radius_mm"]/spacing)
    neighborhood = np.arange(-indices, indices+1)
    depth_padded = np.pad(depth, ((0, 0), (indices, indices), (0, 0)))
    mass = gather(depth_padded, rows+indices, neighborhood).sum(axis=-1)
    mass[rows < 0] = 0
    none = np.asarray(probabilities[:, -1], dtype=np.float32)
    image = np.asarray(normalized, dtype=np.float32)
    shallow = gather(image, rows, np.arange(-round(2.5/spacing), -round(1/spacing)+1)).mean(-1)
    echo = gather(image, rows, [-1, 0, 1]).max(-1)
    deep = gather(image, rows, np.arange(round(2/spacing), round(4/spacing)+1)).mean(-1)
    margin = (rows*spacing >= 2.5) & (rows*spacing <= (valid.shape[0]-1)*spacing-4)
    # All differences are in the frozen normalized image scale. The signed
    # pre/post contrast bonus excludes shelves touching the raster boundaries.
    row_limit = valid.any(axis=1).sum()
    margin &= rows <= row_limit-1-round(4/spacing)
    bonus = np.where(margin, np.clip(
        CONFIG["morph_weight"]*(echo-shallow) + CONFIG["shadow_weight"]*(shallow-deep),
        -CONFIG["morph_bonus_cap"], CONFIG["morph_bonus_cap"]), 0)
    return rows, mass, none, bonus


def select(rows, mass, none, incumbent_probability, morphology, spacing, operational):
    """Keep the original support envelope and decide depth locally before point admission."""
    n_frames, _, width = rows.shape
    admitted = operational >= 0
    # The original incumbent remains available even if it is not a local
    # window-mass maximum. Other depths need posterior greater than NONE.
    branches = np.concatenate((rows, operational[:, None]), axis=1)
    posterior = np.concatenate((mass, incumbent_probability[:, None]), axis=1)
    # Preserve original depth whenever the alternatives' evidence is insufficient.
    # Pass the exact operational probability to the extra incumbent branch below.
    bonus = np.concatenate((morphology, np.zeros((n_frames, 1, width), np.float32)), axis=1)
    supported = admitted[:, None, :] & (branches >= 0)
    supported[:, :-1] &= posterior[:, :-1] > none[:, None]
    unary = -np.log(np.maximum(posterior, 1e-6))-bonus
    unary[~supported] = np.inf
    unary = np.concatenate((unary, -np.log(np.maximum(none[:, None], 1e-6))), axis=1)
    branch_count = unary.shape[1]
    history = np.empty((width, n_frames, branch_count), dtype=np.int8)
    measured = np.arange(branch_count-1)
    cost = unary[:, :, 0]
    for column in range(1, width):
        change = np.abs(branches[:, :, column-1, None] - branches[:, None, :, column])*spacing
        change = np.minimum(CONFIG["transition_cap"],
                            np.maximum(0, change-CONFIG["transition_free_mm"])/CONFIG["transition_scale_mm"])
        eligible = np.full((n_frames, branch_count, branch_count), CONFIG["visibility_transition_cost"])
        eligible[:, measured[:, None], measured] = change
        eligible[:, -1, -1] = 0
        transitions = cost[:, :, None]+eligible
        history[column] = transitions.argmin(axis=1)
        cost = unary[:, :, column]+transitions.min(axis=1)
    current = cost.argmin(axis=1)
    states = np.empty((n_frames, width), np.int8)
    row_id = np.arange(n_frames)
    for column in range(width-1,-1,-1):
        states[:, column] = current
        if column:
            current = history[column, row_id, current]
    result = np.take_along_axis(np.concatenate((branches, np.full((n_frames, 1, width), -1, np.int16)), axis=1),
                                states[:, None], axis=1)[:, 0]
    if np.any((result >= 0) & ~admitted):
        raise AssertionError("A2 emitted outside the incumbent support envelope")
    return result


def predictions(prob, stages, normalized, valid, spacing):
    op = stages["operational"]
    rows, mass, none, morphology = features(prob, normalized, valid, spacing)
    conf = stages["op_confidence"]
    return {"operational": op, "window_mass": rows[:, 0],
            "continuity": select(rows, mass, none, conf, np.zeros_like(morphology), spacing, op),
            "continuity_and_morphology": select(rows, mass, none, conf, morphology, spacing, op)}


def real(args, evaluator, roster):
    records = []
    for r in roster:
        scan = r["scan_id"]
        cache = args.output/"probabilities"/scan
        prob = np.load(cache/f"{MODEL}.probability.npy", mmap_mode="r")
        raster = evaluator.Raster(r["modality"])
        area = float(raster.valid.sum() * raster.scale**2)
        totals = {method: fresh_totals() for method in METHODS}
        with np.load(cache/f"{MODEL}.candidates.npz") as saved, ZipFile(args.data/f"{scan}.labels.zip") as z:
            entries = evaluator.file_map(z)
            np.testing.assert_array_equal(saved["frame"], [entry[0] for entry in entries])
            operational = {key: saved[key] for key in ("operational","op_confidence")}
            for start in range(0, len(entries), 32):
                group = entries[start:start+32]
                images = [raster.image(evaluator.metaimage(z, entry[1])) for entry in group]
                normalized = evaluator.Batch(images).images[:, 0]
                case = {k:v[start:start+len(group)] for k,v in operational.items()}
                outcome = predictions(prob[start:start+len(group)], case, normalized, raster.valid, raster.scale)
                for i, entry in enumerate(group):
                    ref, _ = raster.mask(evaluator.metaimage(z, entry[2]))
                    if not len(ref):
                        continue
                    tree = cKDTree(ref)
                    for method, decision in outcome.items():
                        points = point_array(raster, decision[i,None])
                        a, b = distances(points, ref, tree)
                        acc(totals[method], a, b, points, area)
        for method, totals in totals.items():
            records.append({"scan": scan, "subject": r["subject_id"], "protocol": r["selection"],
                            "method": method, **summarize(totals)})
        print("A2", scan, len(entries), flush=True)
    return records


def simulation(args):
    v4 = args.v4/"artifacts/model-a-v4"
    membership = sealed(v4/"cohort.json")
    fit = sealed(v4/"held_pass.json")
    model_path, _ = checkpoint(args.root, args.prior, v4, MODEL)
    model = WideSurfaceUNet().eval()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    cfg = configuration()
    records = []
    for cohort in ("historical_held", "independent_held"):
        for anatomy in sorted(membership[cohort])[:4]:
            bank = v4/"banks/held"/anatomy
            from workflows.multi_anatomy.stage1_landmark_v6_data import check
            seal = sealed(bank/"seal.json")
            check(bank/"seal.json", fit["cases"][anatomy])
            for name in ("original.npy", "targets_original.npy"):
                check(bank/name, seal["files"][name])
            images = np.load(bank/"original.npy", mmap_mode="r")
            labels = np.load(bank/"targets_original.npy", mmap_mode="r")
            selection = np.linspace(0, len(images)-1, 48, dtype=int)
            valid = np.ones((200, 150), dtype=bool)
            metrics = defaultdict(lambda: np.zeros(4, dtype=np.int64))
            for start in range(0,len(selection),16):
                indices = selection[start:start+16]
                cased = np.asarray(images[indices], dtype=np.float32)
                with torch.inference_mode():
                    prob = model(torch.from_numpy(cased)).softmax(1)
                    stages = candidates(prob, torch.from_numpy(valid), .5,
                                        round(cfg["neighborhood_mm"]/cfg["spacing_mm"]))
                out = predictions(prob.numpy().astype(np.float16), stages, cased[:,0], valid, .5)
                for key, pred in out.items():
                    for chosen, target in zip(pred, labels[indices], strict=True):
                        scored = (target >= 0) & (chosen >= 0)
                        col_all = np.where(scored)[0]
                        col_truth = np.where((target >= 0) & (target < 200))[0]
                        ref = np.column_stack((target[col_truth],col_truth))*.5
                        if not len(ref):
                            continue
                        points = np.column_stack((chosen[col_all],col_all))*.5
                        a,b = distances(points,ref,cKDTree(ref))
                        metrics[key] += len(a), np.sum(a <= 1), len(b), np.sum(b <= 1)
            for key, values in metrics.items():
                precision = float(values[1]/values[0]) if values[0] else 0
                recall = float(values[3]/values[2])
                f1 = 2*precision*recall/(precision+recall) if precision+recall else 0
                records.append({"anatomy": anatomy, "cohort": cohort, "method": key,
                                "points_predicted": values[0], "points_reference": values[2],
                                "precision_1mm": precision, "recall_1mm": recall, "f1_1mm": f1})
            print("A2 clean simulation", anatomy, flush=True)
    return records


def aggregate(real_records, sim_records, out):
    subjects = defaultdict(lambda: np.zeros(4))
    for row in real_records:
        # All primary groups contain exactly one scan per person. Keep this
        # count-based calculation for protocol groups that may share a person.
        key = row["protocol"],row["method"],row["subject"]
        subjects[key] += [row[k] for k in ("prediction_points","pred_hits_1mm","reference_points","ref_hits_1mm")]
    by = defaultdict(dict)
    subject_rows = []
    for (group, method, unit), count in subjects.items():
        pred, pred_hits, ref, ref_hits = count
        p, r = pred_hits/pred if pred else 0, ref_hits/ref
        f1 = 2*p*r/(p+r) if p+r else 0
        subject_rows.append({"group": group, "method": method, "subject": unit,
                             "precision_1mm": p, "recall_1mm": r, "f1_1mm": f1})
        by[group, method][unit] = (p,r,f1)
    for row in sim_records:
        by[row["cohort"],row["method"]][row["anatomy"]] = tuple(
            row[k] for k in ("precision_1mm","recall_1mm","f1_1mm"))
    rows = []
    for (group, method), parts in sorted(by.items()):
        orig = by[group,"operational"]
        units = sorted(parts)
        assert set(parts) == set(orig)
        current = np.array([parts[u] for u in units])
        base = np.array([orig[u] for u in units])
        delta = interval(current[:, 2], base[:, 2])
        rows.append({"group": group, "method": method, "units": len(units),
                     "precision_1mm": float(current[:,0].mean()), "recall_1mm": float(current[:,1].mean()),
                     "f1_1mm": float(current[:,2].mean()),
                     "f1_delta": delta["mean"], "delta_ci_95_low": delta["ci_low"],
                     "delta_ci_95_high": delta["ci_high"]})
    write_csv(out/"a2_per_subject_private.csv", subject_rows)
    write_csv(out/"a2_per_scan_private.csv", real_records)
    write_csv(out/"a2_by_anatomy.csv", sim_records)
    write_csv(out/"a2_aggregate.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "root", "v4", "prior", "external", "data"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--simulation-only", action="store_true")
    args = parser.parse_args()
    write_json(args.output/"a2_protocol.json", CONFIG)
    start = monotonic()
    sim = simulation(args)
    if args.simulation_only:
        write_csv(args.output/"a2_by_anatomy.csv", sim)
    else:
        evaluator, selected = opened(args)
        aggregate(real(args, evaluator, selected), sim, args.output)
    print("A2 seconds", monotonic()-start, flush=True)
