"""Evaluate only V43 retrospective cells held out from both fitting banks."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import torch

from experiments.multi_anatomy.stage1_v39.structure.archives import arrays, digest, sealed, verified, verified_arrays
from experiments.multi_anatomy.stage1_v40.integration.retrospective_p2.run import V17, apply_p2, domain, inputs, native
from experiments.multi_anatomy.stage1_v41.integration.retention import physical_surface, surface_target
from experiments.multi_anatomy.stage1_v42.coordinator.contracts import identity, real_manifest, role_for
from experiments.multi_anatomy.stage1_v42.coordinator.statistics import paired
from experiments.multi_anatomy.stage1_v42.integration.retrospective import FIELDS, detector_card
from experiments.multi_anatomy.stage1_v42.lineage.reconstruct import write
from workflows.multi_anatomy.stage1_landmark_v12_train import load_joint
from workflows.multi_anatomy.stage1_learned_surface import decode
from workflows.multi_anatomy.stage1_model_a_v2 import WideSurfaceUNet, raw_cloud
from workflows.multi_anatomy.stage1_model_a_v2_evaluate import Geometry
from workflows.multi_anatomy.stage1_model_a_v3 import configuration
from workflows.multi_anatomy.stage1_multilane_clouds import fuse

from ..hybrid.model import SonoFormer, readout
from ..simulation.score import cover, save_arrays
from ..simulation_data.bank import Bank, SCRATCH_SHA256
from ..simulation_data.prepare import lineage


OLD = ("v4_a", "scratch_common", "scratch_001", "v41_replay")
NEW = ("wide_replay", "mixed_f")
POLICIES = ("fixed_045", "real_operating")
P2_FOLDS = (0, 4, 8)
FIXED_THRESHOLD = .45
FUSION_MM = 1.5
FULL_P2 = (4956, 7548)


def read(path):
    return json.loads(path.read_text())


def scope(bank, cases, folds):
    eligible = {}
    overlap = {}
    for role in folds:
        fold = role % 5
        eligible[role] = sorted(set(cases) & set(bank.roster(fold, "test")))
        overlap[role] = {key: len(set(cases) & set(bank.roster(fold, key)))
                         for key in ("fit", "validation", "test")}
    return eligible, overlap


def find_new(args, bank, roles, fold, arm):
    folder = args.real / "fits" / arm / f"fold_{fold:02d}"
    if not (folder / "fit.json").is_file():
        return None
    card = read(folder / "fit.json")
    sim_fold = fold % 5
    if (card["arm"], card["simulator_fold"], card["roles"]["fold"]) != (arm, sim_fold, fold):
        raise ValueError("Retrospective checkpoint tuple changed")
    if identity(card["roles"]) != identity(roles[fold]):
        raise ValueError("Retrospective checkpoint has different complete human roles")
    opts = read(args.protocol)["real"]
    if card["policy"] != opts or card["initial_sha256"] != SCRATCH_SHA256:
        raise ValueError("Retrospective fit does not match the frozen settings or initialization")
    if set(card["simulator_windows"]) != set(bank.roster(sim_fold, "fit")):
        raise ValueError("Executed simulator training roster differs from the canonical role")
    if not 0 < card["exact"][0] <= 1 or not card["simulator_windows"]:
        raise ValueError("Bad threshold or unqualified simulator ancestry")
    weight = folder / "best.pt"
    verified(weight, card["checkpoint_sha256"])
    return card, weight


def old_folder(args, phase, method, fold, case, policy):
    return args.archive / phase / method / str(-1 if method == "v4_a" else fold) / case / policy


def old_record(args, bank, phase, method, fold, role, case, policy, frozen):
    folder = old_folder(args, phase, method, fold, case, policy)
    row = read(folder / "complete.json")
    _, sha, threshold, receipt = detector_card(args, method, role, frozen)
    frame_files = bank.cases[case]["files"]
    coords = method, -1 if method == "v4_a" else fold, case, policy
    if (row["method"], row["fold"], row["anatomy"], row["policy"]) != coords:
        raise ValueError("Archived actor's claimed role differs from requested comparison")
    if (row["checkpoint_sha256"], row["checkpoint_receipt_sha256"]) != (sha, receipt):
        raise ValueError("Archived actor and fitted detector receipt disagree")
    if (row["source_images_sha256"], row["source_rays_sha256"]) != (frame_files["images.npy"], frame_files["rays.npz"]):
        raise ValueError("Archived actor used a different tracked observation stream")
    expected_count = 96 if phase == "surface" else bank.frame_count(case)
    expected_cutoff = FIXED_THRESHOLD if policy == "fixed_045" else threshold
    if row["frames_in_scope"] != expected_count or row["threshold"] != expected_cutoff:
        raise ValueError("Mismatched calibration cutoff or frame coverage")
    return row, folder


def old_artifact(phase, folder, record):
    if phase == "surface":
        path = folder.parent / "predictions.npz"
        verified(path, record["prediction_sha256"])
        return arrays(path)
    src = folder.parent / record["same_prediction_as"] if "same_prediction_as" in record else folder
    pred_path = src / "prediction.npz"
    raw_path = src / "raw.npz"
    for kind, path in (("prediction", pred_path), ("raw", raw_path)):
        verified(path, record[kind + "_sha256"])
    return arrays(pred_path), arrays(raw_path)


def surface_indices(bank, case):
    index = np.linspace(0, bank.frame_count(case) - 1, 96, dtype=int)
    if len(set(index)) != 96:
        raise ValueError("Duplicate reference observations in archived sampling")
    return index


@torch.inference_mode()
def predict(bank, arm, model, case, requested):
    """Reuse simulation window coverage and emit identical, exclusive frame indices."""
    values = []
    if arm == "wide_replay":
        for idx in np.array_split(requested, max(1, (len(requested) + 31) // 32)):
            x = torch.from_numpy(bank.actor(case, idx)["image"]).cuda()
            # The adaptation control was calibrated with bfloat16 inference.
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            values.append((idx, decode(logits.float().softmax(1), 2)))
    else:
        for window, nominal, occurrence in cover(bank, case):
            select = np.isin(occurrence, requested)
            if not select.any():
                continue
            data = bank.actor(case, window)
            to = lambda name: torch.from_numpy(data[name]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(to("image"), to("origin"), to("basis"), view_id=to("lane"))
            values.append((occurrence[select], tuple(a[nominal[select]] for a in readout(result))))
    observed = np.concatenate([idx for idx, _ in values])
    order = np.argsort(observed)
    np.testing.assert_array_equal(observed[order], requested)
    output = [torch.cat([v[k] for _, v in values]).cpu().numpy()[order] for k in range(3)]
    if not all(np.isfinite(a).all() for a in output):
        raise ValueError("Non-finite depth or mass produced by adaptation inference")
    return dict(index=requested, **dict(zip(("row", "mass", "none"), output, strict=True)))


def materialize(args, bank, arm, fold, case, card, weight, phase, model, downstream):
    root = args.output / phase / arm / str(fold) / case
    root.mkdir(parents=True, exist_ok=True)
    requested = surface_indices(bank, case) if phase == "surface" else np.arange(bank.frame_count(case))
    observation = bank.cases[case]["files"]
    signature = dict(phase=phase, fold=fold, method=arm, frames=len(requested), case=case,
                     checkpoint_sha256=card["checkpoint_sha256"], inputs=observation,
                     threshold=card["exact"][0], source_sha256=digest(__file__),
                     prototype="retrospective-P2 integer lattice, calibrated measured positions",
                     simulator_fold=card["simulator_fold"], trace_sha256=card["trace_sha256"])
    path = root / "depths.npz"
    receipt = root / "complete.json"
    if receipt.exists():
        past = read(receipt)
        if any(past.get(k) != v for k, v in signature.items()):
            raise ValueError("Retrospective replay signature changed")
        verified(path, past["decoded_sha256"])
        return past
    if card["checkpoint_sha256"] != digest(weight) or case in card["simulator_windows"]:
        raise ValueError("Retrospective cell reaches adaptation training")
    if case not in bank.roster(card["simulator_fold"], "test"):
        raise ValueError("Retrospective cell is outside the sealed simulator outer role")
    if phase == "surface":
        reuse = args.output / "p2" / arm / str(fold) / case
        if (reuse / "complete.json").is_file():
            whole = read(reuse / "complete.json")
            if (whole["inputs"], whole["checkpoint_sha256"], whole["source_sha256"]) != (
                    observation, card["checkpoint_sha256"], signature["source_sha256"]):
                raise ValueError("Retrospective center replay changed between phases")
            whole_path = reuse / "depths.npz"
            verified(whole_path, whole["decoded_sha256"])
            decoded = {k: v[requested] for k, v in arrays(whole_path).items()}
        else:
            decoded = predict(bank, arm, model, case, requested)
    else:
        decoded = predict(bank, arm, model, case, requested)
    save_arrays(path, decoded)
    if phase == "p2":
        pose = bank.public(case)[1]
        cfg, context, joint = downstream
        outputs = {}
        for policy in POLICIES:
            cutoff = FIXED_THRESHOLD if policy == "fixed_045" else card["exact"][0]
            raw = raw_cloud(pose, [decoded[k] for k in ("row", "mass", "none")], cutoff, cfg)
            actor, anchor = apply_p2(raw, fuse(raw, FUSION_MM), context, joint)
            target = root / policy
            target.mkdir(parents=True, exist_ok=True)
            rawpath, predpath = target / "raw.npz", target / "prediction.npz"
            save_arrays(rawpath, raw)
            save_arrays(predpath, {k: actor[k] for k in FIELDS})
            outputs[policy] = dict(prediction_sha256=digest(predpath), raw_sha256=digest(rawpath),
                                   qualified_anchor=bool((anchor or {}).get("anchor", {}).get("valid")))
        signature["outputs"] = outputs
    signature["decoded_sha256"] = digest(path)
    write(receipt, signature)
    return signature


def p2_metrics(actor, raw, ref, geometry, baseline):
    seen, correct, index = domain(actor, ref)
    old_seen, old_correct, _ = baseline
    lumbar = ref["part"] < 3
    native_hit, native_den = native(geometry, raw, actor)
    assigned = actor["level"][index[seen & lumbar]]
    recovered = correct & ~old_correct
    damaged = old_correct & ~correct
    old = int((old_correct & lumbar).sum())
    net = int((correct & lumbar).sum()) - old
    gain, loss = int((recovered & lumbar).sum()), int((damaged & lumbar).sum())
    if net != gain - loss:
        raise ValueError("Gain and damage do not account for the P2 change")
    return dict(joint=old + net, den=int(lumbar.sum()), gained=gain, damaged=loss,
                retained=int((correct & old_correct & lumbar).sum()), old=old,
                measured=int((seen & lumbar).sum()), missing=int((~seen & lumbar).sum()),
                shared_support=int((old_seen & seen & lumbar).sum()), unnumbered=int((assigned <= 0).sum()),
                full_joint=int(correct.sum()), full_den=len(ref["xyz"]),
                full_gained=int(recovered.sum()), full_damaged=int(damaged.sum()),
                native_correct=native_hit, native_den=native_den,
                raw_points=len(raw["xyz_mm"]), fused_points=len(actor["xyz_mm"]))


def historical_parity(args, bank, cases, frozen):
    refs = {
        case: verified_arrays(args.root / V17 / "evaluation" / f"{case}.npz", "reference_sha256")[0]
        for case in cases
    }
    observations = {}
    counts = Counter()
    for case, ref in refs.items():
        saved, folder = old_record(args, bank, "p2", "v4_a", -1, None, case, "fixed_045", frozen)
        actor, _ = old_artifact("p2", folder, saved)
        observations[case] = domain(actor, ref)
        lumbar = ref["part"] < 3
        counts.update(joint=int((observations[case][1] & lumbar).sum()), den=int(lumbar.sum()))
    if (counts["joint"], counts["den"]) != FULL_P2:
        raise ValueError("Independent V4 A historical full-scope parity failed")
    return refs, observations, counts


def write_rows(path, rows):
    if rows:
        with path.open("w", newline="") as out:
            writer = csv.DictWriter(out, sorted({field for row in rows for field in row}))
            writer.writeheader()
            writer.writerows(rows)


def report(rows, phase):
    score = (lambda r: r["joint"] / r["den"]) if phase == "p2" else (lambda r: r["f1_1mm"])
    out = {}
    for policy in POLICIES:
        book = {(r["method"], r["fold"], r["case"]): r for r in rows if r["policy"] == policy}
        for method in (*OLD, *NEW):
            group = {(fold, case): r for (m, fold, case), r in book.items() if m == method}
            if not group:
                continue
            by_case = defaultdict(list)
            for key, row in group.items():
                by_case[key[1]].append(score(row))
            view = dict(eligible_anatomies=len(by_case), folds=len({key[0] for key in group}),
                        role_case_rows=len(group),
                        macro=float(np.mean([np.mean(v) for v in by_case.values()])))
            if phase == "p2":
                view.update({k: sum(r[k] for r in group.values()) for k in
                             ("joint", "den", "gained", "damaged", "retained", "old", "measured",
                              "missing", "shared_support", "unnumbered", "full_joint", "full_den",
                              "full_gained", "full_damaged", "native_correct", "native_den",
                              "raw_points", "fused_points")})
            for base in ("v4_a", "wide_replay"):
                if method == base or (base == "wide_replay" and method != "mixed_f"):
                    continue
                differences = defaultdict(list)
                pooled_gain = pooled_den = 0
                for (fold, case), row in group.items():
                    other = book[base, fold, case]
                    if row["input_rays"] != other["input_rays"] or row["frames"] != other["frames"]:
                        raise ValueError("Paired retrospective rows used different source observations")
                    differences[case].append(score(row) - score(other))
                    if phase == "p2":
                        if row["den"] != other["den"]:
                            raise ValueError("Matched P2 rows used different fixed denominators")
                        pooled_gain += row["joint"] - other["joint"]
                        pooled_den += row["den"]
                view["paired_minus_" + base] = paired([float(np.mean(v)) for v in differences.values()])
                if pooled_den:
                    view["paired_minus_" + base].update(pooled_delta=pooled_gain / pooled_den,
                                                         pooled_delta_bins=pooled_gain)
            out[policy + "_" + method] = view
    return out


def evaluate(args, bank, roster, eligible, frozen, downstream, references, old):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Retrospective evaluation expects one allocated L4")
    all_rows = defaultdict(list)
    outcomes = Counter()
    for fold, cases in eligible.items():
        fits = {arm: find_new(args, bank, roster, fold, arm) for arm in NEW}
        if not all(fits.values()):
            outcomes["unavailable_paired_folds"] += 1
            for arm in NEW:
                outcomes[f"missing_{arm}"] += int(not fits[arm])
            continue
        if len({fits[arm][0]["trace_sha256"] for arm in NEW}) != 1:
            raise ValueError("Mixed F and Wide did not see identical fitting observations")
        phases = ("p2", "surface") if fold in P2_FOLDS else ("surface",)
        for arm, (receipt, weight) in fits.items():
            model = SonoFormer("F") if arm == "mixed_f" else WideSurfaceUNet()
            model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True))
            model = model.cuda().eval()
            for case in cases:
                for phase in phases:
                    materialize(args, bank, arm, fold, case, receipt, weight, phase, model, downstream)
        for case in cases:
            targets = surface_target(args, case, bank.data / "supervision" / case, bank.public(case)[0].shape)
            geom = None
            if "p2" in phases:
                # V42 native ownership uses its original V3 registered ray targets.
                original_rays = arrays(bank.data / "supervision" / case / "rays.npz")
                geom = Geometry(args.root, case, bank.cases[case], original_rays)
            for phase in phases:
                index = surface_indices(bank, case) if phase == "surface" else np.arange(bank.frame_count(case))
                truth = targets[index] if phase == "surface" else None
                for method in (*OLD, *NEW):
                    for policy in POLICIES:
                        if method in OLD:
                            card, folder = old_record(args, bank, phase, method, fold, roster[fold], case, policy, frozen)
                            observation = old_artifact(phase, folder, card)
                            threshold = card["threshold"]
                        else:
                            folder = args.output / phase / method / str(fold) / case
                            card = read(folder / "complete.json")
                            threshold = FIXED_THRESHOLD if policy == "fixed_045" else card["threshold"]
                            if phase == "surface":
                                decoded = folder / "depths.npz"
                                verified(decoded, card["decoded_sha256"])
                                observation = arrays(decoded)
                            else:
                                observation = old_artifact(phase, folder / policy, card["outputs"][policy])
                        common = dict(method=method, policy=policy, case=case, fold=fold, threshold=threshold,
                                      frames=len(index), input_rays=bank.cases[case]["files"]["rays.npz"],
                                      checkpoint_sha256=card["checkpoint_sha256"])
                        if phase == "surface":
                            np.testing.assert_array_equal(observation["index"], index)
                            scores = physical_surface([observation[k] for k in ("row", "mass", "none")], truth,
                                                      policy, threshold)
                        else:
                            scores = p2_metrics(*observation, references[case], geom, old[case])
                        all_rows[phase].append(dict(common, **scores))
        outcomes["completed_paired_folds"] += 1
        print("RETROSPECTIVE PAIRED", fold, len(cases), ",".join(phases), flush=True)
    return all_rows, outcomes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("audit", "evaluate"))
    for name in ("root", "v4", "adapt-fit", "archive", "v41", "real", "roster", "output",
                 "anatomy-folds", "simulator-data", "scratch-lineage", "reserve", "protocol"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    bank = Bank(args.root, args.anatomy_folds, args.simulator_data)
    lineage(bank, args.scratch_lineage, args.reserve)
    dataset, cases, paths, downstream, _ = inputs(args)
    if set(dataset["cases"]) != set(bank.cases):
        raise ValueError("Retrospective evaluation dataset differs from frozen simulator bank")
    v4_cohort = sealed(args.v4 / "cohort.json")
    if set(cases) & set(v4_cohort["fit_28"]):
        raise ValueError("V41 replay historical simulation ancestry intersects the retrospective cohort")
    roles = {r["fold"]: r for r in real_manifest(args.roster)["folds"]}
    eligible, overlaps = scope(bank, cases, roles)
    refs, old, baseline = historical_parity(args, bank, cases, paths["v4_a"])
    p2_cases = {c for fold in P2_FOLDS for c in eligible[fold]}
    restrict_baseline = Counter()
    for case in p2_cases:
        mask = refs[case]["part"] < 3
        restrict_baseline.update(joint=int((old[case][1] & mask).sum()), den=int(mask.sum()))
    out = dict(historical_p2_parity=baseline, fit_validation_and_test_overlap_counts=overlaps,
               historical_scope_anatomies=len(cases), restricted_p2_v4_baseline=restrict_baseline,
               historically_clean_surface_cells=sum(map(len, eligible.values())),
               historically_clean_p2_cells=sum(len(eligible[f]) for f in P2_FOLDS),
               full_scope_unavailable="Simulator fit or validation ancestry overlaps the 12-case retrospective cohort")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "evaluate":
        cfg = configuration()
        if cfg["voxel_mm"] != FUSION_MM:
            raise ValueError("Historical fusion contract changed")
        joint = load_joint(downstream["model_b"], torch.device("cpu"))
        rows, availability = evaluate(args, bank, roles, eligible, paths["v4_a"],
                                      (cfg, downstream, joint), refs, old)
        out.update(new_paired_availability=availability,
                   matched_scores={phase: report(table, phase) for phase, table in rows.items()})
        for phase, table in rows.items():
            write_rows(args.output / f"{phase}_private.csv", table)
    write(args.output / f"{args.stage}_summary.json", out)
    print(json.dumps(out, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
