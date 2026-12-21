"""Score sealed Sacrum predictions and their effect on absolute numbering."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.multi_anatomy.stage1_v39.structure.archives import (
    digest, index_for, preservation, score, sealed, verified_arrays,
)
from .train import csv_out, json_out

BASELINES = ("E0-S1", "E0-original", "Official-original")
BOOTSTRAPS = 10_000


def author_groups(base):
    # The cached incumbent's existing sequence supplies the grouping and gaps only.
    lv = np.asarray(base["levels"])[0]
    groups = np.where(np.isin(base["part"], (0, 1, 2)) & (lv > 0), lv, -1)
    gap_order = {int(label): -int(label) for label in np.unique(groups[groups >= 0])}
    return groups, gap_order


def associate(xyz, groups, order, event):
    levels = np.zeros(len(groups), dtype=np.int8)
    edge, next_ = event["edge"], event["adjacent"]
    if edge is None or next_ is None or not (3 <= edge - next_ <= 65):
        return levels, None, "unresolved_anchor_pair"
    centers = {g: float(np.median(xyz[groups == g, 0])) for g in order if np.sum(groups == g) >= 12}
    if not centers:
        return levels, None, "unresolved_measured_group"
    candidates = sorted((abs(center - next_), g) for g, center in centers.items() if center < edge - 3)
    if not candidates or candidates[0][0] > 12 or (len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 2.0):
        return levels, None, "ambiguous_first_group"
    g0 = candidates[0][1]
    for group, center in centers.items():
        projected = 5 - (order[group] - order[g0])
        # Group order runs cranially. Require the actor-measured center to agree.
        if 1 <= projected <= 5 and (group == g0 or center < centers[g0] - 3):
            levels[groups == group] = projected
    return levels, int(g0), "numbered_from_measured_anchor"


def actor_results(root, mode):
    values = {}
    for path in sorted((root / mode).glob("*/actor.json")):
        data = json.loads(path.read_text())
        fit = json.loads(path.with_name("fit.json").read_text())
        if data["checkpoint_sha256"] != fit["checkpoint_sha256"] or digest(path.with_name("checkpoint.pt")) != fit["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed after held inference {path}")
        if set(data["outputs"]) != set(data["fold"]["test"]) or set(data["outputs"]) & (set(fit["split"]["train"]) | set(fit["split"]["validation"])):
            raise ValueError("Actor output includes seen anatomy or omits held anatomy")
        if set(data["outputs"]) & set(values):
            raise ValueError("Overlapping held folds")
        values.update(data["outputs"])
    return values


def anchor_preserved(event, historical, reference, tolerance=3.0):
    if historical is None:
        return event is not None
    if event is None:
        return False
    if not np.isfinite(reference):
        return True
    return abs(event - reference) <= abs(historical - reference) + tolerance


def old_position(info):
    anchor = info["records"][0]["anchor"]
    return float(-anchor["s"]) if anchor and anchor["valid"] else None


def optional_error(x, y):
    return abs(x-y) if x is not None and np.isfinite(y) else None


def fixed_evaluate(args):
    outputs = {mode: actor_results(args.output, mode) for mode in ("boundary", "transition")}
    root = args.shared / "sonogym-v34" / "repair"
    maps = sealed(root / "actor_seal.json")["maps"]
    if any(set(files) != set(maps) for files in outputs.values()):
        raise ValueError("Held predictions do not cover the entire frozen V34 inventory")
    rows, safeguards = [], []
    for case, path in sorted(maps.items()):
        pathname = Path(path)
        fold = pathname.parents[1].name
        base, info = verified_arrays(pathname.with_suffix(".npz"))
        reference, _ = verified_arrays(args.reference / f"{case}.npz", "reference_sha256")
        groups, order = author_groups(base)
        xyz, original = base["xyz_mm"], base["levels"][0]
        index = index_for(xyz, reference)
        np.testing.assert_array_equal(index, reference["E0_fixed_index"])
        lumbar = reference["part"] < 3
        nearest = index.clip(min=0)
        seen, _, incumbent = score(base, original, index, reference)
        targets = args.output / "supervision" / f"{case}.npz"
        with np.load(targets, allow_pickle=False) as t:
            edge, adjacent, transition = t["landmarks"]
        inventory = args.shared / "sonogym-v32" / "inventory" / fold / case
        baselines = {}
        cohort = None
        for name in BASELINES:
            old, card = verified_arrays(inventory / f"{name}.npz")
            b_index = index_for(old["xyz_mm"], reference)
            b_seen, _, good = score(old, old["levels"][0], b_index, reference)
            baselines[name] = (b_seen, good, old_position(card))
            cohort = card["cohort"]
        prediction_0 = old_position(info)
        predicted_l5 = groups == 5
        old_neighbor = float(np.median(xyz[predicted_l5, 0])) if predicted_l5.any() else None
        all_predictions = {
            "V34": (original, prediction_0, old_neighbor, None, "incumbent"),
        }
        for mode, result in outputs.items():
            pred = result[case]
            np.testing.assert_equal(pred["input_sha256"], digest(args.cache / "actor" / f"{case}.npz"))
            levels, _, status = associate(xyz, groups, order, pred)
            all_predictions[mode] = (levels, pred["edge"], pred["adjacent"], pred["transition"], status)
            all_predictions[mode + "_fallback"] = (
                levels if status == "numbered_from_measured_anchor" else original,
                pred["edge"] if status == "numbered_from_measured_anchor" else prediction_0,
                pred["adjacent"] if status == "numbered_from_measured_anchor" else old_neighbor,
                pred["transition"],
                status,
            )
        for name, (levels, event, next_, middle, status) in all_predictions.items():
            _, parts, correct = score(base, levels, index, reference)
            l5 = (levels[nearest] == 5) & lumbar & seen
            l5_ref = (reference["owner"] == 5) & lumbar & seen
            den = int(lumbar.sum())
            native = reference["E0_reference_part"]
            owner = reference["E0_reference_level"]
            native_qualified = np.isin(native,(0,1,2)) & np.isin(owner,(1,2,3,4,5))
            rows.append(dict(anatomy=case, cohort=cohort, mode=name, status=status,
                             joint=int((correct & lumbar).sum()), den=den, full=int(correct.sum()),
                             full_den=len(lumbar), matched=int((seen & lumbar).sum()),
                             correct_level=int((parts[1] & lumbar).sum()),
                             native_level_correct=int(((levels == owner) & native_qualified).sum()),
                             native_level_den=int(native_qualified.sum()),
                             gained=int((correct & ~incumbent & lumbar).sum()),
                             damaged=int((incumbent & ~correct & lumbar).sum()),
                             abstention_bins=int((seen & lumbar & (levels[nearest] <= 0)).sum()),
                             l5_predicted=int(l5.sum()), l5_reference=int(l5_ref.sum()),
                             l5_correct=int((l5 & l5_ref).sum()),
                             anchor_error_mm=optional_error(event, edge), anchor_emitted=event is not None,
                             anchor_target_qualified=bool(np.isfinite(edge)), anchor_edge_x_mm=event,
                             adjacent_error_mm=optional_error(next_, adjacent), adjacent_emitted=next_ is not None,
                             adjacent_target_qualified=bool(np.isfinite(adjacent)),
                             transition_error_mm=optional_error(middle, transition),
                             transition_target_qualified=bool(np.isfinite(transition))))
            for compare, (support, old, old_anchor) in baselines.items():
                changes = preservation(correct, seen, old, support, lumbar,
                                       anchor_preserved(event, old_anchor, edge))
                for domain in ("lumbar", "full"):
                    safeguards.append(dict(anatomy=case, cohort=cohort, mode=name, comparator=compare,
                                           domain=domain, anchor_ok=changes["anchor_ok"], **changes[domain]))
    csv_out(args.output / "per_anatomy.csv", rows)
    csv_out(args.output / "preservation.csv", safeguards)
    summary = summarize(rows, "V34", "mode")
    json_out(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=1), flush=True)


def summarize(rows, baseline_mode, method):
    base = {row["anatomy"]: row for row in rows if row[method] == baseline_mode}
    draws = np.random.default_rng(40211).integers(0, len(base), size=(BOOTSTRAPS, len(base)))
    summary = {}
    for mode in sorted({row[method] for row in rows}):
        cases = sorted((row for row in rows if row[method] == mode), key=lambda row: row["anatomy"])
        old = np.array([base[row["anatomy"]]["joint"] for row in cases])
        new = np.array([row["joint"] for row in cases])
        n = np.array([row["den"] for row in cases])
        rates = new/n
        delta = new - old
        interval = 100 * np.quantile(delta[draws].sum(axis=1)/n[draws].sum(axis=1), (0.025, 0.975))
        summary[mode] = dict(
            joint=int(new.sum()), den=int(n.sum()), delta_pp=float(100 * delta.sum()/n.sum()),
            ci95_pp=interval.tolist(), macro=float(rates.mean()), median=float(np.median(rates)),
            lower_quartile=float(np.quantile(rates, .25)), worst=float(rates.min()),
            weakest_quartile=float(np.sort(rates)[:len(n)//4].mean()),
            matches=sum(row["matched"] for row in cases), full=sum(row["full"] for row in cases),
            improved=int((delta > 0).sum()), deteriorated=int((delta < 0).sum()),
            below_20=int((rates < .2).sum()),
            gained=sum(row["gained"] for row in cases), damaged=sum(row["damaged"] for row in cases),
            abstention_bins=sum(row["abstention_bins"] for row in cases), bootstrap_count=BOOTSTRAPS,
            native_level_correct=sum(r["native_level_correct"] for r in cases),
            native_level_den=sum(r["native_level_den"] for r in cases),
        )
        for name in ("anchor", "adjacent", "transition"):
            errors = [row[f"{name}_error_mm"] for row in cases if row[f"{name}_error_mm"] is not None]
            summary[mode][name] = dict(qualified=sum(row[f"{name}_target_qualified"] for row in cases),
                                       localized=len(errors), mean_mm=float(np.mean(errors)) if errors else None,
                                       median_mm=float(np.median(errors)) if errors else None,
                                       p95_mm=float(np.quantile(errors,.95)) if errors else None,
                                       within_5mm=int(sum(x <= 5 for x in errors)))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "reference", "output", "shared"):
        p.add_argument("--" + name, type=Path, required=True)
    fixed_evaluate(p.parse_args())


if __name__ == "__main__":
    main()
