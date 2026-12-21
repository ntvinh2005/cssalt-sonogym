"""Test fixed-domain interactions between trained global partitions and Sacrum anchors."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.multi_anatomy.stage1_v39.structure.archives import (
    arrays, digest, index_for, preservation, score, sealed, verified_arrays,
)
from experiments.multi_anatomy.stage1_v40.sacrum_transition.evaluate import (
    BASELINES, actor_results, anchor_preserved, associate, author_groups, old_position, summarize,
)
from experiments.multi_anatomy.stage1_v40.sacrum_transition.train import canonical_folds, csv_out, json_out


def priors(args):
    """Read only fitting anatomy labels for each independent physical spacing prior."""
    folders = canonical_folds(args.global_run / "cache" / "folds.json")
    result = {}
    for fold in folders:
        distances = []
        for case in fold["train"]:
            p = args.global_run / "cache" / "supervision" / f"{case}.npz"
            with np.load(p, allow_pickle=False) as labels:
                ordered = np.asarray(labels["centers_mm"], dtype=float)
            valid = np.isfinite(ordered[:-1]) & np.isfinite(ordered[1:])
            differences = np.abs(np.diff(ordered))[valid]
            distances.extend(differences[(differences >= 10) & (differences <= 60)].tolist())
        if not distances:
            raise ValueError(f"No qualified fitting-only relative spacing for fold {fold['name']}")
        result[str(fold["name"])] = dict(spacing_mm=float(np.median(distances)), sample_count=len(distances),
                                         train=fold["train"], test=fold["test"])
    json_out(args.output / "spacing_by_fold.json", result)


def group_vertices(points, part, centers, boundaries, spacing, mode):
    ids = np.full(len(points), -1, dtype=int)
    centers = np.asarray(centers, dtype=float)
    centers = centers[np.isfinite(centers)]
    centers = np.unique(centers)[::-1]
    if not len(centers):
        return ids, {}
    x = points[:, 0]
    diffs = centers[:-1] - centers[1:]
    # Keep likely gaps and allow multiple measured fragments to share a single group.
    offsets = np.r_[0, np.cumsum(np.maximum(1, np.rint(diffs / spacing).astype(int)))]
    widths = 0.62 * spacing
    lim = centers[:-1] - diffs / 2
    if mode == "boundary":
        boundaries = np.asarray(boundaries)
        for i, v in enumerate(lim):
            internal = boundaries[(centers[i + 1] < boundaries) & (boundaries < centers[i])]
            if len(internal):
                lim[i] = internal[np.argmin(abs(internal-v))]
    for group, center in enumerate(centers):
        mask = np.isin(part, (0, 1, 2)) & (abs(x-center) <= widths)
        if group > 0:
            mask &= x < lim[group-1]
        if group < len(lim):
            mask &= x >= lim[group]
        ids[mask] = group
    return ids, {i: int(k) for i, k in enumerate(offsets)}


def historical_anchor(a, gap):
    return dict(edge=a, adjacent=a-gap if a is not None and gap is not None else None)


def produce(args):
    mapping = sealed(args.shared / "sonogym-v34" / "repair" / "actor_seal.json")["maps"]
    fit = json.loads((args.output / "spacing_by_fold.json").read_text())
    d_modes = {mode: actor_results(args.anchor_run, mode) for mode in ("boundary", "transition")}
    proposals = {}
    for case, archive in sorted(mapping.items()):
        base, stamp = verified_arrays(Path(archive).with_suffix(".npz"))
        anchor = old_position(stamp)
        no_change = base["levels"][0]
        source = dict(V34=stamp["sha256"])
        result = dict(V34=no_change)
        reconstructed = dict(V34=anchor)
        claims = dict(V34="original")
        partition, ordering = author_groups(base)
        available = d_modes["transition"].get(case)
        if available:
            learned, _, status = associate(base["xyz_mm"], partition, ordering, available)
            result["E5_learned_sacrum"] = learned
            result["E5_learned_sacrum_fallback"] = learned if status.startswith("numbered") else no_change
            reconstructed["E5_learned_sacrum"] = available["edge"]
            reconstructed["E5_learned_sacrum_fallback"] = available["edge"] if status.startswith("numbered") else anchor
            claims["E5_learned_sacrum"] = status
            claims["E5_learned_sacrum_fallback"] = status
        for mode in (("c2", "c3", "c2r") if args.include_revision else ("c2", "c3")):
            path = args.global_run / mode / "held" / f"{case}.npz"
            if not path.exists():
                continue
            pred = arrays(path)
            key = str(int(pred["fold"]))
            if case not in fit[key]["test"] or case in fit[key]["train"]:
                raise ValueError("The C prediction and fitting prior have mismatched anatomy membership")
            # The D adjacency prior is fitted on the same fold. Fail closed if unavailable.
            d_fit = args.anchor_run / "transition" / key / "fit.json"
            if not d_fit.exists():
                continue
            d_metadata = json.loads(d_fit.read_text())
            if case not in d_metadata["split"]["test"] or case in d_metadata["split"]["train"]:
                raise ValueError("Anatomy appears in the relative-gap fitting set")
            source[mode] = digest(path)
            source[mode + "_gap_fit"] = digest(d_fit)
            spacing = fit[key]["spacing_mm"]
            prior = historical_anchor(anchor, d_metadata["prior_gap_mm"])
            for choice in ("centers", "boundary"):
                groups, order = group_vertices(base["xyz_mm"], base["part"], pred["centers_mm"], pred["boundary_mm"], spacing, choice)
                choices = {"E4": prior}
                if available is not None:
                    choices["E6"] = available
                for label, event in choices.items():
                    name = f"{label}_{mode}_{choice}"
                    assigned, _, reason = associate(base["xyz_mm"], groups, order, event)
                    fallback = name + "_fallback"
                    result[name] = assigned
                    result[fallback] = assigned if reason.startswith("numbered") else no_change
                    reconstructed[name] = event["edge"]
                    reconstructed[fallback] = event["edge"] if reason.startswith("numbered") else anchor
                    claims[name] = reason
                    claims[fallback] = reason
        out = args.output / "actor" / f"{case}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **result)
        proposals[case] = dict(inputs=source, output_sha256=digest(out), anchors=reconstructed, status=claims)
    json_out(args.output / "actor_seal.json", proposals)


def evaluate(args):
    maps = sealed(args.shared / "sonogym-v34" / "repair" / "actor_seal.json")["maps"]
    meta = json.loads((args.output / "actor_seal.json").read_text())
    outputs, records = [], []
    for case, detail in sorted(meta.items()):
        path = Path(maps[case]).with_suffix(".npz")
        base, info = verified_arrays(path)
        if info["sha256"] != detail["inputs"]["V34"]:
            raise ValueError("The frozen V34 baseline moved after actor evaluation")
        reference, _ = verified_arrays(args.reference / f"{case}.npz", "reference_sha256")
        idx = index_for(base["xyz_mm"], reference)
        np.testing.assert_array_equal(idx, reference["E0_fixed_index"])
        source = args.output / "actor" / f"{case}.npz"
        if digest(source) != detail["output_sha256"]:
            raise ValueError("Actor outputs changed after seal")
        lumbar = reference["part"] < 3
        baseline_seen, _, baseline_correct = score(base, base["levels"][0], idx, reference)
        native = reference["E0_reference_part"]
        owner = reference["E0_reference_level"]
        native_qualified = np.isin(native, (0,1,2)) & np.isin(owner, (1,2,3,4,5))
        inventory = args.shared / "sonogym-v32" / "inventory" / path.parents[1].name / case
        cohort_data = {}
        for baseline in BASELINES:
            a, card = verified_arrays(inventory / (baseline + ".npz"))
            support, _, prior = score(a, a["levels"][0], index_for(a["xyz_mm"], reference), reference)
            cohort_data[baseline] = (support, prior, old_position(card), card["cohort"])
        cohort = cohort_data["E0-S1"][-1]
        with np.load(args.anchor_run / "supervision" / f"{case}.npz", allow_pickle=False) as labels:
            edge = labels["landmarks"][0]
        for name, level in arrays(source).items():
            seen, parts, good = score(base, level, idx, reference)
            event = detail["anchors"][name]
            outputs.append(dict(anatomy=case, cohort=cohort, mode=name, status=detail["status"][name],
                joint=int((good & lumbar).sum()), den=int(lumbar.sum()), full=int(good.sum()), full_den=len(lumbar),
                matched=int((seen & lumbar).sum()), correct_level=int((parts[1] & lumbar).sum()),
                native_level_correct=int(((level == owner) & native_qualified).sum()), native_level_den=int(native_qualified.sum()),
                gained=int((good & ~baseline_correct & lumbar).sum()), damaged=int((baseline_correct & ~good & lumbar).sum()),
                abstention_bins=int((seen & lumbar & (level[idx.clip(min=0)] <= 0)).sum()),
                anchor_target_qualified=bool(np.isfinite(edge)), anchor_error_mm=None if event is None or not np.isfinite(edge) else float(abs(event-edge)),
                adjacent_target_qualified=False, adjacent_error_mm=None, transition_target_qualified=False, transition_error_mm=None))
            for tag, (old_seen, old_good, old_anchor, _) in cohort_data.items():
                changes = preservation(good, seen, old_good, old_seen, lumbar, anchor_preserved(event, old_anchor, edge))
                for scope in ("lumbar", "full"):
                    records.append(dict(anatomy=case, mode=name, comparator=tag, cohort=cohort, domain=scope,
                                        anchor_ok=changes["anchor_ok"], **changes[scope]))
    methods = {r["mode"] for r in outputs}
    for mode in methods:
        if len([r for r in outputs if r["mode"] == mode]) != len(maps):
            raise ValueError(f"Incomplete selected output for {mode}")
    csv_out(args.output / "per_anatomy.csv", outputs)
    csv_out(args.output / "preservation.csv", records)
    json_out(args.output / "summary.json", summarize(outputs, "V34", "mode"))
    controls = args.v39 / "experiments/multi_anatomy/stage1_v39/reconstruction/results/integration_summary.csv"
    with controls.open() as stream:
        outer = [r for r in csv.DictReader(stream) if r["cohort"] == "all" and r["arm"] in ("I0_V34", "I3_plus_local_E4")]
    json_out(args.output / "historical_controls.json", dict(source_sha256=digest(controls), controls=outer))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("priors", "actor", "score"))
    p.add_argument("--include-revision", action="store_true")
    for name in ("shared", "reference", "output", "global-run", "anchor-run", "v39"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    {"priors": priors, "actor": produce, "score": evaluate}[args.stage](args)


if __name__ == "__main__":
    main()
