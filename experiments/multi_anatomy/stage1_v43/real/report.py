"""Verify prediction identity and publish aggregate real protocol comparisons."""

import argparse
from collections import Counter, defaultdict
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from engine import ratios, read_scans, write_json
from lane import PROTOCOLS
from experiments.multi_anatomy.stage1_v42.real.report import table
from .cohort import digest
from .sweep import events


ARMS = ("wide_replay", "mixed_f")
COMPLETE_FRAMES = dict(zip(PROTOCOLS, (2353, 2031, 1323), strict=True))
TRACKED_FRAMES = dict(zip(PROTOCOLS, (1304, 1323, 444), strict=True))


def archive_controls(path):
    records = json.loads(path.read_text())
    aggregate = table(records)
    names = ("v41_scratch_0003", "v41_scratch_001", "frozen_v4_a", "v41_replay")
    result = {}
    for name in names:
        result[name] = {}
        for protocol in PROTOCOLS:
            people = aggregate[name, protocol]
            all_scores = np.stack([np.stack(list(s.values())).mean(axis=0) for s in people.values()])
            result[name][protocol] = dict(people=len(all_scores), scores=all_scores.mean(axis=0).tolist())
    expected = ((67.33, 67.22), (70.25, 66.22))
    for name, values in zip(names[:2], expected, strict=True):
        actual = tuple(round(100 * result[name][p]["scores"][2], 2) for p in PROTOCOLS[:2])
        if actual != values:
            raise ValueError("Archived directional Wide scratch replay differs from V42")
    return result, {key: {p: np.stack(list(s.values())).mean(axis=0) for p, s in people.items()}
                    for key, people in aggregate.items() if key[0] in names}


def physical_reference_hits(trace, indices, decision, cutoff):
    """Keep identities of reference pixels reached by any admitted 1-mm prediction."""
    depth, mass, none = (x.numpy() for x in decision)
    view = trace.valid.numpy()[np.clip(depth, 0, 199), np.arange(150)]
    admitted = view & (depth >= 0) & (depth < 200) & (mass > none) & (mass >= np.float32(cutoff))
    accepted = np.zeros((trace.ref_frames, 150), dtype=bool)
    accepted[indices] = admitted
    depths = np.full(accepted.shape, -1, np.int16)
    depths[indices] = depth
    links = trace.ray.numpy()
    bins = depths.ravel()[links]
    supported = (bins >= trace.lower.numpy()) & (bins <= trace.upper.numpy()) & accepted.ravel()[links]
    return supported.any(axis=1)


def summarize_fits(fits):
    summary = {}
    for arm in ARMS:
        rows = [value for (key, _), value in fits.items() if key == arm]
        if not rows:
            continue
        curves = defaultdict(list)
        for fit in rows:
            for epoch in fit["history"]:
                curves[epoch["epoch"]].append(epoch)
        by_epoch = []
        for epoch, entries in sorted(curves.items()):
            by_epoch.append(dict(epoch=epoch, fits=len(entries),
                                 calibration_f1_median=float(np.median([x["exact"][1] for x in entries])),
                                 losses_median={term: float(np.median([x["losses"][term] for x in entries]))
                                                for term in sorted(entries[0]["losses"])}))
        normals = [r["gradient_checks_first_window"] for r in rows if r["gradient_checks_first_window"]]
        gradient_medians = ({key: np.median(np.stack([x[key] for x in normals]), axis=0).tolist()
                             for key in sorted(normals[0])} if normals else {})
        summary[arm] = dict(parameters=sorted({x["parameters"] for x in rows}),
                            trainable_parameters=sorted({x["trainable_parameters"] for x in rows}),
                            completed_updates=sum(r["updates"] for r in rows),
                            selected_epochs=dict(sorted(Counter(r["selected_epoch"] for r in rows).items())),
                            median_first_window_CNN_gradients=gradient_medians,
                            maximum_allocated_bytes=max(r["peak_allocated_bytes"] for r in rows),
                            initial_sha256=sorted({x["initial_sha256"] for x in rows}),
                            checkpoint_sha256=sorted(x["checkpoint_sha256"] for x in rows),
                            epoch_curves=by_epoch)
    return summary


def verified_entries(results, rescoring):
    scope = {}
    counts = {}
    fallbacks = Counter()
    reference_hits = {}
    totals = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    fits = {}
    for arm in ARMS:
        for fit in sorted((results / "fits" / arm).glob("fold_*/fit.json")):
            trained = json.loads(fit.read_text())
            fits[arm, trained["roles"]["fold"]] = trained
            evaluation = fit.with_name("evaluation.json")
            if not evaluation.exists():
                continue
            receipt = json.loads(evaluation.read_text())
            path = fit.with_name("predictions.npz")
            if (digest(path) != receipt["predictions_sha256"] or
                    trained["checkpoint_sha256"] != receipt["checkpoint_sha256"] or
                    digest(fit.with_name("best.pt")) != receipt["checkpoint_sha256"]):
                raise ValueError("Checkpoint or evaluated predictions differ from their receipts")
            with np.load(path) as predictions:
                for row in receipt["rows"]:
                    if row["subject"] != trained["roles"]["test"] or row["arm"] != arm:
                        raise ValueError("Result was routed through a different fitted role")
                    key = tuple(row[k] for k in ("subject", "scan", "protocol", "mode"))
                    prefix = row["scan"] + "__" + row["mode"] + "__"
                    frame = predictions[prefix + "frame"]
                    if row["frames"] != len(frame) or len(np.unique(frame)) != len(frame):
                        raise ValueError("Frame identity or denominator mismatch")
                    if rescoring:
                        scan = rescoring[row["scan"]]
                        if scan["entry"]["protocol"] != row["protocol"] or scan["entry"]["subject"] != row["subject"]:
                            raise ValueError("Prediction/evaluator identity or protocol mismatch")
                        lookup = dict(zip(scan["native_frames"], range(len(scan["native_frames"])), strict=True))
                        indices = np.asarray([lookup[k] for k in frame])
                        if not np.isin(indices, scan["indices"]).all():
                            raise ValueError("Unqualified frame entered physical rescoring")
                        decision = [torch.from_numpy(predictions[prefix + key]) for key in ("depth", "mass", "none")]
                        matched = events(scan["trace"], indices, *decision)
                        np.testing.assert_array_equal(matched.counts(row["cutoff"]), row["counts"])
                        np.testing.assert_array_equal(matched.counts(row["protocol_cutoff"]), row["protocol_counts"])
                        if arm == "mixed_f" and row["mode"] in ("paired_tracked", "paired_tracked_2d"):
                            point_hit = physical_reference_hits(scan["trace"], indices, decision, row["cutoff"])
                            if int(point_hit.sum()) != row["counts"][2]:
                                raise ValueError("Reference-level masks diverge from directional scorer")
                            reference_hits[key] = point_hit
                    if (arm, key) in scope:
                        raise ValueError("Duplicate evaluated outer scan")
                    scope[arm, key] = tuple(frame.tolist())
                    counts[arm, key] = row["counts"]
                    if row["mode"] == "complete":
                        alternative = (*key[:3], "protocol_calibrated")
                        scope[arm, alternative] = scope[arm, key]
                        counts[arm, alternative] = row["protocol_counts"]
                        fallbacks[arm, row["protocol"]] += int(row["protocol_fallback"])
    # The comparator has both the same selected fitting stream and same observed test frames.
    folds = set(fits)
    matched = sorted(set(i for a, i in folds if a == ARMS[0]) & set(i for a, i in folds if a == ARMS[1]))
    for fold in matched:
        a, b = (fits[arm, fold] for arm in ARMS)
        for key in ("roles", "seed", "initial_sha256", "trace_sha256", "policy", "updates", "real_centers",
                    "simulator_frames", "fitting_counts", "simulator_windows"):
            if a[key] != b[key]:
                raise ValueError("Matched training budgets or identities differ")
    scope_a = {key: frame for (arm, key), frame in scope.items() if arm == ARMS[0]}
    scope_b = {key: frame for (arm, key), frame in scope.items() if arm == ARMS[1]}
    common = set(scope_a) & set(scope_b)
    if any(scope_a[key] != scope_b[key] for key in common):
        raise ValueError("Real control and candidate saw different observations")
    for arm in ARMS:
        for key in common:
            subject, _, protocol, mode = key
            totals[arm, subject, protocol, mode] += counts[arm, key]
    shared_frames = {p: {mode: sum(len(scope_a[key]) for key in common if key[2:] == (p, mode))
                         for mode in ("complete", "paired_tracked", "fallback")} for p in PROTOCOLS}
    paired_folds = len({key[0] for key in common if key[3] == "complete"})
    if paired_folds == 9:
        for p, row in shared_frames.items():
            if row != dict(complete=COMPLETE_FRAMES[p], paired_tracked=TRACKED_FRAMES[p],
                           fallback=COMPLETE_FRAMES[p]-TRACKED_FRAMES[p]):
                raise ValueError("Nine evaluated folds did not include the exact preselected coverage")
    recovered = defaultdict(Counter)
    for key, after in reference_hits.items():
        subject, scan, protocol, mode = key
        if mode != "paired_tracked":
            continue
        comparison = (subject, scan, protocol, "paired_tracked_2d")
        if scope_b[key] != scope_b[comparison]:
            raise ValueError("The context comparison saw different frame IDs")
        before = reference_hits[comparison]
        gain, damage = int((~before & after).sum()), int((before & ~after).sum())
        new, old = counts["mixed_f", key], counts["mixed_f", comparison]
        if int(after.sum() - before.sum()) != gain - damage:
            raise ValueError("Reference gains minus losses must explain the matched difference")
        recovered[protocol].update(reference_points=new[3], gained=gain, damaged=damage,
                                   retained=int((before & after).sum()),
                                   new_false_positives=new[0]-new[1], old_false_positives=old[0]-old[1])
    audit = dict(paired_fits=len(matched), fits={a: sum(x[0] == a for x in fits) for a in ARMS},
                 evaluated_folds={a: len({key[0] for x, key in scope if x == a}) for a in ARMS},
                 paired_evaluated_folds=paired_folds,
                 matched_frames=shared_frames,
                 unmatched_scan_views={ARMS[0]: len(set(scope_a) - common), ARMS[1]: len(set(scope_b) - common)},
                 missing_calibration_protocol_scans={a: {p: fallbacks[a, p] for p in PROTOCOLS} for a in ARMS},
                 simulation_frames={a: sum(r["simulator_frames"] for (x, _), r in fits.items() if a == x) for a in ARMS},
                 fitting_seconds={a: sum(r["seconds"] for (x, _), r in fits.items() if a == x) for a in ARMS},
                 real_centers={a: sum(r["real_centers"] for (x, _), r in fits.items() if a == x) for a in ARMS},
                 cutoffs={a: sorted(r["exact"][0] for (x, _), r in fits.items() if a == x) for a in ARMS},
                 fits_with_cutoff_gt_0_90={a: sum(r["exact"][0] > .9 for (x, _), r in fits.items() if a == x) for a in ARMS})
    for stats in recovered.values():
        stats["net_reference_recovery"] = stats["gained"] - stats["damaged"]
        stats["false_positive_change"] = stats["new_false_positives"] - stats["old_false_positives"]
    return totals, audit, dict(recovered), summarize_fits(fits)


def inferential(a, b, rng):
    delta = b[:, 2] - a[:, 2]
    indices = rng.integers(len(delta), size=(10000, len(delta)))
    intervals = np.quantile(delta[indices].mean(axis=1), [.025, .975]).tolist()
    leave_one_out = ((delta.sum() - delta) / (len(delta) - 1)).tolist() if len(delta) > 1 else []
    signs = np.asarray(list(itertools.product((1, -1), repeat=len(delta))))
    p_value = float(np.mean(np.abs(signs @ delta) >= abs(delta.sum()) - 1e-12))
    return dict(comparator=a.mean(axis=0).tolist(), candidate=b.mean(axis=0).tolist(),
                F1_difference=float(delta.mean()), F1_CI95=intervals, pairs=len(delta),
                minimum_person_difference=float(delta.min()), leave_one_out_range=sorted(leave_one_out)[::max(1, len(leave_one_out)-1)],
                improved=int((delta > 0).sum()), deteriorated=int((delta < 0).sum()),
                unchanged=int((delta == 0).sum()), raw_sign_flip_p=p_value)


def report(args):
    baselines, archived_people = archive_controls(args.archive)
    rescoring = {}
    if args.verify_predictions:
        torch.set_num_threads(2)
        _, scans = read_scans(args, torch.device("cpu"))
        rescoring = {s["entry"]["scan"]: s for s in scans}
    totals, ledger, recovered, training = verified_entries(args.results, rescoring)
    ledger["fresh_physical_rescoring"] = bool(rescoring) and bool(totals)
    output = {}
    historical = {}
    rng = np.random.default_rng(43801)
    for protocol in PROTOCOLS:
        output[protocol] = {}
        for mode in ("complete", "paired_tracked", "paired_tracked_2d", "fallback", "protocol_calibrated"):
            people = sorted({subject for arm, subject, p, m in totals if p == protocol and m == mode})
            if not people:
                continue
            a, b = (np.stack([ratios(totals[arm, who, protocol, mode]) for who in people]) for arm in ARMS)
            row = inferential(a, b, rng)
            row["pooled"] = {arm: ratios(sum(totals[arm, who, protocol, mode] for who in people)).tolist() for arm in ARMS}
            output[protocol][mode] = row
            if mode == "complete":
                historical[protocol] = {}
                for comparator in baselines:
                    values = archived_people[comparator, protocol]
                    if not set(people) <= set(values):
                        raise ValueError("Historical comparison is missing matched participant identities")
                    historical[protocol][comparator] = inferential(np.stack([values[p] for p in people]), b, rng)
            if mode == "paired_tracked":
                f2 = np.stack([ratios(totals["mixed_f", who, protocol, "paired_tracked_2d"]) for who in people])
                output[protocol]["paired_context_vs_2d"] = inferential(f2, b, rng)
    input_receipt = args.results / "input_receipt_private.json"
    inputs = {}
    if input_receipt.exists():
        receipt = json.loads(input_receipt.read_text())
        inputs = dict(protocol_sha256=receipt["protocol_sha256"],
                      active_code_sha256={k: x["sha256"] for k, x in receipt["active_code"].items()})
    result = dict(pairs=output, archive=baselines, descriptive_archived_contrasts=historical, ledger=ledger,
                  context_reference_recovery=recovered,
                  training=training, inputs=inputs,
                  notes=["Numbers per protocol are subject-macro unless labeled pooled",
                         "Archived controls are saved-score replay, with no new fit or inference",
                         "Raw sign-flip p across real endpoints awaits campaign Holm adjustment"])
    if args.out:
        write_json(args.out, result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify-predictions", action="store_true")
    for key in ("v4", "v40", "external", "data"):
        parser.add_argument("--" + key, type=Path)
    report(parser.parse_args())
