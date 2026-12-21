"""Reassess measured component side using independent complete raster lanes."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from workflows.multi_anatomy.stage1_landmark_v29_evaluate import reference
from workflows.multi_anatomy.stage1_landmark_v29_metrics import compare_fixed, fields
from workflows.multi_anatomy.stage1_landmark_v32_oracle import BASELINES, scores_against
from workflows.multi_anatomy.stage1_landmark_v34_repair import read_map
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import emit, receipt

MIN_ECHOES = 12
MIN_FRAMES = 3
MIN_STATION_GAP = 8.0
MAX_STATION_GAP = 55.0
MIN_LATERAL_MARGIN = 4.0
MAX_VIEW_CENTER_DISAGREEMENT = 4.0
BILATERAL_AXIAL_MM = 12.0
BILATERAL_DEPTH_MM = 12.0
BILATERAL_SEPARATION_MM = (12.0, 90.0)
BILATERAL_MIDPOINT_MM = 6.0
RESAMPLES = 10_000
SEED = 3904
ARMS = ("incumbent", "fill", "bilateral_replace", "perfect_side_oracle")


def component_centers(points, frame, group, part):
    result = {}
    for key in np.unique(group[group >= 0]):
        selected = group == key
        if selected.sum() < MIN_ECHOES or len(np.unique(frame[selected])) < MIN_FRAMES:
            continue
        category, counts = np.unique(part[selected], return_counts=True)
        best = np.argmax(counts)
        if category[best] < 3 and counts[best] >= 0.9 * selected.sum():
            result[key] = (category[best], np.median(points[selected & (part == category[best])], axis=0))
    return result


def midline(stations, x):
    """Use two observed SP stations bracketing a position."""
    j = np.searchsorted(stations[:, 0], x, side="right")
    if not 0 < j < len(stations):
        return None
    left, right = stations[j - 1 : j + 1]
    gap = right[0] - left[0]
    if not MIN_STATION_GAP <= gap <= MAX_STATION_GAP:
        return None
    fraction = (x - left[0]) / gap
    transverse = left[1] + fraction * (right[1] - left[1])
    slope = (right[1] - left[1]) / gap
    return transverse, slope


def witnesses(components, positions):
    stations = np.array(sorted((list(p) for part, p in components.values() if part == 2))).reshape(-1, 3)
    accepted = {}
    for key, center in positions.items():
        estimate = midline(stations, center[0])
        if key not in components or estimate is None:
            continue
        part, local = components[key]
        y, slope = estimate
        departure = (local[1] - y - slope * (local[0] - center[0])) / np.hypot(1, slope)
        if part < 2 and abs(departure) >= MIN_LATERAL_MARGIN:
            accepted[key] = (part, local, int(departure > 0), y, departure)
    return accepted


def partner_map(candidates):
    result = {}
    for key, (part, p, side, origin, _) in candidates.items():
        options = []
        for other, (qpart, q, qside, qorigin, _) in candidates.items():
            delta = np.abs(p - q)
            if part == qpart and side != qside and (
                delta[0] <= BILATERAL_AXIAL_MM and delta[2] <= BILATERAL_DEPTH_MM
                and BILATERAL_SEPARATION_MM[0] <= delta[1] <= BILATERAL_SEPARATION_MM[1]
                and abs(p[1] + q[1] - origin - qorigin) <= 2 * BILATERAL_MIDPOINT_MM
            ):
                options.append((delta[0] + delta[2], other))
        if options:
            result[key] = min(options)[1]
    return result


def infer(xyz, group, part, side, raw, mapping):
    """Compute actor-only side and preserve the measured coordinate frame."""
    valid = (mapping >= 0) & (mapping < len(xyz))
    views = []
    positions = {key: np.median(xyz[group == key], axis=0) for key in np.unique(group[group >= 0])}
    for parity in (0, 1):
        select = valid & (raw["lane"] % 2 == parity)
        matched = mapping[select]
        components = component_centers(raw["xyz_mm"][select], raw["frame"][select], group[matched], part[matched])
        views.append(witnesses(components, positions))
    partners = [partner_map(view) for view in views]
    fill = side.copy()
    replace = side.copy()
    qualified = np.zeros(len(side), dtype=bool)
    for key in sorted(views[0].keys() & views[1].keys()):
        a, b = (view[key] for view in views)
        if a[0] != b[0] or a[2] != b[2] or abs(a[3] - b[3]) > MAX_VIEW_CENTER_DISAGREEMENT:
            continue
        mask = (group == key) & (part == a[0])
        fill[mask & (side < 0)] = a[2]
        mate = partners[0].get(key)
        if mate is not None and partners[1].get(key) == mate and all(p.get(mate) == key for p in partners):
            qualified[mask] = True
            replace[mask] = a[2]
    return dict(fill=fill, bilateral_replace=replace, qualified=qualified)


def actor(v34, v32, out):
    sealed_actors = {}
    for p in sorted(v34.glob("actors/*/*/Repair.npz")):
        case, fold = p.parent.name, p.parents[1].name
        base, card = read_map(p)
        old, line = read_map(v32 / "inventory" / fold / case / "E0-S1.npz")
        np.testing.assert_array_equal(base["xyz_mm"], old["xyz_mm"])
        source = Path(line["source"]["source"]) / "actor.json"
        check(source, line["source"]["actor_hash"])
        reconstruction = Path(sealed(source)["reconstruction_dir"])
        raw_card = sealed(reconstruction / "actor.json")
        raw_path = reconstruction / "A_raw.npz"
        fused_path = reconstruction / "A_fused.npz"
        check(raw_path, raw_card["files"][raw_path.name])
        check(fused_path, raw_card["files"][fused_path.name])
        with np.load(fused_path) as fused, np.load(raw_path) as raw:
            np.testing.assert_array_equal(base["xyz_mm"], fused["xyz_mm"])
            from workflows.multi_anatomy.stage1_landmark_v17_data import measured
            _, _, mapping = measured(reconstruction)
            with np.load(source.parent / "prediction.npz") as prediction:
                np.testing.assert_array_equal(mapping, prediction["raw_to_fused"])
            values = infer(base["xyz_mm"], base["membership"], base["part"], base["side"], raw, mapping)
        path = out / "actors" / f"{case}.npz"
        digest = emit(path, **values, base=base["side"])
        sealed_actors[case] = dict(sha256=digest, fold=fold, v34=card["sha256"],
                                  detector_actor=line["source"]["actor_hash"], raw=raw_card["files"][raw_path.name])
    if len(sealed_actors) != 44:
        raise ValueError("The locked V34 development inventory is incomplete")
    receipt(out / "actor_seal.json", sealed_actors)


def fixed(xyz, archive):
    distance, index = cKDTree(xyz).query(archive["xyz"])
    return np.where(distance <= 2, index, -1)


def intervals(data):
    """Use the same anatomy draws for pooled and macro differences."""
    n = np.array([r["lumbar_den"] for r in data])
    new = np.array([r["lumbar"] for r in data])
    old = np.array([r["incumbent_lumbar"] for r in data])
    difference = new - old
    draws = np.random.default_rng(SEED).integers(len(n), size=(RESAMPLES, len(n)))
    return dict(
        bins=int(new.sum()), denominator=int(n.sum()), pooled_delta=float(difference.sum() / n.sum()),
        pooled_ci=np.quantile(difference[draws].sum(axis=1) / n[draws].sum(axis=1), [0.025, 0.975]).tolist(),
        macro=float(np.mean(new / n)), macro_delta=float(np.mean(difference / n)),
        macro_ci=np.quantile((difference / n)[draws].mean(axis=1), [0.025, 0.975]).tolist(),
        median=float(np.median(new / n)), lower_quartile=float(np.quantile(new / n, 0.25)),
        weakest_quartile=float(np.mean(np.sort(new / n)[:len(n) // 4])),
        worst=float(np.min(new / n)), improved=int((difference > 0).sum()),
        deteriorated=int((difference < 0).sum()), below_20=int((new / n < 0.20).sum()),
        gained=sum(r["gained"] for r in data), damaged=sum(r["damaged"] for r in data),
    )


def score(v34, v32, v17, out):
    rows = []
    preservation = {}
    for case, pin in sealed(out / "actor_seal.json").items():
        fold = pin["fold"]
        p = out / "actors" / f"{case}.npz"
        check(p, pin["sha256"])
        scene = sealed(v32 / "repair-scores" / fold / f"{case}.json")
        v34_map, card = read_map(v34 / "actors" / fold / case / "Repair.npz")
        if card["sha256"] != pin["v34"]:
            raise ValueError("V34 source changed since the actor run")
        archive, _ = reference(v17, case)
        idx = fixed(v34_map["xyz_mm"], archive)
        np.testing.assert_array_equal(idx, archive["E0_fixed_index"])
        inputs = (v34_map["part"], v34_map["levels"][0])
        with np.load(p) as z:
            np.testing.assert_array_equal(z["base"], v34_map["side"])
            seen, _, _, correct, lum, incumbent = compare_fixed(idx, fields(*inputs, z["base"]), archive)
            oracle = (correct[:, 0] & correct[:, 1] & lum) | (incumbent & ~lum)
            controls = {}
            for name in BASELINES:
                old, _ = read_map(v32 / "inventory" / fold / case / f"{name}.npz")
                old_support, _, _, _, _, old_correct = compare_fixed(
                    fixed(old["xyz_mm"], archive), fields(old["part"], old["levels"][0], old["side"]), archive
                )
                controls[name] = old_correct, old_support
            for arm in ARMS:
                side = z["base"] if arm in ("incumbent", "perfect_side_oracle") else z[arm]
                _, _, _, acc, _, good = compare_fixed(idx, fields(*inputs, side), archive)
                good = oracle if arm == "perfect_side_oracle" else good
                row = dict(case=case, cohort=scene["cohort"], arm=arm,
                           lumbar_den=int(lum.sum()), full_den=len(lum), lumbar=int((good & lum).sum()),
                           full=int(good.sum()), incumbent_lumbar=int((incumbent & lum).sum()),
                           gained=int((good & ~incumbent & lum).sum()), damaged=int((incumbent & ~good & lum).sum()),
                           side_correct=int((seen & lum & acc[:, 2]).sum()) if arm != "perfect_side_oracle" else None,
                           unresolved=int((side < 0).sum()) if arm != "perfect_side_oracle" else None,
                           changed_vertices=int((side != z["base"]).sum()) if arm != "perfect_side_oracle" else None,
                           bilateral_supported_vertices=int(z["qualified"].sum()))
                rows.append(row)
                if arm != "perfect_side_oracle":
                    preservation.setdefault(arm, {}).setdefault(scene["cohort"], {}).setdefault(case, {})
                    for name, (old_correct, old_support) in controls.items():
                        preservation[arm][scene["cohort"]][case][name] = scores_against(good, seen, old_correct, old_support, lum)
    summary = {arm: intervals([r for r in rows if r["arm"] == arm]) for arm in ARMS}
    totals = {}
    for arm, cohorts in preservation.items():
        for cohort, cases in cohorts.items():
            for name in BASELINES:
                for scope in ("lumbar", "full"):
                    items = [case[name][scope] for case in cases.values()]
                    subtotal = {key: sum(item[key] for item in items) for key in items[0]}
                    subtotal["preservation_pct"] = 100 * (
                        1 - (subtotal["lost_shared"] + subtotal["lost_off_support"]) /
                        (subtotal["prior_shared"] + subtotal["lost_off_support"])
                    )
                    totals.setdefault(arm, {}).setdefault(cohort, {}).setdefault(name, {})[scope] = subtotal
    with (out / "per_anatomy.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    receipt(out / "summary.json", dict(data=summary, preservation=totals, bootstrap_seed=SEED, resamples=RESAMPLES))
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("actor", "score"))
    for name in ("v34", "v32", "v17", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    cfg = parser.parse_args()
    if cfg.phase == "actor":
        actor(cfg.v34, cfg.v32, cfg.out)
    else:
        score(cfg.v34, cfg.v32, cfg.v17, cfg.out)


if __name__ == "__main__":
    main()
