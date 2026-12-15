"""Generate whole-instance changes on the incumbent measured vertex domain."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v29_evaluate import reference
from .stage1_landmark_v29_metrics import compare_fixed, diagnostics, fields
from .stage1_landmark_v31_evaluate import fixed_index
from .stage1_landmark_v32_oracle import BASELINES, preservation_oracle, scores_against
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz

DONORS = ("Official-S1", "E0-S1", "Primary-S1", "JLong-S1", "E3-S1", "B2-S1")
V32_PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v32/protocol.json")


def read_map(path):
    card = sealed(path.with_suffix(".json"))
    check(path, card["sha256"])
    return npz(path), card


def anatomical_pairs(baseline, donor, cfg):
    """Find mutually supported cluster correspondences on the measured surface."""
    xyz, other = baseline["xyz_mm"], donor["xyz_mm"]
    if np.array_equal(baseline["vertex"], donor["vertex"]) and np.array_equal(xyz, other):
        return np.arange(len(xyz)), np.ones(len(xyz), bool), True
    distance, pointer = cKDTree(other).query(xyz, k=2)
    reverse_dist, reverse = cKDTree(xyz).query(other, k=1)
    near, second = pointer.T
    donor_group = donor["membership"]
    original_group = baseline["membership"]
    accepted = (distance[:, 0] <= cfg["transfer_max_mm"]) & (reverse_dist[near] <= cfg["transfer_max_mm"])
    accepted &= original_group[reverse[near]] == original_group
    ambiguous = ((distance[:, 1] - distance[:, 0]) < cfg["transfer_nearest_margin_mm"])
    accepted &= ~ambiguous | (donor_group[near] == donor_group[second])
    return near, accepted, False


def links(base, donor, cfg):
    pointer, matched, exact = anatomical_pairs(base, donor, cfg)
    mapped = donor["membership"][pointer]
    part_side = (base["part"] == donor["part"][pointer]) & (base["side"] == donor["side"][pointer])
    link = {}
    for group in np.unique(base["membership"][base["membership"] >= 0]):
        ids = np.flatnonzero(base["membership"] == group)
        if len(ids) < cfg["min_cluster_vertices"] or np.any(base["part"][ids] == 3):
            continue
        qualified = ids[matched[ids] & part_side[ids] & (mapped[ids] >= 0)]
        share = Counter(mapped[qualified]).most_common(1)
        if not share:
            continue
        owner, overlap = share[0]
        source = np.flatnonzero(donor["membership"] == owner)
        paired = qualified[mapped[qualified] == owner]
        target_share = overlap / len(ids)
        source_share = len(np.unique(pointer[paired])) / len(source)
        if target_share >= cfg["min_target_coverage"] and source_share >= cfg["min_donor_coverage"]:
            link[int(group)] = (ids, source, float(target_share), float(source_share))
    return link, exact


def proposes(base, donor, card, cfg):
    linked, exact = links(base, donor, cfg)
    original = base["levels"][0]
    leading = sorted(range(len(card["records"])), key=lambda k: (
        k != 0, not card["records"][k]["eligible"], card["records"][k].get("rank") or 9999
    ))[:1 + cfg["max_repairs_per_donor"]]
    mode = card["mode"]
    votes = defaultdict(list)
    proposals = []
    for k in leading:
        other = donor["levels"][k]
        changes = {}
        for group, (ids, source, a, b) in linked.items():
            level, n = Counter(other[source]).most_common(1)[0]
            old = np.unique(original[ids])
            if not (1 <= level <= 5 and len(old) == 1 and int(old[0]) != level
                    and n / len(source) >= cfg["min_donor_identity_agreement"]):
                continue
            changes[group] = (ids, int(level), int(old[0]), min(a, b))
        source = card["records"][k]
        if k == 0:
            for group, (_, level, before, overlap) in changes.items():
                votes[(group, level)].append((mode, exact, before, overlap))
        if not changes:
            continue
        assigned = {g: int(original[ids[0]]) for g, (ids, _, _, _) in linked.items()}
        shifts = {after - before for _, after, before, _ in changes.values() if before}
        active = np.unique(base["membership"][(base["membership"] >= 0) & (original > 0)])
        global_shift = len(shifts) == 1 and len(active) > 1 and set(map(int, active)) <= changes.keys()
        if global_shift:
            a = card["records"][k].get("anchor")
            if a and a["valid"]:
                proposals.append((changes, "chain-shift", source, exact))
            continue
        # If a donor systematically reindexes more than half of the assigned
        # nodes, do not produce independent edits from that shift.
        changed_numbered = sum(before > 0 for _, _, before, _ in changes.values())
        if len(shifts) == 1 and 2 * changed_numbered > len(active):
            continue
        for group, item in sorted(changes.items(), key=lambda x: (-x[1][3], x[0]))[:cfg["max_repairs_per_donor"]]:
            # Keep still supported incidence at the boundary. All linked
            # fragments already numbered as the new level are positive witnesses.
            ids, level, old, _ = item
            if level not in {v for g, v in assigned.items() if g not in changes} and old:
                continue
            proposals.append(({group: item}, "instance", source, exact))
        fill = {g: x for g, x in changes.items() if x[2] == 0}
        if len(fill) > 1:
            proposals.append((fill, "fill-components", source, exact))
    return proposals, votes, exact


def apply(original, changes):
    level = original.copy()
    for ids, new, _, _ in changes.values():
        level[ids] = new
    return level


def generate(base, card, sources, cfg):
    original = base["levels"][0]
    anchor = card["records"][0]["anchor"]
    rows = []
    all_votes = defaultdict(list)
    link_stats = {}
    for donor, donor_card in sources:
        mode = donor_card["mode"]
        props, votes, exact = proposes(base, donor, donor_card, cfg)
        for key, value in votes.items():
            all_votes[key].extend(value)
        link_stats[mode] = {"same_reconstruction": exact, "proposals": len(props)}
        for changes, kind, source, exact in props:
            rows.append((changes, kind, source, exact, mode))

    # The safeguarded actor fills previously unresolved instances if the same
    # assignment is supported by the exact-grid donor and a different grid.
    # Original numbered vertices remain assigned to their incumbent level.
    winners = {}
    for (group, level), supporting in all_votes.items():
        kinds = {is_exact for _, is_exact, _, _ in supporting}
        conflicting = any(g == group and l != level for g, l in all_votes)
        if not conflicting and kinds == {False, True} and all(before == 0 for _, _, before, _ in supporting):
            ids = np.flatnonzero(base["membership"] == group)
            winners[group] = (ids, level, 0, min(v[3] for v in supporting))
    selected = apply(original, winners)
    arrays = [selected]
    members = [dict(id="emitted", anchor=anchor, eligible=True, rank=None, kind="consensus-fill",
                    groups=sorted(winners), changed_vertices=int(np.sum(selected != original)))]
    seen = {selected.tobytes()}
    rows.sort(key=lambda x: (not x[3], not x[2]["eligible"], x[2].get("rank") or 0,
                             -sum(item[3] for item in x[0].values()), x[4]))
    for change, kind, source, exact, mode in rows:
        level = apply(original, change)
        sig = level.tobytes()
        if sig in seen:
            continue
        seen.add(sig)
        if len(arrays) >= cfg["max_complete_maps_per_case"]:
            break
        arrays.append(level)
        members.append(dict(id=f"repair-{len(members)}", anchor=source["anchor"] if kind == "chain-shift" else anchor,
                            eligible=False, rank=None, kind=kind, donor=mode, donor_candidate=source["id"],
                            groups=sorted(change), same_reconstruction=exact,
                            changed_vertices=int(np.sum(level != original))))
    return np.stack(arrays), members, link_stats


def generate_all(v32, out, cfg):
    seals = {}
    for folder in sorted((v32 / "inventory").glob("*/*")):
        if not folder.is_dir():
            continue
        source = folder / "E0-S1.npz"
        base, card = read_map(source)
        donors = [read_map(folder/f"{mode}.npz") for mode in DONORS if (folder/f"{mode}.npz").exists()]
        arrays, records, links_seen = generate(base, card, donors, cfg)
        loc = out / "actors" / folder.parent.name / folder.name / "Repair.npz"
        h = emit(loc, **{k: z for k, z in base.items() if k != "levels"}, levels=arrays)
        card_path = loc.with_suffix(".json")
        receipt(card_path, dict(sha256=h, mode="Repair", records=records, source=card["sha256"], links=links_seen,
                                donors={card["mode"]: card["sha256"] for _, card in donors}))
        seals[folder.name] = str(card_path)
    if len(seals) != 44:
        raise ValueError("V34 repairs must cover the locked 44-case inventory")
    receipt(out / "actor_seal.json", dict(maps=seals, candidate_generation=cfg))


def evaluate(v32, out, v17):
    cfg = json.loads(V32_PROTOCOL.read_text())
    actor = sealed(out / "actor_seal.json")
    scenes = []
    table = []
    for sid, path in sorted(actor["maps"].items()):
        path = Path(path)
        z, card = read_map(path.with_suffix(".npz"))
        fold = path.parents[1].name
        scene = sealed(v32 / "repair-scores" / fold / f"{sid}.json")
        archive, _ = reference(v17, sid)
        idx = fixed_index(z["xyz_mm"], archive)
        lum = archive["part"] < 3
        baselines = {}
        for tag in BASELINES:
            old, old_card = read_map(v32 / "inventory" / fold / sid / f"{tag}.npz")
            i = fixed_index(old["xyz_mm"], archive)
            seen, _, _, _, _, good = compare_fixed(i, fields(old["part"], old["levels"][0], old["side"]), archive)
            baselines[tag] = good, seen, scene["modes"][tag]["map_rows"][0], old_card["records"][0]["anchor"]
        old_best = max(r["lumbar"] for mode in scene["modes"].values() for r in mode["map_rows"])
        rows = []
        _, ref_seen, _, ref_anchor = baselines["E0-S1"]
        result, _, _ = diagnostics(idx, fields(z["part"], z["levels"][0], z["side"]), z["membership"], archive)
        ref_error = baselines["E0-S1"][2]["selected_anchor_error_mm"]
        for level, r in zip(z["levels"], card["records"], strict=True):
            seen, _, _, ok, _, good = compare_fixed(idx, fields(z["part"], level, z["side"]), archive)
            if not np.array_equal(ref_seen, seen):
                raise ValueError("Baseline support changed through repair")
            preservation = {}
            for tag, (prev, support, old_summary, base_anchor) in baselines.items():
                current = r["anchor"]
                # Chain candidates must use an anchor from the exact baseline
                # domain for promotion-sensitive comparisons. Unresolved cross
                # domain anchor comparisons are excluded from constraints.
                anchor_ok = current == base_anchor
                if current == ref_anchor:
                    anchor_ok |= old_summary["preserve"]["E0-S1"]["anchor_ok"] and tag == "E0-S1"
                    anchor_ok |= baselines["E0-S1"][2]["preserve"][tag]["anchor_ok"]
                preservation[tag] = dict(**scores_against(good, seen, prev, support, lum), anchor_ok=anchor_ok,
                                         old_lumbar=int((prev&lum).sum()), old_full=int(prev.sum()))
            rows.append(dict(id=r["id"], mode="Repair", rank=None, eligible=r["eligible"],
                             lumbar=int((good&lum).sum()), full=int(good.sum()), level=int((ok[:, 1]&lum).sum()),
                             preserve=preservation, selected_anchor_error_mm=ref_error if r["anchor"] == ref_anchor else None))
        scene["modes"]["Repair"] = dict(map_rows=rows)
        scenes.append(scene)
        s = rows[0]["preserve"]["E0-S1"]["lumbar"]
        table.append(dict(case=sid, cohort=scene["cohort"], denominator=scene["den"], full_denominator=scene["full_den"],
                          baseline=baselines["E0-S1"][2]["lumbar"], actual=rows[0]["lumbar"], full=rows[0]["full"],
                          **{k:result[k] for k in ("matched", "part", "side", "level", "part_side", "perfect_level")},
                          capacity_before=old_best, capacity_after=max(old_best, max(r["lumbar"] for r in rows)),
                          capacity_exact=max([old_best]+[r["lumbar"] for r,c in zip(rows,card["records"],strict=True)
                                                        if c.get("same_reconstruction")]),
                          gained=s["new"], damaged=s["lost"], complete_maps=len(rows)))
    assert sum(x["denominator"] for x in table) == cfg["denominators"]["all"]
    assert sum(x["full_denominator"] for x in table) == cfg["denominators"]["full"]
    write_csv(out/"per_anatomy.csv", table)
    cohorts = []
    for group in ("D28", "calibration", "retrospective", "all"):
        selected = [x for x in table if x["cohort"] == group or group == "all"]
        acc = np.array([x["actual"] / x["denominator"] for x in selected])
        cohorts.append(dict(cohort=group, anatomies=len(selected), **{
            k:sum(r[k] for r in selected) for k in selected[0] if k not in {"case", "cohort"}
        }, macro=float(acc.mean()), worst=float(acc.min()), lower_quartile=float(np.sort(acc)[:int(np.ceil(len(acc)/4))].mean()),
            cases_above_90=sum(10*r["actual"] > 9*r["denominator"] for r in selected)))
    write_csv(out/"per_cohort.csv", cohorts)
    choices = [{tag} for tag in BASELINES] + [set(BASELINES)]
    oracle = {"+".join(sorted(b)):preservation_oracle(scenes, sorted(b), cfg) for b in choices}
    receipt(out/"preservation_oracle.json", oracle)
    receipt(out/"actual_preservation.json", {
        s["case"]:s["modes"]["Repair"]["map_rows"][0]["preserve"] for s in scenes
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "evaluate"))
    for name in ("v32", "out", "source"):
        parser.add_argument(name, type=Path)
    p = parser.parse_args()
    if p.action == "generate":
        generate_all(p.v32, p.out, json.loads(p.source.read_text())["repair"])
    else:
        evaluate(p.v32, p.out, p.source)


if __name__ == "__main__":
    main()
