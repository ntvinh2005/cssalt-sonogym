"""V39 structural replay on immutable maps and evaluator-only capacity menus."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from archives import arrays, digest, index_for, preservation, score, sealed, verified, verified_arrays
from workflows.multi_anatomy.stage1_landmark_v32_oracle import BASELINES, preservation_oracle


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def incumbent_errors(seen, fields, correct, lumbar):
    part, level, side = fields
    matched = seen & lumbar
    counts = {
        "missing": int((lumbar & ~seen).sum()),
        "level_only": int((matched & part & ~level & side).sum()),
        "side_only": int((matched & part & level & ~side).sum()),
        "part_only": int((matched & ~part & level & side).sum()),
        "multiple": int((matched & ((part.astype(int) + level + side) <= 1)).sum()),
    }
    if sum(counts.values()) != int((lumbar & ~correct).sum()):
        raise ValueError("Error decomposition did not partition every incorrect lumbar bin")
    return counts


def vertex_choice(data, index, reference, change, unit, old):
    """Maximize joint correctness exactly over independent labeled measured units."""
    nearest = np.maximum(index, 0)
    part = data["part"][nearest]
    eligible = (index >= 0) & (part < 3) & (part == reference["part"])
    level = old.copy()
    side = data["side"].copy()
    if change == "level":
        eligible &= np.where(part == 2, 2, side[nearest]) == reference["side"]
        target = reference["owner"]
        choices = range(1, 6)
        incumbent = level
    elif change == "side":
        eligible &= (part < 2) & (old[nearest] == reference["owner"])
        target = reference["side"]
        choices = range(2)
        incumbent = side
    elif change == "both":
        target = reference["owner"] * 3 + reference["side"]
        choices = range(3, 18)
        incumbent = level * 3 + np.where(data["part"] == 2, 2, side)
    else:
        raise ValueError(change)
    selected = eligible & (unit[nearest] >= 0)
    n_units = int(unit.max()) + 1
    if not n_units:
        return level, side
    score_table = np.zeros((n_units, max(choices) + 1), dtype=int)
    mapped = unit[nearest[selected]]
    np.add.at(score_table, (mapped, target[selected]), 1)
    best = score_table[:, list(choices)].argmax(axis=1) + min(choices)
    best_score = score_table[np.arange(n_units), best]
    incumbent_score = np.bincount(
        mapped, weights=(incumbent[nearest[selected]] == target[selected]), minlength=n_units
    )
    update = (unit >= 0) & (best_score[np.maximum(unit, 0)] > incumbent_score[np.maximum(unit, 0)])
    values = best[unit[update]]
    if change == "level":
        level[update] = values
    elif change == "side":
        side[update] = values
    else:
        level[update] = values // 3
        lateral = update & (data["part"] < 2)
        side[lateral] = best[unit[lateral]] % 3
    return level, side


def ordered_assignments(data, index, reference, old, nodes, *, sharing, gaps, skip):
    """Exact longitudinal assignment optimum under the specified ordering constraints."""
    ordered = sorted(nodes, key=lambda node: (node["s_common"], node["id"]))
    labels = [node["id"] for node in ordered]
    if not labels:
        return old.copy()
    lookup = {label: rank for rank, label in enumerate(labels)}
    group = np.array([lookup.get(label, -1) for label in data["membership"]])
    nearest = np.maximum(index, 0)
    seen, (part, _, side), incumbent = score(data, old, index, reference)
    eligible = seen & part & side & (reference["part"] < 3) & (group[nearest] >= 0)
    accumulated = np.zeros((len(labels), 6), dtype=int)
    np.add.at(accumulated, (group[nearest[eligible]], reference["owner"][eligible]), 1)
    old_scores = np.bincount(group[nearest[eligible]], weights=incumbent[eligible], minlength=len(labels))
    states = {6: (0, ())}
    for rank in range(len(labels)):
        next_states = {}
        for previous, (value, route) in states.items():
            for level in range(6):
                if level == 0:
                    if not skip:
                        continue
                    state, contribution = previous, old_scores[rank]
                else:
                    if previous != 6 and (level > previous - (not sharing) or (not gaps and previous - level > 1)):
                        continue
                    state, contribution = level, accumulated[rank, level]
                option = (value + contribution, route + (level,))
                if state not in next_states or option[0] > next_states[state][0]:
                    next_states[state] = option
        states = next_states
    if not states:
        return old.copy()
    _, best = max(states.values(), key=lambda item: item[0])
    result = old.copy()
    for label, level in zip(labels, best, strict=True):
        if level:
            result[data["membership"] == label] = level
    return result


def shift_candidates(level, part, *, whole):
    """Exhaustively enumerate constant ordinal offsets within existing labels."""
    present = np.unique(level[(part < 3) & (level > 0)])
    if not len(present):
        return
    spans = [(present[0], present[-1])] if whole else [
        (a, b) for a in present for b in present if a <= b and (a, b) != (present[0], present[-1])
    ]
    for lo, hi in spans:
        selected = (part < 3) & (level >= lo) & (level <= hi)
        for shift in range(1 - int(lo), 6 - int(hi)):
            if shift == 0:
                continue
            result = level.copy()
            result[selected] += shift
            yield f"{lo}-{hi}:{shift:+d}", result


def load_baselines(folder, reference, scene):
    baselines = {}
    for name in BASELINES:
        data, card = verified_arrays(folder / f"{name}.npz")
        index = index_for(data["xyz_mm"], reference)
        seen, _, correct = score(data, data["levels"][0], index, reference)
        chosen = scene["modes"][name]["map_rows"][0]
        if chosen["lumbar"] != int((correct & (reference["part"] < 3)).sum()):
            raise ValueError(f"Archived baseline score disagrees for {folder.name} {name}")
        baselines[name] = correct, seen, card["records"][0]["anchor"], chosen
    return baselines


def record(mode, identifier, labels, side, data, index, reference, anchor, comparators, old_correct):
    seen, fields, correct = score(data, labels, index, reference, side)
    lumbar = reference["part"] < 3
    canonical = comparators["E0-S1"]
    preserve = {}
    for name, (previous, support, previous_anchor, _) in comparators.items():
        anchor_ok = anchor == previous_anchor or (
            anchor == canonical[2] and canonical[3]["preserve"][name]["anchor_ok"]
        )
        preserve[name] = preservation(correct, seen, previous, support, lumbar, anchor_ok)
    return {
        "mode": mode,
        "id": identifier,
        "lumbar": int((correct & lumbar).sum()),
        "full": int(correct.sum()),
        "level": int((fields[1] & lumbar).sum()),
        "preserve": preserve,
        "V34_gain": int((correct & ~old_correct & lumbar).sum()),
        "V34_damage": int((old_correct & ~correct & lumbar).sum()),
    }, correct


def historical_archived_rows(scene, mask_bank, old_correct, lumbar):
    """Audit all archived candidate totals from the SHA-verified packed masks."""
    for name, mode in scene["modes"].items():
        for item, packed in zip(mode["map_rows"], mask_bank[name], strict=True):
            correct = np.unpackbits(packed, count=len(lumbar)).astype(bool)
            if int((correct & lumbar).sum()) != item["lumbar"] or int(correct.sum()) != item["full"]:
                raise ValueError(f"Mismatched packed correctness for {name} {item['id']}")
            item["V34_gain"] = int((correct & ~old_correct & lumbar).sum())
            item["V34_damage"] = int((old_correct & ~correct & lumbar).sum())


def replay(shared, reference_dir, output, protocol, *, indexes_only=False):
    repair_root = shared / "sonogym-v34" / "repair"
    repair = sealed(repair_root / "actor_seal.json")
    historical = sealed(repair_root / "preservation_oracle.json")
    rows, archives = [], {}
    menus = defaultdict(list)
    evidence = {}
    for case, location in sorted(repair["maps"].items()):
        relative = Path(location).relative_to(Path(location).parents[3])
        source = repair_root / relative
        data, card = verified_arrays(source.with_suffix(".npz"))
        fold = source.parents[1].name
        reference, ref_card = verified_arrays(reference_dir / f"{case}.npz", "reference_sha256")
        index = index_for(data["xyz_mm"], reference)
        np.testing.assert_array_equal(data["vertex"], reference["E0_vertex_index"])
        np.testing.assert_array_equal(index, reference["E0_fixed_index"])
        incumbent = data["levels"][0]
        seen, fields, old_correct = score(data, incumbent, index, reference)
        lumbar = reference["part"] < 3
        old = int((old_correct & lumbar).sum())
        frozen = shared / "sonogym-v37" / "audit" / "maps" / f"{case}.npz"
        v37 = arrays(frozen)
        np.testing.assert_array_equal(data["vertex"], v37.pop("vertex"))
        np.testing.assert_array_equal(incumbent, v37["O0"])
        v38_file = shared / "sonogym-v38" / "stage1" / "evaluation" / f"{case}.npz"
        v38, v38_card = verified_arrays(v38_file, "arrays")
        if v38_card["reference"] != ref_card["reference_sha256"]:
            raise ValueError(f"V38 reference changed for {case}")
        np.testing.assert_array_equal(data["vertex"], v38["vertex"])
        archives[case] = {
            "reference_sha256": ref_card["reference_sha256"], "v34_sha256": card["sha256"],
            "v37_sha256": digest(frozen), "v38_sha256": digest(v38_file),
        }
        scored = {arm: int((score(data, level, index, reference)[2] & lumbar).sum()) for arm, level in v37.items()}
        np.testing.assert_array_equal(incumbent, v38["Safeguarded_V34"])
        row = {
            "anatomy": case, "fold": fold, "lumbar_bins": int(lumbar.sum()), "full_bins": len(lumbar),
            "V34_lumbar": old, "V34_full": int(old_correct.sum()),
            **incumbent_errors(seen, fields, old_correct, lumbar),
            "perfect_level": int((lumbar & fields[0] & fields[2]).sum()),
            "perfect_side": int((lumbar & fields[0] & fields[1]).sum()), **scored,
        }
        rows.append(row)
        if indexes_only:
            continue

        v32 = shared / "sonogym-v32"
        scene_file = v32 / "repair-scores" / fold / f"{case}.json"
        scene = sealed(scene_file)
        verified(scene_file.with_suffix(".npz"), scene["sha256"])
        historical_archived_rows(scene, arrays(scene_file.with_suffix(".npz")), old_correct, lumbar)
        inventory = v32 / "inventory" / fold / case
        comparators = load_baselines(inventory, reference, scene)
        row["E0_archived"] = int((comparators["E0-original"][0] & lumbar).sum())
        row["R2_G0"] = int((comparators["Official-original"][0] & lumbar).sum())
        _, base_card = verified_arrays(inventory / "E0-S1.npz")
        actor_path = Path(base_card["source"]["source"]) / "actor.json"
        verified(actor_path, base_card["source"]["actor_hash"])
        actor = json.loads(actor_path.read_text())
        anchor = card["records"][0]["anchor"]
        scene["modes"]["Repair"] = {
            "map_rows": [
                record("Repair", item["id"], level, None, data, index, reference, item["anchor"],
                       comparators, old_correct)[0]
                for item, level in zip(card["records"], data["levels"], strict=True)
            ]
        }
        baseline_rows = [mode["map_rows"][0] for mode in scene["modes"].values()]
        archived = [item for mode in scene["modes"].values() for item in mode["map_rows"]]

        def current(mode, label, level, side=None):
            return record(mode, label, level, side, data, index, reference, anchor, comparators, old_correct)[0]

        menus["emitted_maps"].append((scene, baseline_rows))
        menus["archived_candidates"].append((scene, archived))
        for name, sharing, gaps, skip in (
            ("strict_distinct", False, False, False),
            ("share_no_gaps", True, False, False),
            ("share_missing_slots", True, True, False),
            ("share_and_leave_unresolved", True, True, True),
        ):
            proposed = ordered_assignments(data, index, reference, incumbent, actor["nodes"],
                                           sharing=sharing, gaps=gaps, skip=skip)
            menus[name].append((scene, [scene["modes"]["Repair"]["map_rows"][0], current(name, "best", proposed)]))

        for name, mapping, mode in (
            ("independent_fragment_level", data["membership"], "level"),
            ("split_measured_level", np.arange(len(incumbent)), "level"),
            ("side_only", np.arange(len(incumbent)), "side"),
            ("joint_point_level_and_side", np.arange(len(incumbent)), "both"),
        ):
            proposed, side = vertex_choice(data, index, reference, mode, mapping, incumbent)
            menus[name].append((scene, [scene["modes"]["Repair"]["map_rows"][0],
                                        current(name, "best", proposed, side)]))
        for name, whole in (("contiguous_region_shift", False), ("whole_chain_shift", True)):
            options = [current(name, key, proposed) for key, proposed in shift_candidates(incumbent, data["part"], whole=whole)]
            menus[name].append((scene, [scene["modes"]["Repair"]["map_rows"][0], *options]))

    write_csv(output / "replay_per_anatomy.csv", rows)
    (output / "input_hashes.json").write_text(json.dumps(archives, indent=2, sort_keys=True) + "\n")
    summarize_baseline(rows, output)
    if indexes_only:
        return
    summarize_menus(menus, protocol, output, historical)


def summarize_baseline(rows, output):
    total = {key: sum(row[key] for row in rows) for key in rows[0] if key not in {"anatomy", "fold"}}
    accuracy = np.asarray([row["V34_lumbar"] / row["lumbar_bins"] for row in rows])
    summary = {
        "anatomies": len(rows), **total, "macro": float(accuracy.mean()), "median": float(np.median(accuracy)),
        "p25": float(np.quantile(accuracy, 0.25)), "weakest_quartile": float(np.sort(accuracy)[:int(np.ceil(len(rows) / 4))].mean()),
        "above_90_percent": int((accuracy > 0.90).sum()), "below_20_percent": int((accuracy < 0.20).sum()),
        "worst": float(accuracy.min()),
    }
    (output / "historical_replay.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, sort_keys=True), flush=True)


def summarize_menus(menus, protocol, output, historical):
    cfg = json.loads(protocol.read_text())
    constraints = [(name,) for name in BASELINES] + [BASELINES]
    result = {}
    csv_rows = []
    for menu, catalog in menus.items():
        records = [max(options, key=lambda option: (option["lumbar"], -option["V34_damage"]))
                   for _, options in catalog]
        bests = {scene["case"]: item for (scene, _), item in zip(catalog, records, strict=True)}
        result[menu] = {
            "lumbar": sum(item["lumbar"] for item in records),
            "full": sum(item["full"] for item in records),
            "gained": sum(item["V34_gain"] for item in records),
            "damaged": sum(item["V34_damage"] for item in records),
            "affected": sum(item["V34_gain"] + item["V34_damage"] > 0 for item in records),
            "constraints": {},
        }
        for scene, options in catalog:
            item = bests[scene["case"]]
            csv_rows.append({
                "menu": menu, "anatomy": scene["case"], "cohort": scene["cohort"], "den": scene["den"],
                "options": len(options), "lumbar": item["lumbar"], "damage": item["V34_damage"],
                "gain": item["V34_gain"], "best_map": item["id"], "best_mode": item["mode"],
            })
        solver_inputs = [{**scene, "modes": {menu: {"map_rows": options}}} for scene, options in catalog]
        for tags in constraints:
            key = "+".join(sorted(tags))
            answer = preservation_oracle(solver_inputs, sorted(tags), cfg)
            if menu == "archived_candidates":
                expected = historical[key]
                if (answer["status"], answer["correct"], answer.get("eligible")) != (
                    expected["status"], expected["correct"], expected.get("eligible")
                ):
                    raise ValueError(f"Historical V34 constraint replay diverged for {key}")
            result[menu]["constraints"][key] = {
                k: v for k, v in answer.items() if k != "witness"
            }
            if "witness" in answer:
                lookup = {(scene["case"], item["mode"], item["id"]): item
                          for scene, options in catalog for item in options}
                selected = [lookup[row["case"], row["mode"], row["id"]] for row in answer["witness"]]
                result[menu]["constraints"][key].update({
                    "gained": sum(item["V34_gain"] for item in selected),
                    "damaged": sum(item["V34_damage"] for item in selected),
                    "affected": sum(item["V34_gain"] + item["V34_damage"] > 0 for item in selected),
                })
        print(menu, json.dumps(result[menu], sort_keys=True), flush=True)
    write_csv(output / "capacity_per_anatomy.csv", csv_rows)
    (output / "capacity.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--indexes-only", action="store_true")
    opts = parser.parse_args()
    replay(opts.shared, opts.reference, opts.output,
           Path("experiments/multi_anatomy/stage1_model_b_v32/protocol.json"),
           indexes_only=opts.indexes_only)
