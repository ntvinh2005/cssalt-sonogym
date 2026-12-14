"""Evaluate nested capacity, preserved identities and observed Sacrum sequences."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v17_data import V3, measured
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v29_evaluate import reference
from .stage1_landmark_v131_run import ORIGINAL, qualified_anchor
from .stage1_landmark_v29_geometry import AXIS
from .stage1_landmark_v29_metrics import compare_fixed, fields
from .stage1_landmark_v30_evaluate import fixed_cluster_level
from .stage1_landmark_v31_evaluate import fixed_index
from .stage1_landmark_v31_sequence import sequence_observations
from .stage1_landmark_v32_oracle import BASELINES, preservation_oracle, scene_summary, scores_against
from .stage1_landmark_v33_nested import V17
from .stage1_landmark_v33_selector import candidates, score_card
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz


V32 = Path("experiments/multi_anatomy/stage1_model_b_v32/protocol.json")


def get_anchor(record, card):
    if record["identity"] == card["P2"]:
        return card["numbering"]["anchor"]
    raw = record.get("raw_index")
    if raw is None:
        return None
    order = {"A1": 0, "H2": 1, "H3": 2}
    provenance = sorted((p for c in card["candidates"] for p in c["provenance"] if "position" in p),
                        key=lambda p: (order[p["family"]], p["position"]))
    alias = provenance[raw]
    if alias not in record["provenance"]:
        raise ValueError("Ranked alias does not belong to the completed candidate")
    return card["anchors"][alias["anchor"]]


def protected_anchor(new, old, reference_edge, tolerance):
    if not old or not old["valid"]:
        return True
    if new is None or not new["valid"]:
        return False
    if not reference_edge["valid"]:
        return new["s"] == old["s"]
    return (abs(new["s"]-reference_edge["s"]) <= abs(old["s"]-reference_edge["s"])+tolerance)



def modes(root, out, nested, scene, record, cfg):
    sid = scene["case"]
    card, data, _, _ = record
    truth, stamp = reference(root / V17, sid)
    if scene["reference"] != stamp:
        raise ValueError("V33 fixed reference differs from V32")
    idx = fixed_index(data["xyz_mm"], truth)
    capacity = score_card(root, card, data, sid)
    masks = capacity["mask"]
    seen, lum = capacity["seen"], capacity["lum"]
    priors = {}
    for mode in BASELINES:
        path = out.parent/"sonogym-v32"/"inventory"/nested["fold"]/sid/f"{mode}.npz"
        seal = sealed(path.with_suffix(".json"))
        check(path, seal["sha256"])
        a = npz(path)
        old_index = fixed_index(a["xyz_mm"], truth)
        old_fields = fields(a["part"], a["levels"][0], a["side"])
        earlier, _, _, _, _, correct = compare_fixed(old_index, old_fields, truth)
        priors[mode] = (correct, earlier, seal["records"][0]["anchor"])
        if mode == "E0-original":
            reference_edge = qualified_anchor(a["xyz_mm"]*AXIS,
                {"sacrum": truth["E0_reference_part"] == 3}, read_json(ORIGINAL))
    result = []
    for z, rec in enumerate(card["candidates"]):
        anchor = get_anchor(rec, card)
        v = {}
        for mode, (old, old_seen, old_anchor) in priors.items():
            v[mode] = {
                **scores_against(masks[z], seen, old, old_seen, lum),
                "anchor_ok": protected_anchor(anchor, old_anchor, reference_edge, cfg["anchor_loss_mm"]),
                "old_lumbar": int((old & lum).sum()), "old_full": int(old.sum()),
            }
        base = capacity["info"][z]
        result.append({"mode": "Nested", "id": z, "lumbar": base["lumbar"], "full": base["full"],
                       "eligible": z == card["P2"], "preserve": v,
                       "selected_anchor_s": anchor["s"] if anchor and anchor["valid"] else None})
    base = capacity["info"][card["P2"]]
    fixed_cluster = fixed_cluster_level({"semantic": data["semantic"], "level": data["level"][card["P2"]],
                                        "membership": data["membership"]}, data["side"], truth, idx)
    # V32 mode convention uses map_rows[0] as actor. Preserve true IDs.
    result.sort(key=lambda r: r["id"] != card["P2"])
    return {"components": base, "map_rows": result, "cluster": fixed_cluster}



def actual_preservation(out, scenes, held, maps):
    summary, raw, delta = {}, [], {}
    rows = {s["case"]: s for s in scenes}
    decisions = {}
    for sid in held:
        path = out/"nested/decisions"/f"{sid}.json"
        if path.exists():
            decisions[sid] = sealed(path)["decisions"]
    if set(decisions) != held:
        return
    for sid, chosen in decisions.items():
        for method, index in chosen.items():
            row = next(r for r in maps if r["case"] == sid and r["id"] == index)
            for baseline, p in row["preserve"].items():
                s = rows[sid]
                for scope in ("full", "lumbar"):
                    raw.append({"case": sid, "method": method, "baseline": baseline, "scope": scope,
                                **p[scope], "anchor_ok": p["anchor_ok"], "actual_lumbar": row["lumbar"],
                                "baseline_lumbar": p["old_lumbar"], "denominator": s["den"]})
                delta.setdefault((method, baseline), []).append((row["lumbar"]-p["old_lumbar"])/s["den"])
    write_csv(out/"nested"/"actual-preservation.csv", raw)
    rng = np.random.default_rng(330033)
    for method, baseline in delta:
        pair = delta[method, baseline]
        draw = np.asarray(pair)[rng.integers(len(pair), size=(2000, len(pair)))].mean(1)
        stats = {}
        for scope in ("full", "lumbar"):
            eligible = [r for r in raw if (r["method"], r["baseline"], r["scope"]) == (method, baseline, scope)]
            totals = {k: sum(r[k] for r in eligible) for k in
                      ("prior_shared", "lost_shared", "lost_off_support", "old_supported", "new_supported", "new", "lost")}
            totals["shared_preservation"] = 1-totals["lost_shared"]/max(1, totals["prior_shared"])
            stats[scope] = totals
        summary[f"{method} vs {baseline}"] = {"scopes": stats, "delta_macro": float(np.mean(pair)),
              "paired_ci_95": np.quantile(draw, [.025, .975]),
              "anchor_preserved_cases": sum(r["anchor_ok"] for r in eligible),
              "new_catastrophes": sum(5*r["baseline_lumbar"] >= r["denominator"] >
                                      5*r["actual_lumbar"] for r in eligible)}
    receipt(out/"nested"/"actual_preservation.json", summary)


def gather_capacity(root, out, nested, actors):
    v32 = out.parent/"sonogym-v32"
    cfg = read_json(V32)
    scenes = [sealed(path) for path in sorted((v32/"repair-scores").glob("*/*.json"))]
    if len(scenes) != 44:
        raise ValueError("Expected the complete sealed V32 benchmark")
    held = set(nested["roles"]["held"])
    before = [scene_summary(s, tuple(s["modes"])) for s in scenes]
    maps = []
    for s in scenes:
        if s["case"] not in held:
            continue
        added = modes(root, out, nested, s, actors[s["case"]], cfg)
        s["modes"]["Nested"] = added
        maps.extend({"case": s["case"], **r} for r in added["map_rows"])
    after = [scene_summary(s, tuple(s["modes"])) for s in scenes]
    summary = {}
    for scope, rows in (("V32", before), ("V32 plus seven nested", after),
                        ("V32 held subset", [r for r in before if r["case"] in held]),
                        ("Expanded held subset", [r for r in after if r["case"] in held])):
        summary[scope] = {k: sum(r[k] for r in rows) for k in
                          ("den", "matched", "part", "side", "part_side", "perfect_level", "fixed_cluster", "candidate", "emitted")}
    sc = [s for s in scenes if s["case"] in held]
    constraints = {}
    for group in [(b,) for b in BASELINES]+[BASELINES]:
        name = "+".join(group)
        constraints[name] = {"all": preservation_oracle(scenes, group, cfg),
                             "held_subset": preservation_oracle(sc, group, cfg)}
    actual_preservation(out, scenes, held, maps)
    write_csv(out/"nested"/"capacity-expanded.csv", after)
    write_csv(out/"nested"/"capacity-nested-maps.csv", maps)
    receipt(out/"nested"/"capacity.json", {"scope": summary, "constraints": constraints,
             "interpretation": "Evaluator-only complete-map choices. No new full-benchmark actor."})


def events(root, out, record):
    card, pred, _, route = record
    sid = card["anatomy"]
    raw, _, mapping = measured(out/"nested"/route/"reconstruction/A2"/sid)
    r = npz(root/V3/"supervision"/sid/"rays.npz")
    distance = np.linalg.norm(np.diff(r["origin"], axis=0), axis=1)
    discontinuity = np.r_[True, (np.diff(r["lane"]) != 0) | (np.diff(r["frame"]) != 1) | (distance > 8.)]
    obs = {"frame_ids": r["frame"], "frame_lane": r["lane"],
           "pose_origin": r["origin"], "segment": np.cumsum(discontinuity)}
    stats = sealed(out/"nested"/route/"graph.json")["priors_and_s2"]["prior"]["prior"]
    n = {a["id"]: a for a in card["nodes"]}
    anchors = card["anchors"]
    # Measured Sacrum-seeded interpretation. Competing proposed starts
    # come from the fold-local displacement prior; no Model C is assumed.
    seed = []
    for j, a in enumerate(anchors):
        if not a["valid"]:
            continue
        start = a["s"] + stats["gap"]
        options = sorted(n, key=lambda i: (abs(n[i]["s_common"]-start), i))[:3]
        for i in options:
            if abs(n[i]["s_common"]-start) <= min(stats["spacing"]*.5, 2*stats["gap_sd"]):
                seed.append((abs(n[i]["s_common"]-start), j, i))
    chosen = sorted(seed)[:3]
    landmark = {"ambiguous": not chosen,
                "hypotheses": [{"members": [i], "sacrum": j, "mode": "measured Sacrum start"}
                               for _,j,i in chosen]}
    support, paths = sequence_observations(obs, raw, pred["membership"], mapping, n, anchors, landmark,
                                          stats["spacing"], {"min_sweep_steps": 3})
    cards = card["candidates"]
    return support, paths, cards


def preference(first, second, paths):
    a, b = ({int(i): l for i, l in c["completed"].items()} for c in (first, second))
    paired = [np.mean([int(a[i] == l)-int(b[i] == l) for i, l in p["nodes"]])
              for p in paths if all(i in a and i in b for i, _ in p["nodes"])]
    return float(np.mean(paired)) if paired else None


def sequences(root, out, actors):
    receipt_dir = out/"nested"/"sequence"
    actual, synthetic = [], []
    for sid, record in actors.items():
        support, paths, cards = events(root, out, record)
        receipt(receipt_dir/f"{sid}.json", {"segments": support, "paths": paths, "C1": "missing",
                                          "null_available": True, "source": record[2]})
    for sid, record in actors.items():
        card, data, _, route = record
        a = sealed(receipt_dir/f"{sid}.json")
        paths = a["paths"]
        truth = score_card(root, card, data, sid)["info"]
        naturals = []
        for i,j in combinations(range(len(card["candidates"])), 2):
            first, second = card["candidates"][i], card["candidates"][j]
            m, n = first["completed"], second["completed"]
            if len(m) < 3 or set(m) != set(n):
                continue
            delta = set(m[k]-n[k] for k in m)
            utility = truth[i]["lumbar"]-truth[j]["lumbar"]
            measured = preference(first, second, paths)
            if not utility:
                continue
            s2 = first["score"]-second["score"] if "score" in first and "score" in second else None
            naturals.append({"case": sid, "route": route, "i": i, "j": j, "nodes": len(m),
                             "kind": "uniform shift" if len(delta) == 1 else "grouping",
                             "utility_i_minus_j": utility, "sequence_i_minus_j": measured,
                             "S2_i_minus_j": s2, "sequence_correct_preference": measured*utility > 0 if measured is not None else None})
        actual.extend(naturals)
        for p in paths:
            q = [level for _, level in p["nodes"]]
            for step in (-1, 1):
                eligible = [l for l in q if 1 <= l+step <= 5]
                if len(eligible) >= 2:
                    synthetic.append({"case": sid, "segment": p["segment"], "shift": step,
                                      "shared_nodes": len(eligible), "preference_for_seed_definition": 1.0,
                                      "purpose": "Sensitivity only. Does not establish that the seed is correct."})
    if actual:
        write_csv(out/"nested"/"sequence-natural.csv", actual)
    if synthetic:
        write_csv(out/"nested"/"sequence-synthetic.csv", synthetic)
    eligible = [r for r in actual if r["sequence_i_minus_j"] is not None]
    uniform = [r for r in eligible if r["kind"] == "uniform shift"]
    receipt(out/"nested"/"sequence.json", {"cases": len(actors), "natural_pairs": len(actual),
              "paired_with_measured_paths": len(eligible), "natural_uniform_shifts_supported": len(uniform),
              "uniform_shift_anatomies": sorted({r["case"] for r in uniform}),
              "uniform_shift_preferred": sum(r["sequence_correct_preference"] for r in uniform),
              "synthetic_checks": len(synthetic), "evidence_is_calibrated_for_replacement": False})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    plan = sealed(args.out/"nested"/"plan.json")
    actors = candidates(args.out/"nested", plan)
    gather_capacity(args.root, args.out, plan, actors)
    sequences(args.root, args.out, actors)


if __name__ == "__main__":
    main()
