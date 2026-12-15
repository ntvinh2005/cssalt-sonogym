"""Train joint-utility and gain/damage decisions from completed nested maps."""

from itertools import combinations

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v29_evaluate import diagnostics, fields, reference
from .stage1_landmark_v31_evaluate import fixed_index
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v93_binary import fit_logistic
from .stage1_landmark_v33_nested import V17


FEATURES = (
    "lumbar_support", "mean_assigned_part_probability", "assigned_side_coverage", "supported_edge_fraction",
    "mean_signed_edge_probability", "shared_signed_edge_probability_change", "has_shared_edges",
    "bounded_absolute_anchor_distance", "has_measured_sacrum", "changed", "filled", "removed",
    "reassigned", "affected_cluster_fraction",
)


def features(card, data):
    """All quantities use the candidate and the corresponding measured actor."""
    lookup = {str(n["id"]): n for n in card["nodes"]}
    edge = [(str(i), str(j)) for i, j in card["edges"]]
    prob = card["probabilities"]["learned"]
    baseline = data["level"][card["P2"]]
    base_map = card["candidates"][card["P2"]]["completed"]
    confidence = data["probability"].max(axis=1)
    lumbar = data["semantic"] < 3
    n = max(1, int(lumbar.sum()))
    anchors = [a for a in card["anchors"] if a["valid"]]
    result = []
    for candidate, point_level in zip(card["candidates"], data["level"], strict=True):
        completed = candidate["completed"]
        at = point_level > 0
        common = set(base_map) & set(completed)
        qualified = [(i, j, p) for (i, j), p in zip(edge, prob, strict=True)
                     if i in completed and j in completed]
        relationship = [p[completed[j]-completed[i]+4] for i, j, p in qualified]
        shared = [p[completed[j]-completed[i]+4]-p[base_map[j]-base_map[i]+4]
                  for i, j, p in qualified if i in common and j in common]
        distances = []
        caudal = max(completed.values(), default=0)
        caudal_centers = [lookup[i]["s_common"] for i in completed if completed[i] == caudal]
        if caudal_centers:
            distances = [abs(np.median(caudal_centers)-a["s"]) for a in anchors]
        difference = int(np.count_nonzero(at != (baseline > 0)))
        result.append([
            at.sum()/n, float(confidence[at].mean()) if at.any() else 0,
            np.count_nonzero(at & (data["side"] >= 0))/max(1, at.sum()),
            len(qualified)/max(1, len(edge)), float(np.mean(relationship)) if relationship else 0,
            float(np.mean(shared)) if shared else 0, int(bool(shared)),
            min(100, min(distances))/100 if distances else 0, int(bool(distances)),
            np.count_nonzero(point_level != baseline)/n,
            np.count_nonzero(at & (baseline == 0))/n,
            np.count_nonzero((~at) & (baseline > 0))/n,
            np.count_nonzero((point_level != baseline) & (baseline > 0))/n,
            sum(base_map.get(i) != completed.get(i) for i in set(base_map) | set(completed))/max(1, len(lookup)),
        ])
        if not 0 <= difference <= n:
            raise ValueError("Changed assignment support exceeds measured lumbar support")
    result = np.asarray(result)
    names = card.get("additional_feature_names", [])
    if names:
        extra = np.asarray([c["selector_features"] for c in card["candidates"]], float)
        if extra.shape != (len(result), len(names)) or not np.isfinite(extra).all():
            raise ValueError("Invalid supplementary actor-visible selector features")
        result = np.column_stack((result, extra))
    return result


def candidates(out, plan):
    result = {}
    for name, route in plan["routes"].items():
        path = out / name
        seal = sealed(path / "candidate_seal.json")
        if seal["fit"] != route["fit"] or set(seal["actors"]) != set(route["targets"]):
            raise ValueError("Sealed downstream lineage differs")
        check(path / "graph.json", seal["priors"])
        assert sealed(path / "graph.json")["fit"] == route["fit"]
        for sid, digest in seal["actors"].items():
            actor = path / "actors" / sid / "actor.json"
            if sid in result or sid in route["fit"]:
                raise ValueError("Actor needs exactly one compatible exclusion route")
            check(actor, digest)
            card = sealed(actor)
            check(actor.with_name("maps.npz"), card["maps"])
            result[sid] = (card, npz(actor.with_name("maps.npz")), digest, name)
    return result


def score_card(root, card, data, sid):
    truth, stamp = reference(root / V17, sid)
    index = fixed_index(data["xyz_mm"], truth)
    summaries, masks = [], []
    for labels in data["level"]:
        summary, correct, seen = diagnostics(index, fields(data["semantic"], labels, data["side"]),
                                             data["membership"], truth)
        summaries.append(summary)
        masks.append(correct)
    mask = np.stack(masks)
    lum = truth["part"] < 3
    base = mask[card["P2"]]
    gain = mask & ~base
    damage = base & ~mask
    result = np.column_stack((gain[:, lum].sum(1), damage[:, lum].sum(1), gain.sum(1), damage.sum(1)))
    return {"info": summaries, "ref": stamp, "lum": lum, "seen": seen, "mask": mask, "outcomes": result}


def assemble_dataset(root, out, records, sids, role):
    features_only, evidence, rows = {}, {}, []
    for sid in sids:
        card, data, digest, route = records[sid]
        x = features(card, data)
        scored = score_card(root, card, data, sid)
        y = scored["outcomes"]
        count = int(scored["lum"].sum())
        full = len(scored["lum"])
        targets = {"lumbar_gain": y[:, 0], "lumbar_damage": y[:, 1], "full_gain": y[:, 2], "full_damage": y[:, 3]}
        sha = emit(out / "selector_targets" / role / f"{sid}.npz", **targets,
                   correctness=scored["mask"], measured_fixed_seen=scored["seen"])
        actor = emit(out / "selector_features" / role / f"{sid}.npz", values=x,
                     identity=np.arange(len(x)), baseline=np.int64(card["P2"]))
        receipt(out / "selector_targets" / role / f"{sid}.json", {"actor": digest, "features": actor,
               "reference": scored["ref"], "reference_scope": [count, full], "utility": sha, "route": route})
        for i, row in enumerate(scored["info"]):
            rows.append({"case": sid, "role": role, "route": route, "candidate": i, "base": i == card["P2"],
                         "fixed_lumbar_den": count, "fixed_full_den": full, "fixed_lumbar": row["lumbar"],
                         "lumbar_gain": y[i, 0], "lumbar_damage": y[i, 1],
                         "full_gain": y[i, 2], "full_damage": y[i, 3], "actor_sha256": digest,
                         "candidate_sha256": card["candidates"][i]["point_sha256"]})
        features_only[sid] = x
        evidence[sid] = scored
    write_csv(out / f"utilities-{role}.csv", rows)
    return features_only, evidence


def weighted_pairs(features_by_case, evidence, cases, minimum):
    xs, weights, support = [], [], {}
    for sid in cases:
        x = features_by_case[sid]
        ys = evidence[sid]["outcomes"]
        net = (ys[:, 0]-ys[:, 1])/evidence[sid]["lum"].sum()
        pair = [(i, j) for i, j in combinations(range(len(x)), 2) if abs(net[i]-net[j]) >= minimum]
        if not pair:
            continue
        i, j = np.asarray(pair).T
        xs.append((x[i]-x[j])*np.sign(net[i]-net[j])[:, None])
        weights.append(np.full(len(pair), 1./len(pair)))
        support[sid] = len(pair)
    return xs, weights, support


def train(x, y, cases, cfg):
    pair, weights, support = weighted_pairs(x, y, cases, cfg["paired_utility_minimum"])
    if len(support) < cfg["minimum_fit_anatomies"]:
        raise ValueError(f"Only {len(support)} fitting anatomies have nontrivial utility differences")
    diff = np.concatenate(pair)
    w = np.concatenate(weights)/len(support)
    scale = np.maximum(np.sqrt(np.average(diff**2, axis=0, weights=w)), .03)
    objective, trace = fit_logistic(np.concatenate((diff, -diff))/scale,
                                    np.repeat([1., 0.], len(diff)), np.tile(w*.5, 2),
                                    penalty=cfg["selector_regularization"])
    values = np.concatenate([x[sid] for sid in cases])
    weights = np.concatenate([np.full(len(x[sid]), 1/(len(x[sid])*len(cases))) for sid in cases])
    outcomes = np.concatenate([y[sid]["outcomes"]/np.array([y[sid]["lum"].sum()]*2 +
                              [len(y[sid]["lum"])]*2) for sid in cases])
    center = np.average(values, axis=0, weights=weights)
    scale_dense = np.maximum(np.sqrt(np.average((values-center)**2, axis=0, weights=weights)), .03)
    features = np.column_stack((np.ones(len(values)), (values-center)/scale_dense))
    penalty = np.diag(np.r_[0., np.full(features.shape[1]-1, cfg["selector_regularization"])])
    coef = np.linalg.solve(features.T @ (features*weights[:, None])+penalty,
                           features.T @ (outcomes*weights[:, None]))
    return {"features": [*FEATURES, *cfg.get("additional_feature_names", [])], "pair_coef": objective[:-1]/scale, "pair_trace": trace, "pairs": support,
            "center": center, "scale": scale_dense, "gain_damage_coef": coef}


def decide(card, x, model, cfg):
    base = card["P2"]
    pair_scores = x @ np.asarray(model["pair_coef"])
    prediction = np.clip(np.column_stack((np.ones(len(x)), (x-model["center"])/model["scale"])) @
                         np.asarray(model["gain_damage_coef"]), 0., 1.)
    # Baseline utility is identically zero by definition.
    prediction[base] = 0
    net = prediction[:, 0]-prediction[:, 1]
    safe = ((net >= cfg["minimum_predicted_net_gain"])
            & (prediction[:, [1, 3]].max(axis=1) <= cfg["maximum_predicted_damage_fraction"])
            & (x[:, 4] >= x[base, 4]) & (x[:, 8] > 0))
    safe[base] = True
    pair_safe = np.where(safe, pair_scores, -np.inf).argmax()
    gain_safe = np.where(safe, net, -np.inf).argmax()
    return {"P2": base, "S2": card["S2"], "pairwise": int(pair_scores.argmax()),
            "gain_damage": int(net.argmax()), "pairwise_safeguarded": int(pair_safe),
            "gain_damage_safeguarded": int(gain_safe)}, {"pair_score": pair_scores, "expected": prediction, "eligible": safe}


def summarize(out, records, decisions, evaluator, cases, role):
    rows = []
    for sid in cases:
        card = records[sid][0]
        ev = evaluator[sid]
        choices = {"Candidate Oracle": max(range(len(ev["info"])), key=lambda i: ev["info"][i]["lumbar"]),
                   **decisions[sid]}
        baseline_correct = ev["info"][card["P2"]]["lumbar"]
        for method, i in choices.items():
            stat = ev["info"][i]
            y = ev["outcomes"][i]
            rows.append({"case": sid, "role": role, "method": method, "candidate": i, **stat,
                         "baseline_lumbar": baseline_correct, "gained_lumbar": y[0], "damaged_lumbar": y[1],
                         "gained_full": y[2], "damaged_full": y[3],
                         "new_catastrophe": baseline_correct*5 >= stat["lumbar_den"] and stat["lumbar"]*5 < stat["lumbar_den"]})
    write_csv(out / f"evaluation-{role}.csv", rows)
    summary = {}
    for method in choices:
        rr = [r for r in rows if r["method"] == method]
        acc = sorted(r["lumbar"]/r["lumbar_den"] for r in rr)
        report = {k: sum(r[k] for r in rr) for k in ("lumbar", "lumbar_den", "full", "full_den", "gained_lumbar",
                                                    "damaged_lumbar", "gained_full", "damaged_full", "new_catastrophe")}
        report.update(macro=float(np.mean(acc)), worst=acc[0], tail=float(np.mean(acc[:max(1, int(np.ceil(len(acc)/4)))])),
                      above_90=sum(10*r["lumbar"] > 9*r["lumbar_den"] for r in rr))
        summary[method] = report
    receipt(out / f"results-{role}.json", summary)
    return summary


def run(root, out, plan, cfg):
    records = candidates(out, plan)
    fit = plan["roles"]["fit"]
    validation = plan["roles"]["inner"]
    held = plan["roles"]["held"]
    x, y = assemble_dataset(root, out, records, fit, "fitting")
    valid_x, valid_y = assemble_dataset(root, out, records, validation, "validation")
    adequate_validation = [sid for sid in validation if len(records[sid][0]["candidates"]) > 1]
    if len(adequate_validation) < cfg["minimum_validation_anatomies"]:
        raise ValueError(f"Only {len(adequate_validation)} validation anatomies have candidate alternatives")
    selector = train(x, y, fit, cfg)
    receipt(out / "selector.json", {"weights": selector, "training": fit, "validation": validation,
                                    "outer_held_exclusions": held, "plan": file_sha256(out/"plan.json"),
                                    "fitting_utilities": file_sha256(out/"utilities-fitting.csv")})
    vd = {sid: decide(records[sid][0], valid_x[sid], selector, cfg)[0] for sid in validation}
    ranked = summarize(out, records, vd, valid_y, validation, "validation")
    options = ("pairwise_safeguarded", "gain_damage_safeguarded")
    chosen = max(options, key=lambda method: (ranked[method]["lumbar"], ranked[method]["tail"]))
    receipt(out / "decision_lock.json", {"selected": chosen, "selector": file_sha256(out/"selector.json"),
                                         "validation": file_sha256(out/"results-validation.json")})
    output = {}
    for sid in held:
        card, data, stamp, _ = records[sid]
        output[sid], trace = decide(card, features(card, data), selector, cfg)
        output[sid]["validation_locked"] = output[sid][chosen]
        emit(out/"decisions"/f"{sid}.npz", **trace, semantic=data["semantic"], side=data["side"],
             xyz_mm=data["xyz_mm"], vertex_index=data["vertex_index"], membership=data["membership"],
             **{key: data["level"][i] for key, i in output[sid].items()})
        receipt(out/"decisions"/f"{sid}.json", {"decisions": output[sid], "inventory_actor": stamp,
                "lock": file_sha256(out/"decision_lock.json"), "arrays": file_sha256(out/"decisions"/f"{sid}.npz")})
    # Open held utility only after the actor outputs and the inner decision are sealed.
    _, held_scores = assemble_dataset(root, out, records, held, "held")
    summarize(out, records, output, held_scores, held, "held")
