"""Measured compatibility audit over sealed V32 and V34 maps."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v29_evaluate import reference
from .stage1_landmark_v29_metrics import compare_fixed, fields
from .stage1_landmark_v31_evaluate import fixed_index
from .stage1_landmark_v32_oracle import BASELINES, permitted, preservation_oracle, scores_against
from .stage1_landmark_v34_repair import read_map
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v81_data import receipt
from .stage1_model_c_v35_capture import V15, V17
from .stage1_model_c_v35_evaluate import load_benchmark
from .pre_v36_surfaces import observations as surface_observations, predict as surface_predict, projection as surface_projection

V34 = "V34-incumbent"
ARMS = ("O0", "O1", "O2", "O3", "O4")


def digest(*arrays):
    h = sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).view(np.uint8))
    return h.hexdigest()


def evidence(root, work, case, base, cfg):
    """Use qualified interface pairs in the evaluator and frozen C1 pairs in O0."""
    v21 = root / "stage1-model-b-v21"
    p = v21 / "actor" / f"{case}.json"
    actor = sealed(p)
    obs = []
    landmark = actor.get("structured")
    if landmark and actor["detector"]["scope"] == "held" and landmark["lanes"] is not None:
        obs.append(("actor_absolute", "C1", np.asarray(landmark["pairs"]) * [-1, 1, 1],
                    landmark["lanes"], file_sha256(p)))
    p = root / V15 / "annotations" / f"{case}.npz"
    card = sealed(p.with_suffix(".json"))
    check(p, card["arrays_sha256"])
    z = npz(p)
    for gap in range(5):
        ok = z["status"][:, gap] == 6
        obs.append(("absolute" if gap == 0 else "relative", f"margin-{gap + 1}",
                    z["xyz"][ok, gap], z["lane"][ok], card["arrays_sha256"]))
    cues = work / "sonogym-v34" / "side" / "actors" / f"{case}.json"
    side = []
    if cues.exists():
        card = sealed(cues)
        evidence_routes = card["actor_inputs"]
        path = cues.with_suffix(".npz")
        check(path, card["arrays"])
        values = npz(path)
        for mode in ("robot-transverse", "complementary"):
            if mode not in evidence_routes:
                continue
            witnesses = [x["xyz"] for x in evidence_routes[mode]["witnesses"] if x["type"] == "bilateral"]
            if len({int(np.round(x[0] / 4)) for x in witnesses}) < 2:
                continue
            xyz = base["xyz_mm"]
            distance, _ = cKDTree(np.asarray(witnesses)[:, :1]).query(xyz[:, :1])
            eligible = (distance <= 8) & (values[mode] >= 0) & (base["part"] < 2)
            for g in np.unique(base["membership"][eligible]):
                ix = np.flatnonzero(eligible & (base["membership"] == g))
                labels = set(values[mode][ix].tolist())
                if g >= 0 and len(ix) >= 12 and len(labels) == 1:
                    # Same group observed on two routes supplies one side claim.
                    if not any(q[0] == g for q in side):
                        side.append((int(g), ix, int(values[mode][ix[0]]), card["arrays"], mode))
    return obs, side


def witnesses(z, observed, cfg):
    """Bind both margins to coherent measured instances in the candidate cloud."""
    tree = cKDTree(z["xyz_mm"])
    member = np.where(z["part"] == 3, -2, z["membership"])
    result = {}
    for kind, label, xyz, lanes, token in observed:
        if len(xyz) < cfg["landmark_votes"] or len(set(lanes)) < cfg["landmark_lanes"]:
            continue
        lanes = np.asarray(lanes)
        dist, pick = tree.query(xyz.reshape(-1, 3), k=2)
        close = (dist[:, 0] <= cfg["landmark_endpoint_mm"]) & (
            (member[pick[:, 0]] == member[pick[:, 1]]) | (dist[:, 1] - dist[:, 0] >= .25))
        ids = pick[:, 0].reshape(-1, 2)
        groups = member[ids]
        same = close.reshape(-1, 2).all(axis=1) & np.all(groups != -1, axis=1)
        pairs = Counter(map(tuple, groups[same].tolist()))
        if not pairs:
            continue
        (hi, low), n = pairs.most_common(1)[0]
        keep = same & (groups[:, 0] == hi) & (groups[:, 1] == low)
        if (n < cfg["landmark_votes"] or hi < 0 or len(set(lanes[keep])) < cfg["landmark_lanes"]
                or n < cfg["landmark_agreement"] * same.sum()):
            continue
        result[label] = (int(hi), int(low), n, int(len(set(lanes[keep]))))
    return result


def levels_in_group(z, level, group, agreement):
    if group == -2:
        return 0
    values = level[z["membership"] == group]
    counts = Counter(values.tolist())
    if not counts:
        return None
    label, n = counts.most_common(1)[0]
    if label > 0 and n >= agreement * len(values):
        return int(label)
    return None


def signature(z, level, matches, observed, cfg):
    evidence = {}
    for kind, label, xyz, lanes, token in observed:
        if label not in matches:
            continue
        group, lower, _, _ = matches[label]
        upper = levels_in_group(z, level, group, cfg["landmark_agreement"])
        bottom = levels_in_group(z, level, lower, cfg["landmark_agreement"])
        if upper is None or bottom is None:
            continue
        if kind in ("absolute", "actor_absolute"):
            evidence[label] = upper if lower == -2 else -1
        else:
            evidence[label] = bottom - upper if lower >= 0 else -9
    return evidence


def partition_signature(z, index):
    match = index >= 0
    membership = z["membership"][np.maximum(0, index)]
    # Labels for anonymous instances are canonicalized by first shared occurrence.
    known = (membership >= 0) & match
    canon = np.full(len(index), -1, dtype=int)
    if known.any():
        _, first, inverse = np.unique(membership[known], return_index=True, return_inverse=True)
        canon[known] = np.argsort(np.argsort(first))[inverse]
    return canon


def comparison(old, cur, part, index_old, index_cur, old_groups, groups):
    shared = (index_old >= 0) & (index_cur >= 0) & (part < 3)
    affected = (np.any(old != cur, axis=1) & shared) | (((index_old >= 0) != (index_cur >= 0)) & (part < 3))
    representation = shared & (np.any(old[:, [0, 2]] != cur[:, [0, 2]], axis=1) | (old_groups != groups))
    valid = shared & (old[:, 1] > 0) & (cur[:, 1] > 0)
    changed = valid & (old[:, 1] != cur[:, 1])
    deltas = set((cur[valid, 1] - old[valid, 1]).tolist())
    fills = shared & (old[:, 1] == 0) & (cur[:, 1] > 0)
    lost = shared & (old[:, 1] > 0) & (cur[:, 1] == 0)
    coverage = bool(np.any(((index_old >= 0) != (index_cur >= 0)) & (part < 3)))
    categories = []
    if changed.any():
        categories.append("absolute_shift" if len(deltas) == 1 else "relative_grouping")
    if representation.any() or coverage:
        categories.append("representation")
    if fills.any() or lost.any():
        categories.append("incomplete")
    if not categories:
        categories.append("same_fixed_assignment")
    return dict(category="+".join(categories), affected_bins=int(affected.sum()),
                representation_bins=int(representation.sum()),
                part_disagreement=int((shared & (old[:, 0] != cur[:, 0])).sum()),
                side_disagreement=int((shared & (old[:, 2] != cur[:, 2])).sum()),
                instance_disagreement=int((shared & (old_groups != groups)).sum()),
                lumbar_support_disagreement=int((((index_old >= 0) != (index_cur >= 0)) & (part < 3)).sum()),
                filled=int(fills.sum()), dropped=int(lost.sum()), coupled=bool(changed.sum() and len(deltas) == 1))


def safe(scores, reference_tag, den, cfg):
    """Case-local sufficient version of the released preservation safeguards."""
    item = scores["preserve"][reference_tag]
    if not permitted(scores, (reference_tag,), den, cfg):
        return False
    return all(v["new_supported"] >= v["old_supported"] and
               100 * (v["lost_shared"] + v["lost_off_support"]) <=
               (100 - cfg["preservation_percent"]) * (v["prior_shared"] + v["lost_off_support"])
               for key, v in item.items() if key in ("full", "lumbar"))


def case_inventory(root, work, case, cfg, prior, out, hashes):
    v32, v34 = (work / f"sonogym-v{v}" for v in (32, 34))
    base, repaired, _ = load_benchmark(v34, case)
    repair_path = sealed(v34/"repair/actor_seal.json")["maps"][case]
    repair_card = sealed(Path(repair_path))
    folder, = (v32 / "inventory").glob(f"*/{case}")
    source = v32 / "repair-scores" / folder.parent.name / f"{case}.json"
    score = sealed(source)
    check(source.with_suffix(".npz"), score["sha256"])
    hashes.append(dict(case=case, path=str(source), sha256=file_sha256(source)))
    observed, side = evidence(root, work, case, base, cfg)
    surfaces, surface_log = surface_observations(root,work,case,base)
    for entry in surfaces:
        hashes.append(dict(case=case,path=f'{entry["label"]}/{entry["source"]}',sha256=entry["hash"]))
    for kind, label, xyz, lanes, token in observed:
        hashes.append(dict(case=case, path=label, sha256=token))
    archives = [(repaired, repair_card)]
    for p in sorted([*folder.glob("*.npz"), *(v32 / "repairs" / folder.parent.name / case).glob("*.npz")]):
        archives.append(read_map(p))
    signatures, actor_records, seen = {}, [], set()
    routes = {}
    for z, card in archives:
        mode = card["mode"]
        matches = witnesses(z, observed, cfg)
        surface_match=surface_projection(base,z,surfaces)
        routes[mode] = matches | {r["label"]:(None,None,r["frames"],r["lanes"])
                                  for r in surfaces if r["label"] in surface_match}
        geometry_hash = digest(z["xyz_mm"], z["vertex"], z["part"], z["side"])
        qualified_side = {}
        if side:
            dist, near = cKDTree(z["xyz_mm"]).query(base["xyz_mm"])
            for group, ids, expected, _, _ in side:
                ix = ids[(dist[ids] <= 2) & (z["part"][near[ids]] == base["part"][ids])]
                if len(ix) >= .8 * len(ids):
                    values = set(z["side"][near[ix]].tolist())
                    if len(values) == 1 and min(values) >= 0:
                        qualified_side[f"side-{group}"] = int(next(iter(values)))
        for n, (record, level) in enumerate(zip(card["records"], z["levels"], strict=True)):
            ident = f'{mode}:{record["id"]}'
            identity = sha256(geometry_hash.encode() + bytes(np.asarray(level, dtype=np.uint8))).hexdigest()
            sig = signature(z, level, matches, observed, cfg) | qualified_side | surface_predict(level,surface_match)
            signatures[ident] = sig
            actor_records.append(dict(id=ident, identity=identity, duplicate=identity in seen, mode=mode,
                                      record=record["id"], row=n, predictions=sig,
                                      source=record.get("kind", record.get("source")), eligible=record["eligible"]))
            seen.add(identity)
        hashes.append(dict(case=case, path=mode, sha256=card["sha256"]))
    # Also seal evaluator-conditioned signatures as a separate diagnostic channel.
    receipt(out / "signatures" / f"{case}.json",
            dict(candidates=actor_records, matched_observations=routes))

    ref, ref_hash = reference(root / V17, case)
    hashes.append(dict(case=case, path="V17 fixed reference", sha256=ref_hash))
    l = ref["part"] < 3
    base_i = fixed_index(base["xyz_mm"], ref)
    _, _, base_current, _, _, base_good = compare_fixed(
        base_i, fields(base["part"], repaired["levels"][0], base["side"]), ref)
    base_partition = partition_signature(base, base_i)
    baseline_masks = {V34: (base_good, base_i >= 0)}
    for tag in BASELINES:
        z, _ = read_map(folder / f"{tag}.npz")
        i = fixed_index(z["xyz_mm"], ref)
        baseline_masks[tag] = (compare_fixed(i, fields(z["part"], z["levels"][0], z["side"]), ref)[5], i >= 0)
    after = []
    score_lookup = {}
    for z, card in archives:
        mode = card["mode"]
        i = fixed_index(z["xyz_mm"], ref)
        group = partition_signature(z, i)
        for k, (record, level) in enumerate(zip(card["records"], z["levels"], strict=True)):
            ident = f'{mode}:{record["id"]}'
            observed_mask, _, predicted, _, _, good = compare_fixed(i, fields(z["part"], level, z["side"]), ref)
            prior_row = score["modes"][mode]["map_rows"][k] if mode != "Repair" else None
            if prior_row:
                if (prior_row["lumbar"], prior_row["full"]) != (int((good & l).sum()), int(good.sum())):
                    raise ValueError(("Published candidate score differs", case, ident))
                tags = dict(prior_row["preserve"])
                same_anchor = tags["E0-S1"]["anchor_ok"]
            else:
                e0 = score["modes"]["E0-S1"]["map_rows"][0]["preserve"]
                incumbent_anchor = repair_card["records"][0]["anchor"]
                same_anchor = record["anchor"] == incumbent_anchor
                tags = {}
                for tag in BASELINES:
                    _, old = read_map(folder / f"{tag}.npz")
                    old_anchor = old["records"][0]["anchor"]
                    g, s = baseline_masks[tag]
                    tags[tag] = dict(**scores_against(good, observed_mask, g, s, l),
                                     anchor_ok=record["anchor"] == old_anchor or same_anchor and e0[tag]["anchor_ok"],
                                     old_lumbar=int((l & g).sum()), old_full=int(g.sum()))
            tags[V34] = dict(**scores_against(good, observed_mask, base_good, base_i >= 0, l),
                            old_lumbar=int((base_good & l).sum()), old_full=int(base_good.sum()), anchor_ok=same_anchor)
            new = dict(id=record["id"], mode=mode, preserve=tags, lumbar=int((l & good).sum()), full=int(good.sum()))
            score_lookup[ident] = new
            after.append(dict(case=case, candidate=ident, **comparison(base_current, predicted, ref["part"],
                base_i, i, base_partition, group), gains=tags[V34]["lumbar"]["new"], damage=tags[V34]["lumbar"]["lost"]))
    score["modes"] = {m: {"map_rows": [v for v in score_lookup.values() if v["mode"] == m]}
                      for m in routes}
    side_outcomes = {}
    for g, _, label, _, _ in side:
        can_test = (base_i >= 0) & (base["membership"][np.maximum(0, base_i)] == g) & (ref["part"] < 2)
        yes = int((can_test & (ref["side"] == label)).sum())
        if can_test.sum() >= 3 and yes >= .8 * can_test.sum():
            side_outcomes[f"side-{g}"] = label
    return score, actor_records, score_lookup, after, observed, routes, side_outcomes, base, surfaces, surface_log


def compatibility(predictions, observations):
    return all(k not in predictions or predictions[k] == v for k, v in observations.items())


def audit(root, work, out, cfg, prior):
    out.mkdir(parents=True, exist_ok=True)
    lookup = sealed(work / "sonogym-v34/repair/actor_seal.json")["maps"]
    summaries, disagreements, sig_table, headroom, potential, hashes, scenes = [], [], [], [], [], [], []
    tier_scenes = defaultdict(list)
    surface_export=[]
    for case in sorted(lookup):
        scene, records, scores, changes, measured, matches, side, base, surfaces, surface_log = case_inventory(root, work, case, cfg, prior, out, hashes)
        scenes.append(scene)
        incumb = "Repair:emitted"
        unique = [r for r in records if not r["duplicate"]]
        disagreements.extend({**change, "duplicate":r["duplicate"], "source":str(r["source"])}
                             for change,r in zip(changes,records,strict=True) if not r["duplicate"])
        observed = {}
        for kind, label, points, lanes, _ in measured:
            votes = max((m[label][2] for m in matches.values() if label in m), default=0)
            if votes:
                observed[label] = (kind, votes, 5 if kind in ("absolute","actor_absolute") else 1)
            sig_table.append(dict(case=case, signature=label, evidence=kind, qualified_frames=len(points),
                independent_lanes=len(set(lanes)), associated_frames=votes, representations=sum(label in m for m in matches.values()),
                outcome="unavailable" if not votes else "evaluated"))
        for k, v in side.items():
            sig_table.append(dict(case=case,signature=k,evidence="side",qualified_frames=None,
                                  independent_lanes=None,associated_frames=None,representations=None,outcome="bilateral and checked"))
        surface_export.extend(surface_log)
        for r in surfaces:
            k=r["label"]
            supported=sum(k in m for m in matches.values())
            if supported:
                observed[k]=(r["kind"],r["frames"],5 if r["kind"]=="absolute" else 1)
            sig_table.append(dict(case=case,signature=k,evidence=r["kind"],qualified_frames=r["frames"],
                                  independent_lanes=r["lanes"],associated_frames=r["frames"] if supported else 0,
                                  representations=supported,outcome="paired observed surfaces" if supported else "unavailable"))
        def preferred(kind):
            pool=sorted(((k,n,v) for k,(t,n,v) in observed.items() if t==kind),key=lambda row:(-row[1],row[0]))
            best={}
            for k,n,v in pool:
                best.setdefault(k.split("-")[-1],(k,n,v))
            return list(best.values())
        absolute = {k:v for k,_,v in preferred("absolute")[:1]}
        relative = preferred("relative")
        current = {k:v for k,(t,n,v) in observed.items() if t=="actor_absolute"}
        # C1 V21 is the archived, lineage-eligible actor observation, kept separate
        # from clean evaluator information so wrong C1 predictions cannot constrain O4.
        one = {k:v for k,_,v in relative[:1]}
        multi = absolute | {k:v for k,_,v in relative[:(3-len(absolute))]}
        all_known = {k:v for k,(t,n,v) in observed.items() if t in ("absolute","relative")} | side
        head = scores[incumb]["lumbar"]
        best = max(r["lumbar"] for r in scores.values())
        b = [r for r in unique if scores[r["id"]]["lumbar"] == best]
        headroom.append(dict(case=case,cohort=scene["cohort"],denominator=scene["den"],incumbent=head,
                             E0_S1=scores["E0-S1:emitted"]["lumbar"],best=best,headroom=best-head,
                             inventoried=len(records),identities=len(unique),best_candidates=",".join(r["id"] for r in b)))
        for arm, claim in zip((*ARMS,"side_only"),(current,absolute,one,multi,all_known,side),strict=True):
            survivors = [r for r in unique if compatibility(r["predictions"],claim)]
            scores_here = [scores[r["id"]] for r in survivors]
            known_ids = {r["id"] for r in survivors}
            compatible_maps = {r["identity"] for r in survivors}
            restrictions = defaultdict(list)
            for r in records:
                if r["identity"] in compatible_maps or r["id"] == incumb:
                    restrictions[r["mode"]].append(scores[r["id"]])
            tier_scenes[arm].append({**scene,"modes":{m:{"map_rows": vals} for m,vals in restrictions.items()}})
            choice = survivors[0]["id"] if claim and len(survivors)==1 and all(k in survivors[0]["predictions"] for k in claim) else incumb
            sel = scores[choice]
            valid = safe(sel,V34,scene["den"],prior) and safe(sel,"E0-S1",scene["den"],prior)
            old = scores[incumb]
            # If a condition cannot identify a safe replacement, conservative output is the baseline.
            guarded = sel if valid else old
            eligible_max = max((s["lumbar"] for s in scores_here if safe(s,V34,scene["den"],prior)
                                and safe(s,"E0-S1",scene["den"],prior)),default=head)
            tested = sum(any(k in r["predictions"] for k in claim) for r in unique)
            low = min((r["lumbar"] for r in scores_here), default=head)
            high = max((r["lumbar"] for r in scores_here), default=head)
            summaries.append(dict(case=case, cohort=scene["cohort"], arm=arm, evidence=len(claim), tested_candidates=tested,
                 compatible=len(known_ids), eliminated=len(unique)-len(survivors), equivalent=len(known_ids)==1,
                 min_correct=low, max_correct=high, ambiguity_regret=high-low, case_safe_best=eligible_max,
                 confident_choice=choice, old_correct=head, guarded=guarded["lumbar"],
                 gained=guarded["preserve"][V34]["lumbar"]["new"],damaged=guarded["preserve"][V34]["lumbar"]["lost"],
                 E0_gained=guarded["preserve"]["E0-S1"]["lumbar"]["new"],
                 E0_damaged=guarded["preserve"]["E0-S1"]["lumbar"]["lost"], incumbent_compatible=incumb in known_ids))
        sac, lumbar = base["xyz_mm"][base["part"]==3], base["xyz_mm"][(base["part"]==2)&(base["membership"]>=0)]
        distance = float(cKDTree(sac).query(lumbar)[0].min()) if len(sac) and len(lumbar) else None
        potential.append(dict(case=case, arm="O5_prospective", possible_public_sacrum_SP_target=distance is not None and distance<=40,
                              observed_qualified_absolute=bool(absolute), observed_qualified_relative=len(relative),
                              sacrum_to_measured_SP_min_mm=distance,
                              mathematical_unallocated_headroom=best-head,
                              status="unmeasured observation effect"))
    if [sum(x[k] for x in scenes) for k in ("den","full_den")] != [28138,82788]:
        raise ValueError("Fixed reference denominators differ")
    limits = {}
    for tags in [(x,) for x in (*BASELINES,V34)]+[BASELINES]:
        result = preservation_oracle(scenes,tags,prior)
        limits["+".join(tags)] = {k:v for k,v in result.items() if k!="witness"}
    receipt(out/"preservation_capacity.json", limits)
    by_tier=[]
    for arm, restricted in tier_scenes.items():
        for tags in (("E0-S1",),(V34,),BASELINES):
            result=preservation_oracle(restricted,tags,prior)
            by_tier.append(dict(arm=arm,comparator="+".join(tags),
              **{k:result.get(k) for k in ("status","correct","dual_bound","case_without_eligible_candidate")}))
    from .pre_v36_run import csv_output
    csv_output(out/"PRESERVATION_BY_EVIDENCE.csv",by_tier)
    for name, rows in (("CANDIDATE_HEADROOM",headroom),("CANDIDATE_DISAGREEMENTS",disagreements),
                       ("EVIDENCE_SIGNATURES",sig_table),("EVIDENCE_CAPACITY",summaries),
                       ("PROSPECTIVE_OBSERVATION",potential),("A_INPUT_HASHES",hashes)):
        csv_output(out / f"{name}.csv", rows)
    if surface_export:
        csv_output(out/"SURFACE_WITNESSES.csv",surface_export)
    marginal = []
    for arm in (*ARMS,"side_only"):
        r = [x for x in summaries if x["arm"]==arm]
        marginal.append(dict(arm=arm, eligible=sum(x["evidence"]>0 for x in r),
                      anatomies_improved=sum(x["guarded"]>x["old_correct"] for x in r),
                      alternatives_eliminated=sum(x["eliminated"] for x in r),
                      recoverable=sum(x["gained"] for x in r), damage=sum(x["damaged"] for x in r),
                      supported_safe_best_delta=sum(max(0,x["case_safe_best"]-x["old_correct"])
                                                 for x in r if x["evidence"] and x["eliminated"]),
                      net_guaranteed_if_ambiguous=sum(max(0,x["min_correct"]-x["old_correct"])
                                                       for x in r if x["evidence"] and x["eliminated"]),
                      ambiguity_regret=sum(x["ambiguity_regret"] for x in r)))
    for row in marginal:
        o0 = marginal[0]
        row["net_increment_vs_O0"] = row["recoverable"]-row["damage"]-o0["recoverable"]+o0["damage"]
    csv_output(out/"MARGINAL_UTILITY.csv", marginal)
    gate = any(r["recoverable"]-r["damage"]>=cfg["screen_bins"] and
               r["anatomies_improved"]>=cfg["screen_anatomies"] for r in marginal if r["arm"]!="O0")
    receipt(out/"A_gate.json", dict(specific_missing_observation_validated=False, evidence_screen_passed=gate,
            acquisition="pending hypothesis review" if gate else "not_activated",
            incumbent=sum(x["incumbent"] for x in headroom), unrestricted=sum(x["best"] for x in headroom)))
