"""Construct measurement-linked hard semantic and multi-view fitting records."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v17_data import V3, measured
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v33_candidates import supervision_for
from .stage1_landmark_v33_nested import V17
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz


V10 = "stage1-model-b-v10-1-20261207"
V11 = "stage1-model-b-v11-1-20261207"


def assets(root, out):
    screening = sealed(root / V10 / "screening.json")
    prior = sealed(root / V10 / "partitions.json")
    confirmation = sealed(root / V11 / "confirmation_plan.json")
    original = sealed(root / V17 / "plan.json")
    protected = set(prior["reserved_metadata_only"])
    assert protected == set(confirmation["reserved_ids_metadata_only"])
    initial = set(confirmation["initial"])
    existing = {p.name for k in (V10, V11) for p in (root/k/"cases").iterdir() if p.is_dir()}
    result = []
    for row in screening["cases"]:
        sid, reasons = row["case_id"], row["reasons"]
        result.append({"case": sid, "protected_metadata_only": sid in protected,
                       "screen_compatible": not reasons, "screen_reason": "|".join(reasons),
                       "in_original_44": sid in original["cases"], "planned_earlier": sid in initial,
                       "existing_case_artifacts": sid in existing,
                       "unused_screened_candidate": not reasons and sid not in set(original["cases"]) | existing | initial | protected})
    write_csv(out / "asset_inventory.csv", result)
    receipt(out/"asset_decision.json", {
        "indexed_ct": len(result), "screen_compatible": screening["eligible"], "protected_metadata_only": len(protected),
        "unused_screened_candidates": sum(r["unused_screened_candidate"] for r in result),
        "additional_usable_held_cohort": False, "new_ct_prepared": 0,
        "phase1_benchmark_count": len(original["cases"]),
        "scope": "Pinned v2.0.1 subset. Protected case content was excluded.",
        "licensing_reference": "https://zenodo.org/records/10047263",
        "new_dataset_route": "Nested original D28; additional direct-pose observations are pilot-role only",
    })


def view_pairs(frame, axes, origin, angle_deg=20.):
    rays = np.unique(frame)
    for a,b in combinations(rays, 2):
        qa, qb = axes[a, :, 1], axes[b, :, 1]
        if abs(qa@qb) <= np.cos(np.deg2rad(angle_deg)) and np.linalg.norm(origin[a]-origin[b]) >= 5:
            return int(a), int(b)
    return None


def semantic_strata(xyz, probability, truth):
    order = np.argsort(-probability, axis=1, kind="stable")
    tp_sap = (order[:, :2] < 2).all(axis=1) & (abs(probability[:, 0]-probability[:, 1]) <= .18)
    part = truth["part"]
    texture = np.full(len(xyz), "", dtype="<U24")
    texture[(part >= 0) & (part < 2) & tp_sap] = "TP/SAP ambiguity"
    texture[(part >= 0) & (part < 3) & (probability[:, 3] >= .90)] = "lumbar called Sacrum"
    if np.any(part == 3) and np.any((part >= 0) & (part < 3)):
        near = cKDTree(xyz[(part >= 0) & (part < 3)]).query(xyz[part == 3])[0] <= 15.
        sac = np.flatnonzero(part == 3)[near]
        texture[sac[probability[sac, :3].sum(1) >= .08]] = "cranial Sacrum"
    return texture


def scene(root, out, nested, plan, source, sid, route):
    path = nested / route / "reconstruction/A2" / sid
    act = nested / route / "actors" / sid
    card = sealed(act / "actor.json")
    check(act/"maps.npz", card["maps"])
    p = npz(act/"maps.npz")
    raw, cloud, index = measured(path)
    np.testing.assert_array_equal(p["raw_to_fused"], index)
    q, trusted, support = supervision_for(root, sid, raw, cloud, index, source)
    strata = semantic_strata(p["xyz_mm"], p["probability"], q)
    prob = p["probability"]
    top = np.argsort(-prob, axis=1, kind="stable")[:, :2]
    suspected = ((top < 2).all(1) & (abs(prob[:, 0]-prob[:, 1]) <= .18)) | (prob[:, 3] >= .90)
    unknown = int((suspected & (q["part"] < 0)).sum())
    candidates = strata != ""
    choose = candidates & trusted
    rays = npz(root/V3/"supervision"/sid/"rays.npz")
    frame = np.searchsorted(rays["frame"], raw["frame"])
    np.testing.assert_array_equal(rays["frame"][frame], raw["frame"])
    distance = np.linalg.norm(raw["xyz_mm"]-p["xyz_mm"][index], axis=1)
    rms = np.sqrt(np.bincount(index, weights=distance**2, minlength=len(choose)) /
                  np.maximum(1, np.bincount(index, minlength=len(choose))))
    eligible = choose & (rms <= 1.2)
    v = np.flatnonzero(eligible)
    support_index, frame_group = np.unique(index, return_counts=True)
    sort = np.argsort(index, kind="stable")
    pos = np.r_[0, np.cumsum(frame_group)]
    group = dict(zip(support_index, zip(pos[:-1], pos[1:], strict=True), strict=True))
    multi, witness_a, witness_b = [], [], []
    for i in v:
        a,b = group[i]
        selected = frame[sort[a:b]]
        pair = view_pairs(selected, rays["basis"], rays["origin"])
        if pair:
            multi.append(int(i))
            witness_a.append(pair[0])
            witness_b.append(pair[1])
    v_multi = np.asarray(multi, dtype=int)
    direct_pose_support = np.zeros(len(v), bool)
    for acq in (out.parent/"acquisition", out.parent/"acquisition/learned_readout"):
        supplemental = acq/"evaluator_observations"/sid/"complementary.npz"
        if not supplemental.exists():
            continue
        artifact = acq/"actor_observations"/f"{sid}.npz"
        prove = sealed(artifact.with_suffix(".json"))
        if prove["role"] != "fit":
            raise ValueError("Pilot validation frames cannot enter the fitting data")
        check(artifact, prove["arrays"])
        data = npz(supplemental)
        xyz = npz(artifact)["complementary_xyz"][data["ray_index"]]
        if len(xyz) and len(v):
            d,j = cKDTree(xyz).query(p["xyz_mm"][v])
            owner = np.where(q["part"][v] == 3, 25, 32-q["owner"][v])
            direct_pose_support |= ((d <= 1.) & (data["part"][j] == q["part"][v])
                                    & (data["level"][j] == owner))
    inst = q["truth"]
    target = q["part"]
    near = sorted(cKDTree(p["xyz_mm"]).query_pairs(12))
    if not near:
        near = np.empty((0, 2), dtype=int)
    ii,jj = np.asarray(near).reshape(-1, 2).T
    verified = trusted[ii] & trusted[jj] & (inst[ii]>=0) & (inst[jj]>=0)
    positive = (verified & (inst[ii] == inst[jj]) &
                (np.linalg.norm(p["xyz_mm"][ii]-p["xyz_mm"][jj], axis=1) >= 6))
    negative = (verified & (target[ii] == target[jj]) & (inst[ii] != inst[jj])
                & (abs(q["owner"][ii]-q["owner"][jj]) == 1))
    arrays = emit(out/"training_records"/f"{sid}.npz", vertex=v, xyz=p["xyz_mm"][v],
                  part=target[v], instance=inst[v], stratum=strata[v],
                  frame=rays["frame"], basis=rays["basis"], origin=rays["origin"],
                  ray_vertex=index, ray_frame=raw["frame"], ray_row=raw["pixel_row"], ray_column=raw["pixel_col"],
                  supporting_frames=support[v], registration_rms_mm=rms[v], multi_view_vertex=v_multi,
                  direct_pose_confirmation=direct_pose_support,
                  view_a=np.asarray(witness_a, dtype=int), view_b=np.asarray(witness_b, dtype=int),
                  positive_pairs=np.column_stack((ii[positive], jj[positive])),
                  adjacent_negative_pairs=np.column_stack((ii[negative], jj[negative])))
    instances = len(np.unique(inst[v][inst[v] >= 0]))
    summary = {"case": sid, "route": route, "initial_hard": int(candidates.sum()),
               "unknown_ownership_in_potential_strata": unknown,
               "failed_provenance_or_boundary": int((candidates & ~trusted).sum()),
               "failed_registration": int((choose & ~eligible).sum()),
               "verified_hard_semantic": len(v), "verified_distinct_instances": instances,
               "genuinely_distinct_view_vertices": len(v_multi),
               "virtual_confirmed_hard_semantic": int(direct_pose_support.sum()),
               "positive_pairs": int(positive.sum()), "adjacent_negative_pairs": int(negative.sum()),
               "eligible_anatomy": len(v) >= 64 and instances >= 4}
    receipt(out/"training_records"/f"{sid}.json", {**summary, "arrays": arrays,
            "sealed_prediction": card["maps"], "source_label_and_ray_provenance": source["source_hashes"],
            "qualification": q["transfer_receipt"], "measurements": file_sha256(path/"actor.json"),
            "mask": "At least two qualified echo rays, no boundary/conflict, at most 1 mm to the owner surface, "
                    "at most 1.2 mm voxel RMS. Lane diversity is evaluated separately."})
    return summary


def run(root, out, nested, action):
    out.mkdir(parents=True, exist_ok=True)
    assets(root, out)
    if action == "assets":
        return
    plan = sealed(nested/"plan.json")
    src = sealed(root/V3/"dataset.json")
    rows = []
    for fold, route in plan["routes"].items():
        if fold == "outer":
            continue
        seal = sealed(nested/fold/"candidate_seal.json")
        for sid in route["targets"]:
            assert sid in plan["roles"]["fit"] and sid not in seal["fit"]
            rows.append(scene(root, out, nested, plan, src["cases"][sid], sid, fold))
            print("Materialized fitting supervision", rows[-1], flush=True)
    write_csv(out/"hard_examples.csv", rows)
    qualified = sum(x["eligible_anatomy"] for x in rows)
    receipt(out/"training_gate.json", {"anatomies": len(rows), "passing": qualified,
             "minimum_passing": 8, "min_points": 64, "min_instances": 4,
             "totals": {k: sum(row[k] for row in rows) for k in
                        ("verified_hard_semantic", "virtual_confirmed_hard_semantic", "genuinely_distinct_view_vertices",
                         "positive_pairs", "adjacent_negative_pairs")},
             "targeted_training_eligible": qualified >= 8})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("nested", type=Path)
    parser.add_argument("action", choices=("assets", "training"))
    args = parser.parse_args()
    run(args.root, args.out, args.nested, args.action)
