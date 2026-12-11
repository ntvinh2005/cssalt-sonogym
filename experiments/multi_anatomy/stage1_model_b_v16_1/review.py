"""Summarize V16.1 and export the offline measured anatomy review."""

import argparse
import json
from collections import Counter
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import json_value, receipt
from workflows.multi_anatomy.stage1_landmark_v92_evaluate import npz
from workflows.multi_anatomy.stage1_landmark_v131_evaluate import paired_interval
from workflows.multi_anatomy.stage1_landmark_v151 import STAGES
from workflows.multi_anatomy.stage1_landmark_v160 import V155
from workflows.multi_anatomy.stage1_landmark_v161 import REVIEW, V144, V145, V150, V160
from workflows.multi_anatomy.stage1_landmark_v161_surface import bin_keys, occupied
from workflows.multi_anatomy.stage1_transition_v155 import source_case
from experiments.multi_anatomy.stage1_model_b_v15_5.review import table

HERE = Path("experiments/multi_anatomy/stage1_model_b_v16_1")
REPORTS = Path("docs/research")
COHORTS = ("D28", "calibration", "retrospective")
ARMS = ("E0", "E1", "E2", "E3")


def load(out, branch):
    return {sid: (stage, row) for stage in STAGES
            for sid, row in sealed(out/f"{branch}_evaluator"/f"{stage}.json").items()}


def as_js(path, name, data):
    content = json.dumps(json_value(data), separators=(",", ":"), allow_nan=False)
    path.write_text("window."+name+"="+content+";\n")


def scalar_fields(obj):
    return {k: v for k, v in obj.items() if isinstance(v, (int, float, str, bool)) or v is None}


def export_tables(root, out, graphs, geom):
    graph_rows, descriptor_rows, integration_rows, cluster_rows, losses, lanes, pairs, scales = ([] for _ in range(8))
    gates = []
    bootstrap = {}
    per_anatomy = []
    plan = sealed(out/"protocol.json")
    for sid, (_, a) in graphs.items():
        b = geom[sid][1]
        lead = {"anatomy": sid, "cohort": a["cohort"], "qualified": a["qualified"], "a1": a["a1"], "union": a["union"], "perfect": a["perfect"]}
        per_anatomy.append({**lead, "archived_expanded_search": b["archive_s2"], "strict_matches": b["strict"],
                            "strict_eligible": b["eligible_instances"],
                            **{f"{arm}_{source}": a["options"][arm]["oracle"][source]["correct"]
                               for arm in ARMS for source in ("ideal","sacrum")},
                            **{f"{d}_correct": x["result"]["domains"]["target_semantic"]["correct"]
                               for d,x in b["geometry"].items()},
                            **{key: sum(z.get(key) or 0 for name,z in b["spatial_loss"].items() if name!="Sacrum")
                               for key in ("full_bins","visible_bins","model_a_visible_bins","model_b_visible_bins","g0_visible_bins")}})
        for arm, x in a["options"].items():
            graph_rows.append({**lead, "arm": arm, **scalar_fields(x["connectivity"]),
                               **{f"{source}_{k}": v for source, info in x["oracle"].items() for k,v in info.items()}})
        for d, x in b["geometry"].items():
            domain = x["result"]["domains"]["target_semantic"]
            descriptor_rows.append({**lead, "arm": d, **scalar_fields(x), **domain,
                                    "L5_first_correct": x["result"]["L5_first_correct"],
                                    "strict": x["result"]["numbered_50"], "coverage_75": x["result"]["numbered_75"],
                                    "track_changes": sum(x["tracks"][i] != b["geometry"]["D0"]["tracks"][i] for i in x["tracks"]),
                                    "shift": x["result"]["target_shift"]["shift"],
                                    **{f"relative_{k}": v for k,v in x["relative_audit"].items()}})
        for k, cases in b["integrated"].items():
            for tag, x in cases.items():
                integration_rows.append({**lead, "arm": k, "edges_source": tag, **scalar_fields(x["connectivity"]),
                                         **{f"{source}_{k}": v for source, info in x["oracle"].items() for k,v in info.items()}})
        for c in b["clusters"].values():
            g = c["geometry"]
            stages = b["spatial_loss"].get(c["association"], {}).get("stages", {})
            cluster_rows.append({**lead, **scalar_fields(c), "lane_count": len(c["lanes"]),
                                 "position_error_mm": g["position_error_mm"] if g else None,
                                 "spatial_coverage": g["spatial_coverage"] if g else None,
                                 "occupancy_iou": g["occupancy_iou"] if g else None,
                                 "orientation_error_deg": g["orientation_error_deg"] if g else None,
                                 **{f"center_error_{level}_mm": np.linalg.norm(np.asarray(c["center"])-stages[level])
                                    if level in stages else None for level in ("visible","full")},
                                 **{f"{axis}_{key}": (g[key][i] if g else None)
                                    for i, axis in enumerate(("longitudinal", "lateral", "posterior"))
                                    for key in ("displacement", "extent_ratio", "equal_bin_displacement")}})
        for name, z in b["spatial_loss"].items():
            d = z["stages"]
            losses.append({**lead, "instance": name, **scalar_fields(z),
                         "incorrect_part_points": z["measured"]-z["semantic"],
                         "no_cluster_points": z["semantic"]-z["clustered"] if z["clustered"] is not None else None,
                         **{f"{after}_minus_{before}_mm": np.linalg.norm(np.asarray(d[after])-d[before])
                            if after in d and before in d else None for before,after in
                            (("full","visible"),("visible","measured"),("measured","semantic"),("semantic","clustered"))},
                         **{f"{axis}_{stage}_bias_mm": d[stage][i]-d["full"][i] if stage in d and "full" in d else None
                            for stage in ("visible", "measured", "semantic", "clustered")
                            for i,axis in enumerate(("longitudinal", "lateral", "posterior"))}})
            for lane, row in z.get("lanes", {}).items():
                lanes.append({**lead, "instance": name, "lane": lane, **scalar_fields(row),
                              "visible_faces": z["first_hit_faces"], "full_faces": z["full_surface_faces"],
                              "lane_center_x": row["center"][0], "lane_center_y": row["center"][1],
                              "lane_center_z": row["center"][2]})
        rel = b["relations"]
        pairs.append({**lead, **scalar_fields(rel), **{f"{k}_pairs": len(rel[k]) for k in ("same", "adjacent")},
                      **{f"{k}_displacement_error_mm": np.median(rel[k]) if rel[k] else None for k in ("same","adjacent")}})
        for f, x in b["scale"].items():
            matched = x["matched"]
            scales.append({**lead, "factor": f, **scalar_fields(x), **scalar_fields(x["connectivity"]),
                           "matched": len(matched), "median_iou": np.median([m["iou"] for m in matched]) if matched else None,
                           "median_center_change_mm": np.median([m["center_error_mm"] for m in matched]) if matched else None})
    for file, rows in (("graph", graph_rows), ("descriptor", descriptor_rows), ("integrated", integration_rows),
                       ("clusters", cluster_rows), ("information_loss", losses), ("lanes", lanes),
                       ("relations", pairs), ("bandwidth", scales), ("per_anatomy", per_anatomy)):
        if rows:
            table(out/f"{file}.csv", rows)
    for cohort in COHORTS:
        sub = {sid: a for sid, (_, a) in graphs.items() if a["cohort"] == cohort}
        for arm in ARMS:
            for source in ("sacrum", "c1", "ideal"):
                target = {sid: {**a["options"][arm]["oracle"][source], "qualified": a["qualified"]} for sid,a in sub.items()}
                gain = sum(a["additional_union"] for a in target.values())
                benefited = sum(a["additional_union"] > 0 for a in target.values())
                gates.append({"cohort": cohort, "arm": arm, "anchor": source, "qualified": sum(a["qualified"] for a in target.values()),
                              "correct": sum(a["correct"] for a in target.values()), "assigned": sum(a["assigned"] for a in target.values()),
                              "additional_union": gain,"improved_anatomies": benefited,"union": sum(a["union"] for a in sub.values()),
                              "perfect": sum(a["perfect"] for a in sub.values()),
                              "reaches_prospective_ceiling_threshold": cohort == "D28" and gain>=plan["prospective_ceiling_points"]
                               and benefited>=plan["prospective_min_anatomies"]})
                original = {sid: {**a["options"]["E0"]["oracle"][source], "qualified": a["qualified"]} for sid,a in sub.items()}
                bootstrap[f"{cohort}/{arm}/{source}"] = paired_interval(target, original, "correct", "qualified",
                    draws=plan["bootstrap_replicates"], seed=plan["bootstrap_seed"])
        original = {sid: geom[sid][1]["geometry"]["D0"]["result"]["domains"]["target_semantic"] for sid in sub}
        for d in ("D1","D2","D3","D4"):
            measures = {sid: geom[sid][1]["geometry"][d]["result"]["domains"]["target_semantic"] for sid in sub}
            bootstrap[f"{cohort}/{d}/D0"] = paired_interval(measures, original, "correct", "qualified",
                    draws=plan["bootstrap_replicates"], seed=plan["bootstrap_seed"])
    table(out/"cohort_graph.csv", gates)
    strict_pair = {}
    for cohort in COHORTS:
        paired = {}
        for sid, (_, r) in geom.items():
            if r["cohort"] != cohort:
                continue
            pairs = [v for v in r["clusters"].values() if v["strict"]]
            errors = [[v["geometry"]["position_error_mm"] for v in pairs
                       if bool(v["correctly_numbered_instance_points"]) == correct] for correct in (False, True)]
            if all(errors):
                paired[sid] = float(np.median(errors[0])-np.median(errors[1]))
        values = np.array(list(paired.values()))
        if len(values):
            rng = np.random.default_rng(plan["bootstrap_seed"])
            draws = rng.choice(values, (plan["bootstrap_replicates"],len(values)), replace=True).mean(1)
            strict_pair[cohort] = {"paired_anatomies": paired, "mean_difference_mm": values.mean(),
                                    "bootstrap_95_interval_mm": np.quantile(draws,[.025,.975])}
    receipt(out/"strict_geometry_association.json", strict_pair)
    receipt(out/"paired_bootstrap.json", bootstrap)

    obs = sealed(root/V144/"replay_inventory.json")
    coverage = {sid: {"files": r["files"], "public": r["public"],
                      "audit": {k: card[k] for k in ("valid_stations","attempted_stations","counts","orientation_angle_deg","path_sha256")}}
                for sid,r in obs.items()
                for card in [sealed(root/V150/"observability"/sid/"inventory.json")]}
    receipt(out/"scan_archive.json", coverage)
    return graph_rows, descriptor_rows, cluster_rows, losses, lanes


def local_support(root, out, geom):
    rows = []
    for sid, (_, g) in geom.items():
        file = out/"geometry_maps_evaluator"/f"{sid}.npz"
        meta = sealed(file.with_suffix(".json"))
        data = npz(file)
        by_name = {name: data["full"][data["full_id"] == i] for i,name in enumerate(meta["surface_ids"])}
        for i,name in enumerate(meta["surface_ids"]):
            near = None
            if "_TP_" in name or "_SAP_" in name:
                partner = name.replace("_TP_", "_SAP_") if "_TP_" in name else name.replace("_SAP_", "_TP_")
                if partner in by_name and len(by_name[partner]):
                    near = cKDTree(by_name[partner])
            elif name.endswith("_SP"):
                near = "whole spinous process"
            if near is None:
                continue
            include = lambda points: points if isinstance(near, str) else points[near.query(points)[0] <= 5.]
            full = include(by_name[name])
            visible = include(data["visible"][data["visible_id"] == i])
            u, v = bin_keys(full,3.), bin_keys(visible,3.)
            if not u:
                continue
            reconstructed = data["xyz_mm"][data["truth"] == meta["measured_ids"].index(name)] if name in meta["measured_ids"] else np.empty((0,3))
            r = bin_keys(include(reconstructed),3.)
            rows.append({"anatomy":sid, "cohort":g["cohort"], "instance":name,
                         "region":"SP reference" if isinstance(near,str) else "within 5 mm of adjacent same-level part surface",
                         "full_bins":len(u), "first_hit_bins":len(v),
                         "measured_bins":len(r), "measured_and_first_hit_bins":len(v & r)})
    if rows:
        table(out/"local_reference_support.csv", rows)


def matched_tables(out, geom):
    folder = out/"matched_evaluator"
    if not all((folder/f"{stage}.sha256").is_file() for stage in STAGES):
        return
    rows = []
    for stage in STAGES:
        for sid, row in sealed(folder/f"{stage}.json").items():
            arm = geom[sid][1]["geometry"]["D4"]
            rows.append({"anatomy": sid, "cohort": geom[sid][1]["cohort"],
                         "frozen_correct": arm["result"]["domains"]["target_semantic"]["correct"],
                         "frozen_completed_ceiling": arm["completed_ceiling"],
                         "matched_completed_ceiling": row["completed_ceiling"],
                          **row["result"]["domains"]["target_semantic"], **scalar_fields(row)})
    table(out/"matched_descriptor.csv", rows)


def archive_replays(root, out, geom):
    records = []
    for sid in ("s0703","s1123","s1372","s1233","s1391","s1267","s1373"):
        folder = root/V145/"cases"/sid
        seal = sealed(folder/"actor"/"freeze.json")
        results = sealed(folder/"evaluation.json")
        check(folder/"actor"/"freeze.json", results["actor_freeze_sha256"])
        full = npz(out/"geometry_maps_evaluator"/f"{sid}.npz")
        case = geom[sid][1]
        cards = {}
        for arm in ("D0","D1","D2","D3"):
            path = folder/"actor"/f"{arm}.json"
            if arm not in seal["snapshot_hashes"]:
                continue
            check(path, seal["snapshot_hashes"][arm])
            card = sealed(path)
            check(path.with_suffix(".npz"), card["sha256"])
            data = npz(path.with_suffix(".npz"))
            # Compare the same reference ownership on mapped archive voxels.
            idx = data["archive_voxel"]
            q = full["qualified"][idx] & (full["truth"][idx] >= 0)
            by_identity = {}
            for identity in np.unique(full["truth"][idx[q]]):
                include = q & (full["truth"][idx] == identity)
                source = full["truth"] == identity
                first = bin_keys(data["xyz_mm"][include], 3.)
                second = bin_keys(full["xyz_mm"][source], 3.)
                by_identity[int(identity)] = [len(first & second), len(second),
                    np.linalg.norm(np.median(data["xyz_mm"][include], axis=0)-np.median(full["xyz_mm"][source], axis=0))]
            cards[arm] = {"attempted": len(card["stations"]), "valid": len(card["valid_stations"]),
                          "covered_bins": sum(v[0] for v in by_identity.values()),
                          "full_measured_bins_all_instances": sum(len(bin_keys(full["xyz_mm"][full["truth"]==i], 3.))
                                for i in np.unique(full["truth"][full["truth"]>=0])),
                          "median_center_error": float(np.median([v[2] for v in by_identity.values()])) if by_identity else None}
        for relation, c in results["comparisons"].items():
            before, after = relation.split("_to_")
            actor = seal["transitions"][relation]
            first, second = cards.get(before, {}), cards.get(after, {})
            records.append({"anatomy": sid, "cohort": case["cohort"], "change": relation,
                            **{f"before_{k}": v for k,v in first.items()}, **{f"after_{k}": v for k,v in second.items()},
                            **scalar_fields(actor["geometry"]), **scalar_fields(actor["semantic"]),
                            **{f"cluster_{k}": v for k,v in scalar_fields(actor["clusters_and_groups"]).items()},
                            "anchor_change_mm": actor["anchor_change_mm"],
                            "qualified_raw_before": c["raw"]["before"]["qualified"],
                            "correct_before": c["raw"]["before"]["correct"], "correct_after": c["raw"]["after"]["correct"],
                            "damaged": c["raw"]["damaged"], "gained": c["raw"]["gained"]})
    table(out/"archived_replays.csv", records)


def viewer(out, graphs, geom):
    folder = out/"review"/"viewer"
    cases = folder/"cases"
    cases.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(HERE/"viewer.html", folder/"index.html")
    shutil.copyfile(HERE/"viewer.js", folder/"viewer.js")
    as_js(folder/"catalog.js", "SONO_CASES", [{"id": s, "cohort": row["cohort"]} for s, (_,row) in sorted(geom.items())])
    sign = np.array([-1,1,1])
    for sid, (stage, case) in geom.items():
        path = out/"geometry_maps_evaluator"/f"{sid}.npz"
        metadata = sealed(path.with_suffix(".json"))
        check(path, metadata["sha256"])
        source = npz(path)
        graph_dir = out/"graph_actor"/stage
        lock = sealed(graph_dir/"seal.json")
        graph = source_case(graph_dir, sid, lock)
        xyz = source["xyz_mm"]
        pts = source["membership"]
        if len(pts) != len(source["vertex_index"]) or len(np.unique(source["vertex_index"])) != len(pts):
            raise ValueError("Viewer inputs lost measured vertex alignment")
        edges = {arm: graph["graphs"][arm] for arm in ("E0","E1","E2")}
        degrees = {arm: Counter(i for edge in items for i in edge) for arm,items in edges.items()}
        actor = {"id": sid, "cohort": case["cohort"], "xyz": xyz.ravel(), "center": (xyz.min(0)+xyz.max(0))/2,
                 "span": float(np.ptp(xyz,axis=0).max()), "vertex": source["vertex_index"], "membership": pts,
                 "semantic": source["semantic"], "level": source["A1"], "edges": edges, "clusters": []}
        cluster_view = {}
        agrees = np.full(len(pts), -1, np.int8)
        for cip, row in case["clusters"].items():
            cid = int(cip)
            actor["clusters"].append({**{k: row[k] for k in ("id","part","level","side","point_count")},
                                      "world": np.asarray(row["center"])*sign,
                                      "degree": [v[cid] for v in degrees.values()]})
            name = row["association"]
            key = metadata["measured_ids"].index(name) if name else -1
            g = row["geometry"]
            if g:
                g = {**g, "reference_world": np.asarray(g["reference_center"])*sign,
                     "world_extent": np.sort(np.asarray(g["extent"])*sign, axis=0),
                     "reference_world_extent": np.sort(np.asarray(g["reference_extent"])*sign, axis=0)}
            cluster_view[cid] = {**row,"geometry": g, "reference_index": key}
            if name:
                ix = (pts==cid) & (source["truth"]>=0)
                agrees[ix] = source["truth"][ix]==key
        c = graphs[sid][1]["options"]["E2"]["components"]
        group_id = {}
        labels = {method: {} for method in ("sacrum", "ideal")}
        for component, info in enumerate(c):
            for cid, rel in info["relative"]:
                group_id[cid] = component*5+rel
                for name in labels:
                    t = info[f"{name}_start"]
                    if t is not None:
                        labels[name][cid] = rel+t
        overlays = {"groups": [group_id.get(i,-1) for i in pts],
                    **{f"E2_{name}": [m.get(i,0) for i in pts] for name,m in labels.items()},
                    **{d:source[d] for d in ("D1","D2","D3","D4")}}
        ref = {"id":sid, "xyz_alignment": metadata["sha256"], "maps":overlays, "truth":source["truth"],
               "agreement": agrees, "clusters":cluster_view}
        for k in ("full","visible"):
            ref[k] = occupied(source[k],3.).ravel()
        as_js(cases/f"{sid}-actor.js", "SONO_ACTOR", actor)
        as_js(cases/f"{sid}-evaluator.js", "SONO_EVALUATOR", ref)


def figures(out, graphs, geom, rows):
    g, d, c, losses, lanes = rows
    path = out/"review"/"figures"
    path.mkdir(parents=True, exist_ok=True)
    series = []
    for sid, (_, row) in sorted(graphs.items(), key=lambda v: (v[1][1]["cohort"], v[1][1]["a1"]/v[1][1]["qualified"])):
        v = geom[sid][1]
        series.append((sid,[row["a1"],row["union"],row["options"]["E2"]["oracle"]["sacrum"]["correct"],
                            row["options"]["E2"]["oracle"]["ideal"]["correct"],
                            *[v["geometry"][m]["result"]["domains"]["target_semantic"]["correct"] for m in ("D1","D2","D3","D4")],
                            row["perfect"]],row["qualified"]))
    fig, ax = plt.subplots(figsize=(11,13))
    a = np.array([np.array(v)/n for _,v,n in series])
    p=ax.imshow(a, vmin=0,vmax=1,cmap="viridis",aspect="auto")
    ax.set_xticks(np.arange(9),["A1\nActor", "Frozen\npool", "E2\nSacrum", "E2\nIdeal", "D1", "D2", "D3", "D4", "Perfect\ncluster"])
    ax.set_yticks(np.arange(len(series)),[r[0] for r in series], fontsize=8)
    ax.set_title("Qualified-point accuracy | A1 and evaluator-only comparisons")
    for (i,j), v in np.ndenumerate(a):
        ax.text(j,i,f"{100*v:.0f}",ha="center",va="center",fontsize=7,color="white" if v<.65 else "#192936")
    fig.colorbar(p,ax=ax,label="Qualified-point accuracy",shrink=.55)
    fig.tight_layout()
    fig.savefig(path/"all_44_accuracy.png",dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(1,2,figsize=(11,4))
    d28=[x for x in g if x["cohort"]=="D28"]
    for i, m in enumerate(ARMS):
        s=[x for x in d28 if x["arm"]==m]
        ax[0].bar(i,sum(x["same_level"] for x in s),color="#447c9a")
        ax[0].bar(i,sum(x["adjacent_level"]+x["distant_level"] for x in s),bottom=sum(x["same_level"] for x in s),color="#e39454")
        ax[1].bar(i-.17,sum(x["sacrum_correct"] for x in s)/34023,width=.33,color="#447c9a")
        ax[1].bar(i+.17,sum(x["ideal_correct"] for x in s)/34023,width=.33,color="#e39454")
    for a in ax:
        a.set_xticks(range(4),ARMS)
    ax[0].set_title("Qualified edges | same level and cross level")
    ax[1].set_title("Oracle accuracy | measured Sacrum and ideal")
    fig.tight_layout()
    fig.savefig(path/"graph_connectivity.png",dpi=160)
    plt.close(fig)

    strict = [r for r in c if r["strict"] and r["cohort"]=="D28"]
    fig, ax = plt.subplots(1,2,figsize=(11,4))
    p = [r for r in c if r["position_error_mm"] is not None and r["cohort"]=="D28"]
    ax[0].scatter([r["purity"] for r in p],[r["position_error_mm"] for r in p],marker=".",alpha=.45)
    shifted = [r for r in strict if r["position_error_mm"] >= 5.]
    ax[0].scatter([r["purity"] for r in shifted], [r["position_error_mm"] for r in shifted],
                  s=10, alpha=.45, color="#d16550", label="Strict matches with ≥5 mm error")
    ax[0].legend(fontsize=8)
    ax[0].set(xlabel="Qualified purity",ylabel="Median-position error (mm)")
    ax[1].scatter([r["spatial_coverage"] for r in strict],
                  [r["correctly_numbered_instance_points"]/max(1, r["qualified_points"]) for r in strict],marker=".",alpha=.45)
    ax[1].set(xlabel="Measured reference bin coverage",ylabel="Correct instance points / qualified cluster points")
    fig.tight_layout()
    fig.savefig(path/"cluster_geometry.png",dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11,6))
    ordered = sorted(geom,key=lambda s:(geom[s][1]["cohort"],s))
    sums = {s:[sum((r.get(k) or 0) for r in losses if r["anatomy"]==s and r["instance"]!="Sacrum")
               for k in ("full_bins","visible_bins","model_a_visible_bins","model_b_visible_bins","g0_visible_bins")] for s in ordered}
    aa = np.array([np.array(sums[s])/max(sums[s][0],1) for s in ordered]).T
    ax.imshow(aa,cmap="magma",aspect="auto",vmin=0,vmax=1)
    ax.set_xticks(range(len(ordered)),ordered,rotation=90,fontsize=7)
    ax.set_yticks(range(5), ["Complete", "First-hit", "Model A", "Model B", "G0"])
    ax.set_title("Occupied reference bins | fraction of complete geometry")
    fig.tight_layout()
    fig.savefig(path/"information_loss.png",dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(1,2,figsize=(12,4.5))
    crew = [r for r in lanes if r["anatomy"] in REVIEW]
    for s in sorted({r["anatomy"] for r in crew}):
        counts = Counter()
        for r in crew:
            if r["anatomy"]==s:
                counts[int(r["lane"])] += r["unique_faces"]
        ax[0].plot(sorted(counts),[counts[k] for k in sorted(counts)],marker=".",label=s)
    ax[0].set(xlabel="Raster lane", ylabel="Uniquely visible reference faces")
    ax[0].legend(ncols=2,fontsize=7)
    cohort = {m:sum(r["correct"] for r in d if r["arm"] == m and r["cohort"]=="D28") for m in ("D0","D1","D2","D3","D4")}
    ax[1].bar(cohort.keys(),cohort.values(),color=["#447c9a"]+["#e39454"]*4)
    ax[1].set(ylabel="Correct qualified D28 points",title="Archived A1 and descriptor oracles")
    fig.tight_layout()
    fig.savefig(path/"lanes_and_descriptors.png",dpi=160)
    plt.close(fig)


def package(out):
    sources = [*out.glob("*.csv"), *out.glob("*.log"), *out.glob("*.json"), *out.glob("*.sha256")]
    sources += [p for p in (out/"review").rglob("*") if p.is_file()]
    for branch in ("graph_actor","graph_evaluator","geometry_evaluator","geometry_maps_evaluator","graph_maps_evaluator","matched_evaluator","matched_fitting_evaluator"):
        sources += [p for p in (out/branch).rglob("*") if p.is_file()]
    archive = out/"MODEL_B_V16_1_REVIEW.zip"
    files = [(p,p.relative_to(out)) for p in sources if p.is_file() and not p.name.endswith(".zip.sha256")]
    files += [(HERE/"START_HERE.md",Path("START_HERE.md"))]
    repro = list(HERE.glob("*"))+list(Path("workflows/multi_anatomy").glob("stage1_landmark_v161*.py"))
    repro += list(REPORTS.glob("PHASE1_MODEL_B_V16_1*"))+list(Path("tests").glob("test_stage1_landmark_v161*.py"))
    repro += [Path("hpg/jobs/stage1_model_b_v16_1.sbatch"),
              Path("workflows/multi_anatomy/stage1_landmark_v134b_rules.py"), Path("docs/notation.md")]
    files += [(p,Path("reproduction")/p) for p in repro if p.is_file() and p.name!="START_HERE.md"]
    with ZipFile(archive,"w",ZIP_DEFLATED) as z:
        z.writestr("SHA256SUMS","".join(f"{file_sha256(p)}  {name.as_posix()}\n" for p,name in files))
        for p,name in files:
            z.write(p,name)
    (out/"MODEL_B_V16_1_REVIEW.zip.sha256").write_text(f"{file_sha256(archive)}  {archive.name}\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("action",choices=("review","package"))
    a=parser.parse_args()
    if a.action=="review":
        graph, geom = (load(a.out,k) for k in ("graph","geometry"))
        if len(graph)!=44 or set(graph)!=set(geom):
            raise ValueError("Review requires the original 44 exposed anatomies")
        rows=export_tables(a.root,a.out,graph,geom)
        local_support(a.root,a.out,geom)
        matched_tables(a.out,geom)
        archive_replays(a.root,a.out,geom)
        viewer(a.out,graph,geom)
        figures(a.out,graph,geom,rows)
    else:
        package(a.out)


if __name__=="__main__":
    main()
