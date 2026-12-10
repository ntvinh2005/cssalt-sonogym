"""Summarize the sealed oracle and render measured cluster maps."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib.pyplot as plt
import numpy as np

from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v131_evaluate import paired_interval
from workflows.multi_anatomy.stage1_landmark_v142 import frozen_actor, labels_of
from workflows.multi_anatomy.stage1_landmark_v151 import EXPECTED, STAGES, load_stage
from workflows.multi_anatomy.stage1_landmark_v160 import B1, CASES, V155, correct
from workflows.multi_anatomy.stage1_landmark_v160_graph import integrate_offsets, oracle_relations
from workflows.multi_anatomy.stage1_transition_v155 import hypotheses, source_case

HERE = Path("experiments/multi_anatomy/stage1_model_b_v16_0")
COLORS = ["#d3d8dd", "#377eb8", "#984ea3", "#4daf4a", "#ff7f00", "#e41a1c"]


def table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def alignment_metrics(labels, relations, relative, weights):
    covered, exact = 0, 0
    for (i, j), delta in relations.items():
        if i in labels and j in labels:
            covered += 1
            exact += int(labels[j]-labels[i] == delta)
    aligned = 0
    for component in relative:
        votes = Counter()
        for cid, slot in component:
            if cid in labels:
                votes[labels[cid]-slot] += weights[cid]
        aligned += max(votes.values(), default=0)
    return covered, exact, aligned


def diagnosis(root, out):
    records = {}
    for stage in STAGES:
        oracle = sealed(out/"oracle_evaluator"/f"{stage}.json")
        graph = out/"graph"/stage
        graph_seal = sealed(graph/"seal.json")
        check(out/"protocol.json", graph_seal["protocol"])
        union = root/V155/"anonymous"/stage
        union_seal = sealed(union/"seal.json")
        check(root/V155/"protocol.json", union_seal["protocol_sha256"])
        originals = sealed(root/V155/"evaluation"/f"{stage}.json")
        _, base, _, _, _, _, release, freeze = load_stage(root, stage)
        for sid, row in oracle.items():
            original = originals[sid]
            actor = frozen_actor(release, freeze, sid)
            labels = labels_of(actor["arms"]["B0"]["numbering"])
            refs = sealed(base/"graph"/sid/"evaluation.json")["fitting"]
            owners = {int(i): j for i, j in refs["owners"]["J-Long"].items()}
            weights = {i: refs["counts"]["J-Long"][str(i)][j] for i, j in owners.items()}
            edges = source_case(graph, sid, graph_seal)["edges"]
            relations = oracle_relations(edges, owners)
            relative = integrate_offsets(relations)
            if (len(owners), len(relations), sum(len(c) for c in relative)) != (
                    row["qualified_nodes"], row["qualified_edges"], row["nodes"]-row["unresolved"]):
                raise ValueError(f"{sid}: archived ownership qualification differs from original evaluator")
            candidate_data = source_case(union, sid, union_seal)
            pool = hypotheses(candidate_data["candidates"])
            b1_indices = {i for name in B1 for i in candidate_data["source_indices"][name]}
            union_best = max(range(len(pool)), key=lambda i: original["candidate_utility"][i], default=None)
            b1_best = max(sorted(b1_indices), key=lambda i: original["candidate_utility"][i], default=None)
            control_labels = pool[b1_best]["completed"] if b1_best is not None else {}
            best_labels = pool[union_best]["completed"] if union_best is not None else {}
            if correct(original["original"]) != row["original"] or original["best_union"] != row["union"]:
                raise ValueError(f"{sid}: fixed-inventory reproduction disagrees")
            if max((original["candidate_utility"][i] for i in b1_indices), default=0) != row["expanded_control"]:
                raise ValueError(f"{sid}: expanded-control ceiling changed")
            if sum(weights[i] for component in relative for i, _ in component) != row["ideal"]:
                raise ValueError(f"{sid}: component-translation point count changed")
            metrics = {arm: alignment_metrics(m, relations, relative, weights) for arm, m in
                       (("A1", labels), ("B1_ceiling", control_labels), ("union_ceiling", best_labels))}
            components = [len({slot for _, slot in c}) for c in relative]
            fit = original["original"]["score"]
            domain = fit["domains"]["target_semantic"]
            records[sid] = {
                "anatomy": sid, "cohort": "D28" if stage.startswith("fold-") else stage, "stage": stage,
                **{k: v for k, v in row.items() if k not in ("components_evaluator", "signed_support")},
                "oracle_additional": max(0, row["ideal"]-row["union"]),
                "a1_assigned": domain["assigned"], "a1_part_level": domain["part_level_correct"],
                "a1_l5": int(fit["L5_first_correct"]),
                "a1_shift": int(bool(fit["target_shift"]["shift"])),
                "a1_strict": fit["numbered_50"], "a1_75": fit["numbered_75"],
                "eligible_structures": fit["eligible_instances"],
                "r2_preserved": original["original"]["transitions"]["R2"]["preserved"],
                "r2_gained": original["original"]["transitions"]["R2"]["gained"],
                "r2_damaged": original["original"]["transitions"]["R2"]["damaged"],
                "expanded_control_emitted": original["archive_s2_correct"],
                "oracle_single_level_components": components.count(1),
                "oracle_multilevel_components": sum(c > 1 for c in components),
                **{f"delta_{i-4}": v for i, v in enumerate(row["signed_support"])},
                **{f"{arm}_{metric}": value for arm, m in metrics.items()
                   for metric, value in zip(("edges_covered", "edges_exact", "translated_points"), m, strict=True)},
            }
    if len(records) != 44:
        raise ValueError("Incomplete exposed cohort")
    return records


def summarize(out, records):
    frozen = sealed(out/"protocol.json")
    held = sealed(out/"detector_reproduction.json")["cases"]
    table(out/"per_anatomy.csv", list(records.values()))
    totals = []
    bootstrap = {}
    additive = ("original", "qualified", "a1_assigned", "a1_part_level", "a1_l5", "a1_shift", "a1_strict", "a1_75",
                "eligible_structures", "a1_pool", "expanded_control", "expanded_control_emitted", "union", "ideal",
                "oracle_additional", "measured", "c1", "perfect", "nodes", "edges", "qualified_nodes", "qualified_edges",
                "unresolved", "oracle_single_level_components", "oracle_multilevel_components",
                "A1_edges_covered", "A1_edges_exact", "A1_translated_points", "B1_ceiling_edges_exact",
                "B1_ceiling_translated_points", "union_ceiling_edges_exact", "union_ceiling_translated_points",
                "r2_preserved", "r2_gained", "r2_damaged")
    for cohort in (*EXPECTED, "C1-held"):
        group = {s: r for s, r in records.items() if r["cohort"] == cohort or (cohort == "C1-held" and s in held)}
        data = {key: sum(r[key] for r in group.values()) for key in additive}
        if cohort in EXPECTED and tuple(data[k] for k in ("original", "qualified", "a1_pool", "perfect")) != EXPECTED[cohort]:
            raise ValueError(f"{cohort}: archived benchmark differs")
        rates = np.array([r["original"]/r["qualified"] for r in group.values()])
        oracle_plus = {s: {**r, "correct": max(r["ideal"], r["union"])} for s, r in group.items()}
        baseline = {s: {**r, "correct": r["union"]} for s, r in group.items()}
        bootstrap[cohort] = paired_interval(oracle_plus, baseline, "correct", "qualified",
                                          draws=frozen["bootstrap_replicates"], seed=frozen["bootstrap_seed"])
        totals.append({"cohort": cohort, "anatomies": len(group), **data,
                       "a1_macro": rates.mean(), "a1_median": np.median(rates), "a1_worst": rates.min(),
                       "c1_available": sum(r["c1_available"] for r in group.values()),
                       "replayed_C1_U3": sum(correct(held[s]) for s in group) if cohort == "C1-held" else ""})
    table(out/"cohort_metrics.csv", totals)
    receipt(out/"paired_bootstrap.json", bootstrap)


def plots(out, records):
    figures = out/"review"/"figures"
    figures.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records.values(), key=lambda r: (r["stage"], r["original"]/r["qualified"]))
    columns = ("original", "expanded_control_emitted", "union", "measured", "ideal", "perfect")
    values = np.asarray([[r[key]/r["qualified"] for key in columns] for r in ordered])
    fig, ax = plt.subplots(figsize=(9, 13))
    picture = ax.imshow(values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_title("V16.0 | Measured maps and diagnostic ceilings", pad=16)
    ax.set_xticks(range(len(columns)), ["A1\nMeasured", "B1\nMeasured", "Frozen pool\nOracle",
                  "Relative oracle\nMeasured Sacrum", "Relative oracle\nIdeal anchor", "Perfect\nClusters"])
    ax.set_yticks(range(len(ordered)), [r["anatomy"] for r in ordered], fontsize=8)
    for i, j in np.ndindex(values.shape):
        ax.text(j, i, f"{100*values[i, j]:.0f}", va="center", ha="center", fontsize=7,
                color="white" if values[i, j] < .65 else "#1c2930")
    fig.colorbar(picture, ax=ax, label="Qualified-point accuracy", shrink=.58)
    fig.tight_layout()
    fig.savefig(figures/"all_44.png", dpi=165)
    plt.close(fig)

    for sid in sorted(CASES):
        path = out/"oracle_maps_evaluator"/f"{sid}.npz"
        r = records[sid]
        with np.load(path, allow_pickle=False) as data:
            xyz = data["xyz_mm"]
            names = ("A1", "measured", "ideal")
            fig = plt.figure(figsize=(13, 4.8))
            for k, (name, title) in enumerate(zip(names, ("A1 measured", "Relative oracle · Sacrum", "Relative oracle · ideal"), strict=True)):
                ax = fig.add_subplot(1, 3, k+1, projection="3d")
                levels = data[name]
                for level, color in enumerate(COLORS):
                    points = xyz[levels == level]
                    ax.scatter(*points.T, color=color, s=1.3, alpha=.9 if level else .24, depthshade=False)
                ax.set_box_aspect(np.maximum(np.ptp(xyz, axis=0), 1.))
                ax.view_init(elev=18, azim=52)
                ax.set_title(title)
                ax.set_axis_off()
            fig.suptitle(f"{sid} | Original measured coordinates and memberships")
            fig.legend([plt.Line2D([], [], color=c, marker="o", linestyle="") for c in COLORS],
                       ["Unassigned", "L1", "L2", "L3", "L4", "L5"], ncol=6, loc="lower center")
            fig.savefig(figures/f"{sid}_maps.png", dpi=155)
            plt.close(fig)

        oracle = sealed(out/"oracle_evaluator"/f'{r["stage"]}.json')[sid]
        folder = out/"graph"/r["stage"]
        graph = source_case(folder, sid, sealed(folder/"seal.json"))
        nodes = {row["id"]: row for row in graph["nodes"]}
        fig, ax = plt.subplots(figsize=(10, 5.7))
        pos = {i: (v["median"][0], v["median"][1]) for i, v in nodes.items()}
        for i, j in graph["edges"]:
            ax.plot(*zip(pos[i], pos[j]), color="#a8aeb4", alpha=.22, linewidth=.75)
        for p, component in enumerate(oracle["components_evaluator"]):
            group = dict(component["relative"])
            points = np.array([pos[i] for i in group])
            ax.scatter(*points.T, s=70, label=f"Component {p+1}", zorder=2)
            for i, slot in group.items():
                ax.annotate(f"{i} · {slot}", pos[i], xytext=(3, 3), textcoords="offset points", fontsize=7)
        ax.set(xlabel="Measured longitudinal coordinate (mm)", ylabel="Measured lateral coordinate (mm)",
               title=f"{sid} | Oracle-constrained components on the actor-defined graph")
        if oracle["components_evaluator"]:
            ax.legend(loc="best")
        fig.tight_layout()
        fig.savefig(figures/f"{sid}_graph.png", dpi=155)
        plt.close(fig)


def provenance(root, out):
    sources = {}
    for stage in STAGES:
        _, _, path, old, _, _, release, _ = load_stage(root, stage)
        for p in (path/"S2/configuration.json", old/"freeze.json", release/"actor_freeze.json",
                  root/V155/"anonymous"/stage/"seal.json", root/V155/"evaluation"/f"{stage}.json"):
            sources[str(p.relative_to(root))] = file_sha256(p)
    for release, filenames in (("stage1-model-b-v15-5-20261210", ("protocol.json",)),
                               ("stage1-model-b-v15-2-20261209",
                                ("policy.json", "inference_freeze.json", "integration_freeze.json", "evaluator.json"))):
        for name in filenames:
            p = root/release/name
            sources[str(p.relative_to(root))] = file_sha256(p)
    receipt(out/"provenance.json", {"root": str(root), "sources": sources})


def package(root, out):
    provenance(root, out)
    files = [out/"protocol.json", out/"oracle_gate.json", out/"detector_reproduction.json",
             out/"cohort_metrics.csv", out/"per_anatomy.csv", out/"paired_bootstrap.json",
             out/"regression.txt", out/"provenance.json"]
    files += sorted(p for folder in ("graph", "oracle_evaluator", "oracle_maps_evaluator", "review")
                    for p in (out/folder).rglob("*") if p.is_file())
    files += [*sorted(out.glob("oracle-*.log")), *sorted(out.glob("review-*.log"))]
    files += [p.with_suffix(".sha256") for p in files if p.suffix == ".json"
              and p.with_suffix(".sha256").exists() and p.with_suffix(".sha256") not in files]
    files += [HERE/"protocol.json", HERE/"review.py",
              Path("hpg/jobs/stage1_model_b_v16_0.sbatch"),
              Path("docs/research/PHASE1_MODEL_B_V16_0_REPORT.md"),
              Path("tests/test_stage1_landmark_v160.py")]
    files += sorted(Path("workflows/multi_anatomy").glob("stage1_landmark_v160*.py"))
    names = [(p, p.relative_to(out) if p.is_absolute() else Path("reproduction")/p) for p in files]
    names.append((HERE/"START_HERE.md", Path("START_HERE.md")))
    inventory = "".join(f"{file_sha256(p)}  {name.as_posix()}\n" for p, name in names)
    archive = out/"MODEL_B_V16_0_REVIEW.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as bundle:
        bundle.writestr("SHA256SUMS", inventory)
        for p, name in names:
            bundle.write(p, name)
    (out/"MODEL_B_V16_0_REVIEW.zip.sha256").write_text(f"{file_sha256(archive)}  {archive.name}\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("action", choices=("review", "package"))
    a = cli.parse_args()
    if a.action == "review":
        records = diagnosis(a.root, a.out)
        summarize(a.out, records)
        plots(a.out, records)
    else:
        package(a.root, a.out)


if __name__ == "__main__":
    main()
