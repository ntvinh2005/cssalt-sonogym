"""Score conservative foreground filtering against the frozen target routing."""

import numpy as np

from .stage1_landmark_v9_evaluate import COHORTS, challenge_pairs
from .stage1_landmark_v92_evaluate import (
    CLASSES,
    OTHER,
    PARTS,
    SUBTYPES,
    assigned_contamination,
    divide,
    score_instances,
    semantic_metrics,
    structure_summary,
)


def routing_counts(original_route, retained_route, rejected, reference):
    return {
        "qualified_reference": int(reference.sum()),
        "original_eligible": int(np.sum(original_route & reference)),
        "retained_eligible": int(np.sum(retained_route & reference)),
        "newly_rejected": int(np.sum(rejected & reference)),
    }


def support_losses(references, baseline, actor):
    """Identify qualified structures that lose the correct-part routing needed for recovery."""
    output = {}
    for k, part in enumerate(PARTS):
        supported = lost_50_percent = lost_six_points = lost_support = 0
        losses = []
        for row in references:
            if row["part"] != k or not row["eligible"]:
                continue
            vertices = row["vertices"]
            original, retained = [
                int(np.sum(result["decoder_eligible"][vertices] & (result["semantic"][vertices] == k)))
                for result in (baseline, actor)
            ]
            if original < 6 or 2 * original < len(vertices):
                continue
            supported += 1
            below_50 = 2 * retained < len(vertices)
            below_six = retained < 6
            lost_50_percent += below_50
            lost_six_points += below_six
            lost_support += below_50 or below_six
            if below_50 or below_six:
                losses.append({
                    "identity": row["identity"], "reference_points": len(vertices),
                    "original_correct_routing": original, "retained_correct_routing": retained,
                    "below_50_percent": below_50, "below_six_points": below_six,
                })
        output[part] = {
            "originally_supported": supported, "lost_50_percent": lost_50_percent,
            "lost_six_points": lost_six_points, "lost_support": lost_support,
            "lost_identities": losses,
        }
    return output


def retention_metrics(scene, reference, actor, baseline):
    target = reference["expanded_target"]
    old = baseline["decoder_eligible"]
    new = actor["decoder_eligible"]
    original_part, retained_part = baseline["semantic"], actor["semantic"]
    displayed = actor.get("display_semantic", retained_part)
    vetoed = old & ~new
    qualified = target >= 0
    return retention_rates({
        "overall": {
            "measured": len(target),
            "original_eligible": int(old.sum()),
            "retained_eligible": int(new.sum()),
            "newly_rejected": int(vetoed.sum()),
            "newly_admitted": int(np.sum(new & ~old)),
            "retained_original_class": int(np.sum(old & new & (retained_part == original_part))),
            "rerouted_to_other_target_class": int(np.sum(old & new & (retained_part != original_part))),
            "qualified_vetoes": int(np.sum(vetoed & qualified)),
            "qualified_other_removed": int(np.sum(vetoed & (target == OTHER))),
            "qualified_other_original": int(np.sum(old & (target == OTHER))),
            "qualified_other_retained": int(np.sum(new & (target == OTHER))),
            "qualified_target_removed": int(np.sum(vetoed & qualified & (target < 3))),
            "qualified_correctly_routed_target_removed": int(np.sum(
                vetoed & qualified & (target < 3) & (original_part == target))),
            "unqualified_reference_removed": int(np.sum(vetoed & ~qualified)),
            "display_other": int(np.sum(displayed == OTHER)),
            "display_unknown": int(np.sum(displayed < 0)),
            "newly_rejected_display_other": int(np.sum(vetoed & (displayed == OTHER))),
            "newly_rejected_display_unknown": int(np.sum(vetoed & (displayed < 0))),
        },
        "per_class": {
            part: {
                **routing_counts(old & (original_part == k), new & (retained_part == k),
                                 vetoed & (original_part == k), target == k),
                "any_original_route": int(np.sum(old & (target == k))),
                "any_retained_route": int(np.sum(new & (target == k))),
                "removed_regardless_of_original_route": int(np.sum(vetoed & (target == k))),
                "qualified_other_original": int(np.sum(old & (original_part == k) & (target == OTHER))),
                "qualified_other_retained": int(np.sum(new & (retained_part == k) & (target == OTHER))),
                "qualified_other_removed": int(np.sum(vetoed & (original_part == k) & (target == OTHER))),
                "unqualified_reference_removed": int(np.sum(vetoed & (original_part == k) & ~qualified)),
            }
            for k, part in enumerate(PARTS)
        },
        "other_by_native_subtype": {
            name: routing_counts(old, new, vetoed, (target == OTHER) & (reference["native_subtype"] == code))
            for code, name in SUBTYPES.items()
        },
        "rejected_by_reference_class": {
            part: int(np.sum(vetoed & (target == k))) for k, part in enumerate(CLASSES)
        },
        "structure_support": support_losses(scene["references"], baseline, actor),
    })


def retention_rates(retention):
    overall = retention["overall"]
    original, retained = (overall[f"qualified_other_{mode}"] for mode in ("original", "retained"))
    overall["qualified_other_reduction"] = divide(original - retained, original)
    overall["qualified_veto_precision"] = divide(overall["qualified_other_removed"], overall["qualified_vetoes"])
    for row in retention["per_class"].values():
        original, retained = (row[f"{mode}_eligible"] for mode in ("original", "retained"))
        for key, count in (("original_routing_recall", original), ("retained_routing_recall", retained),
                           ("routing_recall_loss", original - retained)):
            row[key] = divide(count, row["qualified_reference"])
    return retention


def score_case(scene, reference, actor, baseline_actor):
    pairs = scene.get("challenge_pairs")
    if pairs is None:
        pairs = challenge_pairs(scene["xyz"], scene["references"])
    semantics = {
        mask: semantic_metrics(reference[mask], actor["semantic"], reference["native_subtype"],
                               actor["decoder_eligible"])
        for mask in ("common_target", "expanded_target")
    }
    for mask, report in semantics.items():
        known_route = (reference[mask] >= 0) & actor["decoder_eligible"]
        for k, part in enumerate(PARTS):
            report["classes"][part]["known_routed"] = int(np.sum(known_route & (actor["semantic"] == k)))
    retention = retention_metrics(scene, reference, actor, baseline_actor)
    semantics["assigned_contamination"] = assigned_contamination(actor, reference)
    semantics["removed_from_original_foreground"] = retention["overall"]["newly_rejected"]
    semantics["routed_from_other_target_class"] = retention["overall"]["rerouted_to_other_target_class"]
    return {
        "scores": score_instances(actor, actor["semantic"], scene["truth"], scene["references"], pairs),
        "semantic": semantics,
        "retention": retention,
    }


def sum_numbers(rows):
    """Sum integer counts, retaining rates for recomputation from their pooled denominators."""
    return {key: sum(row[key] for row in rows) for key, value in rows[0].items() if type(value) is int}


def pool_retention(sessions, arm):
    rows = [case["retention"][arm] for case in sessions.values()]
    output = {
        "overall": sum_numbers([row["overall"] for row in rows]),
        "rejected_by_reference_class": sum_numbers([row["rejected_by_reference_class"] for row in rows]),
    }
    for section in ("per_class", "other_by_native_subtype", "structure_support"):
        output[section] = {
            name: sum_numbers([row[section][name] for row in rows]) for name in rows[0][section]
        }
    for part in PARTS:
        output["structure_support"][part]["lost_identities"] = [
            {"session": sid, **loss}
            for sid, case in sessions.items()
            for loss in case["retention"][arm]["structure_support"][part]["lost_identities"]
        ]
    return retention_rates(output)


def semantic_summary(cases, arm):
    sessions = [case["semantic"][arm] for case in cases.values()]
    output = {}
    for mask in ("common_target", "expanded_target"):
        rows = [row[mask] for row in sessions]
        matrix = np.sum([row["matrix_rows_reference_columns_prediction"] for row in rows], axis=0)
        classes, subtype = {}, {}
        known_routed = 0
        for k, name in enumerate(CLASSES):
            tp, reference, predicted = int(matrix[k, k]), int(matrix[k].sum()), int(matrix[:, k].sum())
            item = {
                "reference": reference, "predicted_on_reference": predicted,
                "precision": divide(tp, predicted), "recall": divide(tp, reference),
                "f1": divide(2 * tp, reference + predicted), "iou": divide(tp, reference + predicted - tp),
            }
            if k < 3:
                hits = sum(row["classes"][name]["decoder_correct_points"] for row in rows)
                item["decoder_correct_points"] = hits
                eligible = sum(row["classes"][name]["known_routed"] for row in rows)
                known_routed += eligible
                item["decoder_recall"] = divide(hits, reference)
                item["decoder_precision"] = divide(hits, eligible)
            classes[name] = item
        for name in SUBTYPES.values():
            item = sum_numbers([row["other_by_native_subtype"][name] for row in rows])
            item["other_recall"] = divide(item["predicted_other"], item["reference"])
            subtype[name] = item
        counts = sum_numbers(rows)
        terms = [value["f1"] for value in classes.values() if value["reference"]]
        output[mask] = {
            **counts, "matrix_rows_reference_columns_prediction": matrix, "classes": classes,
            "macro_f1": float(np.mean(terms)) if terms else None, "macro_classes_with_reference": len(terms),
            "other_by_native_subtype": subtype,
            "accepted_coverage": divide(counts["accepted_measured"], counts["measured"]),
            "decoder_target_coverage": divide(counts["decoder_target_accepted"], counts["target_reference"]),
            "decoder_target_class_recall": divide(counts["decoder_target_correct"], counts["target_reference"]),
            "decoder_target_class_precision": divide(counts["decoder_target_correct"], known_routed),
            "decoder_true_foreground_precision": divide(counts["decoder_target_accepted"], known_routed),
        }
    output["assigned_contamination"] = {
        part: sum_numbers([row["assigned_contamination"][part] for row in sessions]) for part in PARTS
    }
    return output


def summarize(sessions, arms):
    """Pool fixed instance and semantic denominators across available sessions."""
    arms = tuple(arms)
    # V9.2 calls the same immutable R2-61 + D1-M1 baseline S0 and checks its recovery counts.
    aliases = {arm: ("S0" if arm == "G0" else arm) for arm in arms}
    legacy = {
        sid: {"scores": {aliases[arm]: case["scores"][arm] for arm in arms}}
        for sid, case in sessions.items()
    }
    structures = structure_summary(legacy, aliases.values())
    cohorts, retention, semantic = {}, {}, {}
    for cohort, structural in structures.items():
        subset = {sid: sessions[sid] for sid in sorted(COHORTS[cohort] & sessions.keys())}
        cohorts[cohort] = {arm: structural[aliases[arm]] for arm in arms}
        retention[cohort] = {arm: pool_retention(subset, arm) for arm in arms}
        semantic[cohort] = {arm: semantic_summary(subset, arm) for arm in arms}
    return {"cohorts": cohorts, "retention": retention, "semantic": semantic}


def write_tradeoff_plot(development, candidates, selected, path):
    """Draw the threshold grid and matched recovery changes on development cohorts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(max(10.5, 1.1 * len(candidates)), 7.1), layout="constrained")
    arms = tuple(candidates)
    labels = ["No filter" if candidates[arm] is None else f"{arm}\n{candidates[arm]:.2f}" for arm in arms]
    x = np.arange(len(arms))
    for column, cohort in enumerate(("fitting", "calibration")):
        retain = development["retention"][cohort]
        scores = development["cohorts"][cohort]
        top, bottom = axes[:, column]
        top.plot(x, [100 * retain[a]["overall"]["qualified_other_reduction"] for a in arms],
                 "o-", label="Qualified Other removed", color="#286a65")
        for part, color in zip(PARTS, ("#d16a31", "#754e98", "#4477aa")):
            top.plot(x, [100 * retain[a]["per_class"][part]["routing_recall_loss"] for a in arms],
                     "o--", label=f"{part} routing recall loss", color=color)
        top.axhline(20, linewidth=0.8, color="#286a65", alpha=0.5)
        top.axhline(5, linewidth=0.8, color="#4f4f50", alpha=0.6)
        top.set_title(cohort.capitalize())
        top.set_ylabel("Relative removal or recall loss (%)")
        for metric, label, color in (("matched_50", "Strict recovery", "#286a65"),
                                      ("matched_75", "Recovery at 75% coverage", "#4477aa"),
                                      ("fragmented", "SP fragmentation", "#754e98")):
            parts = ("SP",) if metric == "fragmented" else PARTS
            base = sum(scores["G0"][p][metric] for p in parts)
            bottom.plot(x, [sum(scores[a][p][metric] for p in parts) - base for a in arms],
                        "o-", label=label, color=color)
        bottom.set_ylabel("Change from G0 (structures)")
        bottom.axhline(0, linewidth=0.8, color="#4f4f50", alpha=0.6)
        for axis in (top, bottom):
            axis.set_xticks(x, labels, fontsize=8)
            axis.grid(axis="y", alpha=0.18)
            if selected in arms:
                axis.axvspan(arms.index(selected) - 0.18, arms.index(selected) + 0.18, color="#d3dae3", alpha=0.45)
            if column == 0:
                axis.legend(fontsize=8, loc="best")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def write_binary_plot(training, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (loss, precision, calibration) = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    for cost, evidence in training["evidence"].items():
        label = f"Target cost {cost}"
        line, = loss.plot(evidence["fit_objective"], label=label)
        color = line.get_color()
        for fold in evidence["folds"]:
            loss.plot(fold["objective"], color=color, alpha=.4, linestyle="--")
        for name, linestyle in (("calibration", "-"), ("fitting_oof_raw", ":")):
            stats = evidence[name]["eligible"]
            points = np.asarray(stats["precision_recall"])
            description = f"{cost} · {'s1365' if name == 'calibration' else 'fitting OOF, raw'}"
            precision.plot(points[:, 2], points[:, 1], linestyle=linestyle, color=color, label=description)
        bins = evidence["calibration"]["eligible"]["reliability"]
        calibration.plot([row["mean_score"] for row in bins], [row["other_frequency"] for row in bins],
                         "o-", color=color, label=label)
    loss.set(xlabel="L-BFGS-B iteration", ylabel="Penalized binary objective")
    precision.set(xlabel="Other recall", ylabel="Other precision")
    calibration.plot([0, 1], [0, 1], ":", color="0.5")
    calibration.set(xlabel="Mean Other score", ylabel="Observed Other frequency")
    for panel in (loss, precision, calibration):
        panel.grid(alpha=.2)
        panel.legend(fontsize=8)
    fig.savefig(path, dpi=170)
    plt.close(fig)
