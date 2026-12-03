"""Review plots and subject-level comparisons for the frozen failure analysis."""

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from workflows.mbb_adaptive_cortical.tracker import echo_fields
from workflows.mbb_direct_sonographic.prepare import read_json, write_json
from workflows.mbb_target_verification.live import THRESHOLD

MODELS = ("M1", "S2_3")
COLORS = {"M1": "#31568c", "S2_3": "#aa4d28"}
POSITIVE = (2, 3)


def save(figure, output, name):
    figure.savefig(output / (name + ".png"), dpi=180, bbox_inches="tight")
    plt.close(figure)


def quantiles(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    return {"n": len(values), "median": float(np.median(values)) if len(values) else None,
            "p10": float(np.quantile(values, .1)) if len(values) else None,
            "p90": float(np.quantile(values, .9)) if len(values) else None}


def subject_diagnostics(output, rows, records, per_frame, geometry):
    rules = read_json(Path("experiments/unity_two_stage_transfer/mbb_direct_sonographic_v2.json"))
    candidates = [rules]
    while candidates:
        node = candidates.pop()
        if "minimum_relative_echo" in node:
            break
        candidates.extend(v for v in node.values() if isinstance(v, dict))
    else:
        node = {}
    if not node:
        # The diagnostic uses only the smooth echo fields. Qualification still comes from the sealed mask.
        node = {k: 0. for k in ("minimum_relative_echo", "minimum_proximal_contrast", "minimum_distal_contrast")}
    measurements = {}
    for r in rows:
        record = records[r["frame_sha256"]]
        if not record["echo"].any():
            continue
        us = record["images"]
        depth, intensity, prox, dist, _ = echo_fields(us, node)
        pixels = record["echo"][depth]
        lo, hi = np.quantile(us, [.05, .95])
        measurements[r["frame_sha256"]] = {
            "relative_intensity": float(np.median(intensity[pixels])) if pixels.any() else None,
            "proximal_contrast": float(np.median(prox[pixels])) if pixels.any() else None,
            "distal_contrast": float(np.median(dist[pixels])) if pixels.any() else None,
            "bmode_p95_minus_p05": float(hi - lo),
        }
    out = {}
    for arm in MODELS:
        for case in ("s1082", "s1365"):
            part = [r for r in per_frame if r["arm"] == arm and r["subject"] == case and r["kind"] in POSITIVE]
            extras = list(next(iter(measurements.values())))
            breakdown = {}
            for dimension, make_key in (
                ("visibility", lambda r: r["visibility"]),
                ("family", lambda r: r["plane_family"]),
                ("depth", lambda r: "up_to_60mm" if r["target_depth_mm"] <= 60 else "over_60mm"),
            ):
                keys = sorted(set(map(make_key, part)))
                breakdown[dimension] = {}
                for key in keys:
                    subset = [r for r in part if make_key(r) == key]
                    breakdown[dimension][key] = {
                        "n": len(subset), "top1_within_2mm": sum(r["core_mm"] <= 2 for r in subset),
                        "operating_within_2mm": sum(r["core_mm"] <= 2 and r["accepted"] for r in subset),
                        "top10_within_2mm": sum(r["first_correct_rank"] is not None
                                                and r["first_correct_rank"] <= 10 for r in subset),
                        "top1_score": quantiles([r["confidence"] for r in subset]),
                        "target_score": quantiles([r["max_score_on_qualified_echo"] for r in subset]),
                    }
            out[f"{arm}/{case}"] = {"n": len(part), "strata": breakdown,
                "taxonomy": dict(Counter(r["taxonomy"] for r in part)),
                "no_candidate_within_2mm_top10": sum(r["first_correct_rank"] is None
                                                     or r["first_correct_rank"] > 10 for r in part),
                "pose_groups": len({r["pose_group"] for r in part}),
                **{k: quantiles([r[k] for r in part]) for k in (
                    "target_depth_mm", "posterior_tissue_path_proxy_mm", "echo_pixels", "confidence",
                    "max_score_on_qualified_echo", "core_mm", "echo_mm")},
                **{k: quantiles([measurements[r["image_sha256"]][k] for r in part]) for k in extras},
            }
    by_hash = {arm: {r["image_sha256"]: r for r in per_frame if r["arm"] == arm and r["kind"] in POSITIVE}
               for arm in MODELS}
    transitions = []
    joint = Counter()
    for sha, old in by_hash["M1"].items():
        new = by_hash["S2_3"][sha]
        a, b = [v["accepted"] and v["core_mm"] <= 2 for v in (old, new)]
        category = "both_correct" if a and b else "improved" if b else "regressed" if a else "both_unsuccessful"
        joint[(old["subject"], category)] += 1
        transitions.append({"image_sha256": sha, "subject": old["subject"], "transition": category,
                            "M1": old["taxonomy"], "S2_3": new["taxonomy"],
                            "M1_core_mm": old["core_mm"], "S2_3_core_mm": new["core_mm"]})
    write_json(output / "subject_failure_analysis.json", {
        "interpretation_limit": "Development-only and subject-confounded. The posterior tissue metric is a ray-path proxy.",
        "by_model_and_subject": out,
        "transitions": {f"{case}/{result}": n for (case, result), n in sorted(joint.items())},
        "per_positive_transition": transitions,
    })


def review(output, rows, records, per_frame, sweeps, topk, confusion, candidates, maps, best_s1):
    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    for arm in ("M1", best_s1, "S2_3"):
        curve = sweeps[arm]["extent_filtered_curve"]
        axes[0].step([x["recall"] for x in sweeps[arm]["raw_pr_curve"]],
                     [x["precision"] for x in sweeps[arm]["raw_pr_curve"]], where="post", label=arm)
        axes[1].step([x["fpr"] for x in curve], [x["recall"] for x in curve], where="post")
        axes[2].step([x["fpr"] for x in curve], [x["fraction_positive_within_2mm"] for x in curve],
                     where="post", label=arm)
        axes[2].step([x["fpr"] for x in curve], [x["fraction_positive_within_5mm"] for x in curve],
                     where="post", ls="--", alpha=.65)
        selected = sweeps[arm]["archived"]["extent_filtered"]
        axes[2].scatter(selected["fpr"], selected["fraction_positive_within_2mm"], marker="x", c="black")
    axes[0].set(xlabel="Detection recall", ylabel="Precision", title="Score-only precision–recall")
    axes[1].set(xlabel="False-positive rate", ylabel="Detection recall", title="Extent-filtered detection")
    axes[2].set(xlabel="False-positive rate", ylabel="Positive-case coverage",
                title="3D coverage ≤2 mm (solid), ≤5 mm (dashed)")
    axes[0].legend()
    for ax in axes[1:]:
        ax.set_xlim(-.01, .45)
    save(figure, output, "threshold_curves")

    figure, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, arm in zip(axes, ("M1", best_s1, "S2_3")):
        for key, style in (("none", "-"), ("remove_L4", "--"), ("visible_L5_only", ":")):
            values = topk[arm]["unrestricted/" + key]["pooled"]["k"]
            ax.plot([1, 3, 5, 10], [values[str(k)]["within_2mm"] for k in (1, 3, 5, 10)],
                    marker="o", ls=style, label=key.replace("_", " "))
        ax.set(title=arm, xlabel="Candidate rank limit", xticks=[1, 3, 5, 10])
    axes[0].set_ylabel("Positive images within 2 mm / 96")
    axes[-1].legend(fontsize=8)
    save(figure, output, "topk_and_oracle")

    figure, axes = plt.subplots(1, 2, figsize=(13, 4))
    groups = ["direct", "partial", "out_of_plane", "out_of_fov", "occluded", "uncertain"]
    for ax, arm in zip(axes, MODELS):
        records_ = confusion[arm]["all"]
        kinds = sorted({r["category"] for r in records_})
        base = np.zeros(len(groups))
        for c in kinds:
            heights = [sum(r["n"] for r in records_ if r["group"] == g and r["category"] == c) for g in groups]
            ax.bar(groups, heights, bottom=base, label=c.replace("_", " "))
            base += heights
        ax.set(ylabel="Frames", title=arm + " top-1 first visible interface")
        ax.tick_params(axis="x", rotation=25)
    axes[-1].legend(bbox_to_anchor=(1.01, 1), fontsize=8)
    save(figure, output, "anatomical_confusion")

    figure, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    for ax, arm in zip(axes, MODELS):
        for case, style in (("s1082", "-"), ("s1365", "--")):
            part = [v for v in per_frame if v["arm"] == arm and v["subject"] == case and v["kind"] in POSITIVE]
            for k, color in (("confidence", "#ad4a25"), ("max_score_on_qualified_echo", "#2f6295")):
                x = np.sort([r[k] for r in part])
                ax.step(x, np.arange(1, len(x) + 1) / len(x), ls=style, color=color,
                        label=case + (" top-1" if k == "confidence" else " qualified target pixels"))
        ax.axvline(sweeps[arm]["archived"]["extent_filtered"]["threshold"], color="black", alpha=.5)
        ax.set(xlabel="Heatmap score", ylabel="Fraction of positives", title=arm)
    axes[1].legend(fontsize=7, loc="lower right")
    save(figure, output, "patient_confidence")

    grouped = {arm: {v["image_sha256"]: v for v in per_frame if v["arm"] == arm} for arm in MODELS}
    examples = {}
    checks = {
        "Confidence only": lambda o, n: n["taxonomy"] == "confidence_only",
        "Correct lower rank": lambda o, n: n["taxonomy"] == "correct_lower_rank_in_top10",
        "L4 confusion": lambda o, n: n["first_interface"] == "L4" and n["accepted"],
        "Wrong L5 subregion": lambda o, n: n["first_interface"] == "L5_wrong_or_unsupported_subregion",
        "No target among top 10": lambda o, n: n["first_correct_rank"] is None or n["first_correct_rank"] > 10,
        "Improvement": lambda o, n: n["accepted"] and n["core_mm"] <= 2 and not (o["accepted"] and o["core_mm"] <= 2),
        "Regression": lambda o, n: o["accepted"] and o["core_mm"] <= 2 and not (n["accepted"] and n["core_mm"] <= 2),
    }
    for name, selector in checks.items():
        ids = [i for i, r in enumerate(rows) if grouped["M1"][r["frame_sha256"]]["kind"] in POSITIVE
               and selector(*(grouped[arm][r["frame_sha256"]] for arm in MODELS))]
        examples[name] = ids[0] if ids else None
    for case in ("s1082", "s1365"):
        ids = [i for i, r in enumerate(rows) if r["anatomy"] == case
               and grouped["M1"][r["frame_sha256"]]["kind"] == 2]
        if ids:
            examples[case + " direct echo"] = ids[0]
    write_json(output / "example_selection.json", {k: rows[i]["frame_sha256"] if i is not None else None
                                                    for k, i in examples.items()})
    present = [(k, i) for k, i in examples.items() if i is not None]
    figure, axes = plt.subplots(len(present), 3, figsize=(10, 2.6 * len(present)), squeeze=False)
    for (category, i), (raw, *pred_axes) in zip(present, axes):
        r = rows[i]
        record = records[r["frame_sha256"]]
        raw.imshow(record["images"], cmap="gray")
        raw.contour(record["echo"], [.5], colors=["#51ff90"], linewidths=1.0)
        if record["l4"].any():
            rr, cc = np.where(record["l4"])
            raw.scatter(cc, rr, color="#ff8572", s=2)
        raw.contour(record["valid"], [.5], colors=["#53baff"], linewidths=.6)
        raw.set_title(f"{category}, {r['anatomy']}\nGreen target echo, red L4, blue valid mask", fontsize=8)
        raw.plot([12, 32], [187, 187], c="white")
        raw.text(12, 184, "10 mm", c="white", size=7)
        for ax, arm in zip(pred_axes, MODELS):
            ax.imshow(record["images"], cmap="gray")
            ax.imshow(maps[arm][i], cmap="inferno", alpha=.65, vmin=0, vmax=1)
            ax.contour(record["echo"], [.5], colors=["#51ff90"], linewidths=.7)
            for rank, c in enumerate(candidates[arm][i][:10], 1):
                row, col = c["row_col"]
                ax.text(col, row, str(rank), color="white", fontsize=6, ha="center", va="center")
            top = candidates[arm][i][0]
            ax.set_title(f"{arm}: confidence {top['confidence']:.3f}, core distance {top['core_mm']:.1f} mm",
                         fontsize=8)
        for ax in [raw, *pred_axes]:
            ax.axis("off")
    figure.tight_layout()
    save(figure, output, "bmode_and_heatmap_examples")
    subject_diagnostics(output, rows, records, per_frame, candidates)


def fit_figures(output):
    fitted = read_json(output / "training_fit_audit.json")["arms"]
    objective = read_json(output / "supervision_mask_audit.json")["arms"]
    held_out = read_json(output / "threshold_sweep.json")
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    arms = list(fitted)
    x = np.arange(len(arms))
    for idx, (key, label) in enumerate((("fit", "Fit"), ("calibration", "Calibration"),
                                        ("retention_prospective_39", "Archived s0010 prospective"))):
        vals = [fitted[a][key]["with_extent"]["fraction_positive_within_2mm"] for a in arms]
        axes[0].bar(x + .19 * (idx - 1.5), vals, width=.19, label=label)
    vals = [held_out[a]["same_metric_as_fit_2d"]["archived"]["extent_filtered"]["fraction_positive_within_2mm"]
            for a in arms]
    axes[0].bar(x + .19 * 1.5, vals, width=.19, label="Non-fitting development")
    axes[0].set(xticks=x, xticklabels=arms, ylabel="2D echo coverage within 2 mm", ylim=(0, 1.05))
    axes[0].legend(fontsize=8)
    for a in arms:
        history = fitted[a]["history"]
        axes[1].plot([h["epoch"] for h in history], [h["loss"] for h in history], label=a)
    axes[1].set(xlabel="Historical training epoch", ylabel="Masked heatmap BCE")
    axes[1].legend(fontsize=7)
    save(figure, output, "fitting_and_training_curves")
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    cases = list(objective["S2_3"]["by_patient"])
    for key, color in (("valid_positive_pixels", "#158849"), ("valid_background_pixels", "#1d529c"),
                       ("excluded_pixels", "#977040")):
        axes[0].plot(cases, [objective["S2_3"]["by_patient"][c][key] for c in cases],
                     marker="o", label=key.replace("_", " "), c=color)
    axes[0].set_yscale("log")
    axes[0].set(ylabel="Pixels in S2 fit inventory")
    axes[0].legend(fontsize=7)
    x = np.arange(len(cases))
    bottom = np.zeros(len(cases))
    for key, label in (("positive_loss_sum", "Positive BCE"), ("full_background_loss_sum_weighted", "Full background"),
                       ("hard_loss_sum_weighted", "Hard background")):
        vals = [objective["S2_3"]["by_patient"][c][key] for c in cases]
        axes[1].bar(x, vals, bottom=bottom, label=label)
        bottom += vals
    axes[1].set(xticks=x, xticklabels=cases, ylabel="Weighted loss sum over selected-epoch draw replay")
    axes[1].legend(fontsize=7)
    save(figure, output, "supervision_and_loss")
