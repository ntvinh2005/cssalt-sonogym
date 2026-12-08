"""Publish sealed V13.4-A anatomical maps and separate evaluator evidence."""

import argparse
from base64 import b64decode
from functools import partial
from html import escape
from pathlib import Path
from shutil import copyfile

import numpy as np

from run_stage1_confirmation import file_sha256

from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v9_evaluate import score_prediction
from .stage1_landmark_v9_review import PREFIX
from .stage1_landmark_v101_review import index
from .stage1_landmark_v13_data import ARMS, reference_data, scenes
from .stage1_landmark_v131_evaluate import _matched_levels, reference_domains
from .stage1_landmark_v131_review import ROLE_CASES, actor_views, render_case, template as base_template
from .stage1_landmark_v132_review import TRACKS, numerical_layers, positions_for_review
from .stage1_landmark_v133_diagnose import confusion
from .stage1_landmark_v133_review import (
    anchors_for_review, association_metadata, matrix_html, script, write_comparison,
)
from .stage1_multilane_review import encode


VERSION = "V13.4-A"
FAILURE_CASES = ("s0344", "s1372", "s1233", "s1395")
EXPORT_RULES = ("Anchor", "B0", "C4", "C4/best", "B1", "B2", "B3", "B4", "B5", "B5/best")
VARIANTS = ("ordinary", "longitudinal", "TP", "SAP", "SP", "TP-SAP", "no-ordinal", "ordinary-propagation")
REQUIRED_RULES = {*EXPORT_RULES, *(f"B5/{variant}" for variant in VARIANTS)}


def template():
    scripts = (f"stage1_landmark_v{version}_viewer.js" for version in (132, 133, "134a"))
    return base_template(VERSION, "\n".join(map(script, scripts)) + "\n")


def ordinal_metadata(pred, result, original_anchor, corrected_anchor, origin, locations, labels):
    view = association_metadata(pred, result, original_anchor, corrected_anchor, origin, locations, labels)
    view["ordinal"] = {}
    for name in TRACKS:
        track = result.get("tracks", {}).get(name, {})
        directions = {}
        for direction, key in (("forward", "hypotheses"), ("backward", "reverse_hypotheses")):
            directions[direction] = [{
                "positions": positions_for_review(h.get("positions", ()), locations),
                "score": h.get("score"),
                "missing_slots": h.get("missing_slots", ()),
                "transitions": h.get("transitions", ()),
                "duplicates": [edge["to"] for edge in h.get("transitions", ()) if edge.get("kind") == "duplicate"],
                "rejected": h.get("rejected", ()),
            } for h in track.get(key, ())[:8]]
        view["ordinal"][name] = {**directions, "rejected": track.get("rejected", ())}
    view["candidate_count"] = len(result.get("candidate_hypotheses", ()))
    return view


def oracle_mask(path, vertex_indices):
    with np.load(path, allow_pickle=False) as mask:
        np.testing.assert_array_equal(mask["vertex_index"], vertex_indices)
        qualified = mask["target_qualified"]
        correct = mask["oracle_correct_mask"]
        if (qualified.dtype != np.bool_ or correct.dtype != np.bool_
                or qualified.shape != vertex_indices.shape or correct.shape != vertex_indices.shape):
            raise ValueError(f"Oracle mask differs from measured geometry in {path}")
        if np.any(correct & ~qualified):
            raise ValueError(f"Oracle mask includes unqualified observations in {path}")
        np.testing.assert_array_equal(mask["oracle_correct_vertex_index"], vertex_indices[correct])
        return {"correct_mask": encode(correct, "u1"), "qualified_mask": encode(qualified, "u1"),
                "correct": int(correct.sum()), "qualified": int(qualified.sum())}


def panels_for_review(arm, method, views, include_best=True):
    baseline, new = [views[f"{arm}/{key}"] for key in ("B0", method)]
    panels = [
        {"title": f"{arm} original measured clusters", "labels": baseline["arrays"]["original"], "kind": "instances"},
        {"title": "V13.2 B4", "labels": baseline["labeling"]["bins"]["absolute"]},
        {"title": f"V13.4-A {method}", "labels": new["labeling"]["bins"]["absolute"]},
    ]
    if include_best:
        best_key = f"{method.split('/')[0]}/best"
        best = views[f"{arm}/{best_key}"]
        panels.append({"title": f"V13.4-A {best_key}", "labels": best["labeling"]["bins"]["absolute"]})
    return panels


def actor_comparison(out, sid, arm, method, shared, views):
    result = write_comparison(out, sid, shared, panels_for_review(arm, method, views),
        role="actor", description="Archived V13.2 and track-first numbering on identical measured vertices.",
        heading="Numbering comparison")
    return {f"actor_{name}": value for name, value in result.items()}


def comparison_matrices(actor, ref, views, arm, method):
    score = score_prediction(actor["membership"], actor["semantic"], ref["truth"], ref["references"])
    matched = _matched_levels(ref, score, .50)
    target = reference_domains(ref)["target_semantic"]
    matrices = {}
    for rule, prefix in (("B0", ""), (method, "candidate_")):
        view = views[f"{arm}/{rule}"]
        levels = np.frombuffer(b64decode(view["labeling"]["bins"]["absolute"]), dtype=np.uint8)
        clusters = {r["instance_id"]: r["numbering"]["level"] or 0 for r in view["regions"]}
        matrices[prefix+"target_points"] = confusion(ref["owner"][target], levels[target])
        matrices[prefix+"matched_instances"] = confusion(list(matched.values()), [clusters[i] for i in matched])
    return matrices


def evaluator_comparison(out, sid, arm, method, diagnostic, shared, views, offline, *, scene=None):
    baseline = views[f"{arm}/B0"]
    oracles = baseline["offline"]["oracle_levels"]
    panels = panels_for_review(arm, method, views, include_best=False) + [
        {"title": "Whole-case candidate-pool Oracle", "labels": oracles["Pool"]},
        {"title": "Perfect frozen-membership Oracle", "labels": oracles["Perfect"]},
        {"title": "Qualified reference levels", "labels": offline["owner"]},
    ]
    matrices = (comparison_matrices(scene[3][arm], reference_data(scene[-1]), views, arm, method)
                if scene is not None else diagnostic.get("confusion", {}))
    tables = "".join(matrix_html(title, matrix) for key, title in (
        ("target_points", "V13.2 qualified target points"),
        ("matched_instances", "V13.2 matched frozen instances"),
        ("candidate_target_points", f"V13.4-A {method} qualified target points"),
        ("candidate_matched_instances", f"V13.4-A {method} matched frozen instances"),
    ) if (matrix := matrices.get(key)) is not None)
    description = " ".join(filter(None, (
        diagnostic.get("archived_mechanism"), diagnostic.get("mechanism")
    ))) or "Per-anatomy numbering diagnostic."
    return write_comparison(out, sid, shared, panels, role="evaluator",
        description=description, tables=tables, heading="Numbering comparison")


def review_index(folder, rows, evaluator):
    index(folder, rows, evaluator, prefix=PREFIX, version=VERSION)
    path = folder/("index.html" if evaluator else "index_actor.html")
    page = path.read_text()
    key = "comparison_path" if evaluator else "actor_comparison_path"
    for sid, row in rows.items():
        if key not in row:
            continue
        name = f"{PREFIX}.html" if evaluator else f"{PREFIX}_actor.html"
        anchor = f'<a href="{sid}/{name}">{sid}</a>'
        comparison = Path(row[key]).relative_to(folder.name).as_posix()
        extra = f' · <a href="{escape(comparison, quote=True)}">Numbering comparison</a>'
        if page.count(anchor) != 1:
            raise ValueError(f"Unexpected anatomy links in index for {sid}")
        page = page.replace(anchor, anchor + extra)
    path.write_text(page)
    return file_sha256(path)


def render(root, out):
    freeze_path = out/"actor_freeze.json"
    freeze = sealed(freeze_path)
    check(out/"selection.json", freeze["selection_sha256"])
    selection = sealed(out/"selection.json")
    candidate_method = selection["candidate_method"]
    diagnostic = sealed(out/"failure_cases.json")
    check(freeze_path, diagnostic["actor_freeze_sha256"])
    if set(diagnostic["failed_cases"]) != set(FAILURE_CASES):
        raise ValueError("Unexpected V13.4-A review cases")
    oracles = sealed(out/"evaluator_oracles.json")
    mask_manifest = sealed(out/"oracle_masks_manifest.json")
    check(freeze_path, mask_manifest["actor_freeze_sha256"])
    masks = mask_manifest["sessions"]
    fitting = out/"observability_fitting.json"
    if not (fitting.is_file() and fitting.with_suffix(".sha256").is_file()):
        archived = root/"stage1-model-b-v13-2-20261207"/fitting.name
        if sealed(archived)["role"] != "fitting":
            raise ValueError("Unexpected archived fitting observability role")
        for suffix in (".json", ".sha256"):
            target = fitting.with_suffix(suffix)
            temporary = target.with_suffix(target.suffix+".pending")
            copyfile(archived.with_suffix(suffix), temporary)
            temporary.replace(target)
    html = template()
    rows = {}
    mask_hashes = {}
    displayed = {*EXPORT_RULES, candidate_method, selection["method"]}
    builder = partial(actor_views, required=REQUIRED_RULES | {candidate_method},
                      export_rules=displayed, shown=displayed,
                      metadata_fn=ordinal_metadata, map_fn=numerical_layers, anchor_fn=anchors_for_review)
    for role, total in ROLE_CASES.items():
        audit = sealed(out/f"observability_{role}.json")["cases"]
        cases = list(scenes(root, role))
        if len(cases) != total or {case[0] for case in cases} != set(audit):
            raise ValueError(f"The {role} review cases differ from the sealed observability audit")
        for item in cases:
            sid = item[0]
            context = {"observability": audit[sid]["levels"], "oracle_conditioned": {}}
            for arm in ARMS:
                mask_path = out/"oracle_masks"/sid/f"{arm}.npz"
                expected = masks[sid]["arms"][arm]
                check(mask_path, expected["sha256"])
                mask = oracle_mask(mask_path, item[2]["vertex_index"])
                if (mask["correct"], mask["qualified"]) != (expected["oracle_correct"], expected["qualified"]):
                    raise ValueError(f"Oracle mask counts differ from the sealed receipt in {sid}/{arm}")
                context["oracle_conditioned"][arm] = mask
                mask_hashes[str(mask_path.relative_to(out))] = expected["sha256"]
            compare_actor, compare_evaluator = None, None
            if sid in FAILURE_CASES:
                compare_actor = partial(actor_comparison, out, sid, "R2", "B5")
                compare_evaluator = partial(evaluator_comparison, out, sid, "R2", "B5",
                                            diagnostic["cases"][sid], scene=item)
            rows[sid] = render_case(out, role, item, selection, freeze["actors"][sid], oracles[sid], html,
                                    actor_builder=builder, offline_context=context, version=VERSION,
                                    comparison_builder=compare_evaluator, actor_comparison_builder=compare_actor)
    review = out/"review"
    receipt(review/"review_manifest.json", {
        "sessions": rows, "selection": selection, "actor_freeze_sha256": file_sha256(freeze_path),
        "comparison_cases": list(FAILURE_CASES), "evaluator_files_sha256": mask_hashes,
        "actor_index_sha256": review_index(review/"actor", rows, False),
        "evaluator_index_sha256": review_index(review/"evaluator", rows, True),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    render(args.root, args.out)
