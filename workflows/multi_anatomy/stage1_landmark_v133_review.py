"""Publish V13.3 numbered measurements and evaluator-only failure comparisons."""

import argparse
from functools import partial
from html import escape
import json
from pathlib import Path

from run_stage1_confirmation import file_sha256

from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v9_review import PREFIX
from .stage1_landmark_v101_review import index
from .stage1_landmark_v13_data import scenes
from .stage1_landmark_v131_review import ROLE_CASES, actor_views, render_case, template as base_template
from .stage1_landmark_v132_review import multitrack_metadata, numerical_layers, positions_for_review


VERSION = "V13.3"
FAILURE_CASES = ("s0344", "s1372", "s1233")
EXPORT_RULES = ("B0", "B3", "Anchor", "C1", "C2", "C3", "C4", "C4/best")
ABLATIONS = ("longitudinal", "lateral", "3d", "extent", "neighbor")
REQUIRED_RULES = {*EXPORT_RULES, *(f"C1/{key}" for key in ABLATIONS)}


def script(name):
    return Path(__file__).with_name(name).read_text()


def template():
    extension = "\n".join(script(f"stage1_landmark_v{version}_viewer.js") for version in (132, 133))
    return base_template(VERSION, extension + "\n")


def anchors_for_review(methods):
    original = next(
        (stage for stage in methods["C4"].get("anchor_candidates", ())
         if str(stage.get("source", "")).lower() in {"v13", "original", "original v13", "predicted", "raw"}),
        methods["C4"]["anchor"],
    )
    corrected = methods["C4"]["anchor"]
    return original, corrected


def association_metadata(pred, result, original_anchor, improved_anchor, origin, locations, labels):
    data = multitrack_metadata(pred, result, original_anchor, improved_anchor, origin, locations, labels)
    # Audit files retain the full trace. Render spatially inspectable edges in the browser.
    edges = []
    ordered = sorted(result.get("edges", ()), key=lambda e: not e.get("accepted", False))
    for edge in ordered:
        ids = edge.get("ids", ())
        if len(ids) != 2 or any(cluster_id not in locations for cluster_id in ids):
            continue
        edges.append({**edge, "vertices": [locations[cluster_id] for cluster_id in ids]})
        if len(edges) == 180:
            break
    groups = result.get("group_hypotheses", ())
    selected = {frozenset(position["members"]) for position in result["positions"]}
    candidates = [{**group, "slot": i} for i, group in enumerate(groups[:120])]
    visible = positions_for_review(candidates, locations)
    for group in visible:
        group["accepted"] = frozenset(group["members"]) in selected
        group["reward"] = candidates[group["slot"]].get("reward")
    data["association"] = {"edges": edges, "edge_count": len(ordered), "groups": visible}
    return data


def matrix_html(title, matrix):
    columns = matrix["columns"]
    labels = [f"L{key}" if str(key).isdigit() else str(key) for key in columns]
    headings = "".join(f"<th scope='col'>{escape(key)}</th>" for key in labels)
    rows = []
    for level, counts, percentages in zip(matrix["levels"], matrix["counts"], matrix["row_percentages"], strict=True):
        reference = str(level).removeprefix("L")
        cells = "".join(f"<td{' class=correct' if str(key).removeprefix('L') == reference else ''}>"
                        f"{count:,}<small>{share:.1f}%</small></td>"
                        for key, count, share in zip(columns, counts, percentages, strict=True))
        rows.append(f"<tr><th scope='row'>L{escape(reference)}</th>{cells}</tr>")
    return (f"<table><caption>{escape(title)}</caption><thead><tr><th scope='col' rowspan='2'>Reference</th>"
            f"<th scope='colgroup' colspan='{len(columns)}'>Predicted level</th></tr>"
            f"<tr>{headings}</tr></thead><tbody>{''.join(rows)}</tbody></table>")


def case_comparison(out, sid, diagnostic, shared, views, offline):
    old, new = (views[f"R2/{key}"] for key in ("B0", "C4"))
    oracle = old["offline"]["oracle_levels"]
    panels = [
        {"title": "Original R2 clusters", "labels": old["arrays"]["original"], "kind": "instances"},
        {"title": "V13.2 B4", "labels": old["labeling"]["bins"]["absolute"]},
        {"title": "V13.3 C4 · Integrated association and numbering", "labels": new["labeling"]["bins"]["absolute"]},
        {"title": "V13.2 Oracle Start", "labels": oracle["V132_Start"]},
        {"title": "V13.2 Oracle Relative", "labels": oracle["V132_Relative"]},
        {"title": "Qualified reference levels", "labels": offline["owner"]},
    ]
    matrices = diagnostic["confusion"]
    return write_comparison(out, sid, shared, panels, role="evaluator",
        description=" ".join(filter(None, (diagnostic["mechanism"], diagnostic.get("uncertainty")))),
        tables=matrix_html("Qualified target points", matrices["target_points"]) +
               matrix_html("Matched frozen instances", matrices["matched_instances"]))


def write_comparison(out, sid, shared, panels, *, role, description, tables="",
                     heading="Association comparison"):
    measured = shared["layers"]["A_fused"]
    data = {"xyz": measured["xyz"], "origin": measured["origin"], "count": measured["count"],
            "vertexIndex": shared["vertexIndex"], "panels": panels}
    block = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    relative = f"{role}/{sid}/association_comparison.html"
    path = out/"review"/relative
    path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(sid)} {escape(heading)}</title>
<style>
:root{{color-scheme:dark;font-family:system-ui;background:#101820;color:#dce6ee}}
body{{margin:1.35rem auto;max-width:95rem;padding:0 1rem}}
h1{{font-size:1.5rem}} a{{color:#96ccf5}} p{{max-width:80ch;line-height:1.45}}
header{{display:flex;gap:1rem;align-items:center;flex-wrap:wrap}} h1{{margin-right:auto}}
.legend{{display:flex;gap:.9rem;flex-wrap:wrap;margin-bottom:.7rem}}
#comparison{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.7rem}}
figure{{margin:0;border:1px solid #3b5260;border-radius:.35rem;overflow:hidden;background:#17222b}}
figcaption{{padding:.45rem .6rem;font-size:.9rem}} canvas{{display:block;width:100%;height:clamp(10rem,24vw,18rem);touch-action:none;cursor:grab}}
.matrices{{display:flex;gap:1.5rem;flex-wrap:wrap;margin:1.4rem 0}}
table{{border-collapse:collapse}} caption{{text-align:left;font-weight:bold;padding:.34rem 0}}
th,td{{padding:.28rem .52rem;text-align:right;border:1px solid #435768;min-width:2rem}}
td small{{display:block;font-size:.75rem;color:#bacbd8}} td.correct{{background:#20463c}}
@media(max-width:760px){{#comparison{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
</style>
<header><h1>{escape(sid)} · {escape(heading)}</h1>
<a href="../{"index_actor.html" if role == "actor" else "index.html"}">Anatomy index</a>
<a href="{PREFIX}{"" if role == "evaluator" else "_actor"}.html">Inspect an edge</a><button id="reset" type="button">Reset view</button></header>
<p>{escape(description)}</p><div class="legend" id="legend" aria-label="Level colors"></div>
<div id="comparison"></div>
<p>Drag to rotate all views. Alt-drag pans. Scroll to zoom.</p>
<div class="matrices">{tables}</div>
<script id="comparison-data" type="application/json">{block}</script>
<script>{script("stage1_landmark_v133_comparison.js")}</script></html>""")
    return {"comparison_path": relative, "comparison_sha256": file_sha256(path)}


def evaluator_index(output, rows):
    index(output, rows, True, prefix=PREFIX, version=VERSION)
    path = output/"index.html"
    page = path.read_text()
    for sid, row in rows.items():
        if "comparison_path" not in row:
            continue
        anchor = f'<a href="{sid}/{PREFIX}.html">{sid}</a>'
        extra = f' · <a href="{sid}/association_comparison.html">Association comparison</a>'
        if page.count(anchor) != 1:
            raise ValueError(f"Evaluator index has incorrect anatomy links for {sid}")
        page = page.replace(anchor, anchor + extra)
    path.write_text(page)
    return file_sha256(path)


def render(root, out):
    freeze_path = out/"actor_freeze.json"
    freeze = sealed(freeze_path)
    check(out/"selection.json", freeze["selection_sha256"])
    selection = sealed(out/"selection.json")
    candidate = selection["candidate_method"]
    diagnoses = sealed(out/"failure_cases.json")["cases"]
    oracles = sealed(out/"evaluator_oracles.json")
    html = template()
    rows = {}
    builder = partial(actor_views, required=REQUIRED_RULES | {candidate}, export_rules={*EXPORT_RULES, candidate},
                      metadata_fn=association_metadata, map_fn=numerical_layers, anchor_fn=anchors_for_review)
    for role, total in ROLE_CASES.items():
        audit = sealed(out/f"observability_{role}.json")["cases"]
        cases = list(scenes(root, role))
        if len(cases) != total or {case[0] for case in cases} != set(audit):
            raise ValueError(f"The {role} observability audit does not match the review cohort")
        for item in cases:
            sid = item[0]
            oracle_data = oracles[sid]
            compare = None
            if sid in FAILURE_CASES:
                diagnose = diagnoses[sid]
                baseline = diagnose["oracles"]
                oracle_data = {**oracle_data, "R2": {
                    **oracle_data["R2"], **{f"V132_{key}": baseline[key] for key in ("Start", "Relative")},
                }}
                compare = partial(case_comparison, out, sid, diagnose)
            rows[sid] = render_case(out, role, item, selection, freeze["actors"][sid], oracle_data, html,
                                    actor_builder=builder, offline_context={"observability": audit[sid]["levels"]},
                                    version=VERSION, comparison_builder=compare)
    review = out/"review"
    receipt(review/"review_manifest.json", {
        "sessions": rows, "selection": selection, "actor_freeze_sha256": file_sha256(freeze_path),
        "comparison_cases": list(FAILURE_CASES),
        "actor_index_sha256": index(review/"actor", rows, False, prefix=PREFIX, version=VERSION),
        "evaluator_index_sha256": evaluator_index(review/"evaluator", rows),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    render(args.root, args.out)
