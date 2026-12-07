"""Export individual V10.1 anatomy pages and exact-index measured maps."""

from argparse import ArgumentParser
from html import escape
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v10_review import html_files, render_session
from .stage1_landmark_v101_benchmark import actor_record, get_outputs, load_partitions, target_scene
from .stage1_multilane_review import cameras


def index(output, rows, evaluator, *, prefix="anatomical_graph", version="V10.1"):
    name = prefix + (".html" if evaluator else "_actor.html")
    articles = "".join(
        f'<li><a href="{escape(sid)}/{name}">{escape(sid)}</a>'
        f'<span>{escape(row["role"])} · {row["vertices"]:,} vertices</span></li>'
        for sid, row in rows.items())
    title = version + (" evaluator review" if evaluator else " actor review")
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>
body{{max-width:48rem;margin:3rem auto;padding:0 1.2rem;background:#101820;color:#dce6ee;font:1rem system-ui}}
h1{{font-weight:620}} ul{{padding:0}} li{{list-style:none;border-top:1px solid #394c5e;padding:.65rem 0}}
a{{color:#96ccf5}} span{{margin-left:1rem;color:#bbcedd}}</style>
<h1>{title}</h1><ul>{articles}</ul></html>"""
    path = output / ("index.html" if evaluator else "index_actor.html")
    path.write_text(page)
    return file_sha256(path)


def render(data, cases=None, pilot=False):
    from .stage1_landmark_v92_evaluate import npz

    benchmark = data / "benchmark"
    roles, _ = load_partitions(data/"partitions.json")
    new_cases = {case: role for role, ids in roles.items() for case in ids}
    authorized = set(roles["fitting"][:2]) if pilot else new_cases.keys()
    requested = set(cases) if cases else set(authorized)
    if not requested or not requested <= authorized:
        raise ValueError("Review selection leaves the authorized cohort")
    if pilot:
        selected = "B1"
        arms = ("B0", "B1", "B2")
        scaling_comparison = None
        freeze, evaluation = None, {}
        target = data/"pilot_review"
    else:
        freeze = sealed(benchmark/"freeze.json")
        selection = sealed(benchmark/"selection.json")
        check(benchmark/"selection.json", freeze["selection_sha256"])
        evaluation = {role: sealed(benchmark/f"{name}.json")["sessions"]
                      for role, name in (("fitting","fitting"), ("calibration","calibration"), ("held","evaluation"))}
        report = sealed(benchmark/"evaluation.json")
        check(benchmark/"freeze.json", report["actor_freeze_sha256"])
        selected, arms = selection["selected"], tuple(selection["arms"])
        scaling_comparison = selected if selected.startswith("T") else max(
            (arm for arm in arms if arm.startswith("T")),
            key=lambda arm: (selection["candidates"][arm]["guards_pass"], selection["candidates"][arm]["rank"]))
        target = data/"review"
    matrix = cameras(np.array([[0,0,-1],[1,0,0],[0,-1,0]]))
    rows = {}
    for case in sorted(requested):
        role = new_cases[case]
        certified = freeze["case_receipts"][case] if role == "held" else None
        shown = tuple(arm for arm in arms if arm in {"B0", "B1", "B2", scaling_comparison})
        graph, predictions, logs, source = get_outputs(benchmark, case, shown, certified)
        row, _ = actor_record(data, case)
        target_scene_data = target_scene(data, case, role, graph, held_seal=freeze)
        truth, refs = target_scene_data["truth"], target_scene_data["references"]
        study = sealed(data/"privileged"/role/"studies"/f"{case}.json")
        other_path = Path(study["other_reference"]["path"])
        check(other_path, study["other_reference"]["sha256"])
        other = npz(other_path)
        np.testing.assert_array_equal(other["vertex_index"], graph["vertex_index"])
        np.testing.assert_array_equal(other["xyz_mm"], graph["xyz_mm"])
        if pilot:
            # No scientific model-selection metrics are sealed by this renderer.
            from .stage1_landmark_v101_benchmark import score_case
            scores = score_case(target_scene_data, graph, predictions, logs)["scores"]
        else:
            scores = evaluation[role][case]["scores"]
        folder = target / case
        folder.mkdir(parents=True, exist_ok=True)
        actor, evaluator, audit = render_session(
            folder, case, row, graph, predictions, logs, truth, refs, scores, selected, selected if selected != "B0" else "B2",
            source["graph_sha256"], {arm: source["predictions"][arm] for arm in shown},
            {arm: source["actions"][arm] for arm in shown[1:]}, matrix, baseline_arm="B0",
            draw_comparison=role != "fitting" or case in roles["fitting"][:2], other=other["expanded_target"])
        files = html_files(folder, {case: actor}, {case: evaluator}, "V10.1 multi-anatomy benchmark")
        rows[case] = {"role": role, **audit, "viewer_sha256": {p.name: file_sha256(p) for p in files}}
        print(case, audit["vertices"], "measured vertices verified", flush=True)
    receipt(target/"review_manifest.json", {"sessions": rows, "selected": selected, "pilot_only": pilot,
             "trained_comparison": scaling_comparison,
             "new_vertices": sum(row["vertices"] for row in rows.values()),
             "actor_index_sha256": index(target, rows, False), "evaluator_index_sha256": index(target, rows, True)})
    return target


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    render(args.data, args.cases, args.pilot)
