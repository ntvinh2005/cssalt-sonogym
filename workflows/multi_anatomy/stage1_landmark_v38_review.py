"""Export V38 observations and evaluator layers into a focused Pipeline Replay."""

import argparse
import re
from pathlib import Path
from shutil import copy2
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v29_evaluate import reference
from .stage1_landmark_v31_evaluate import fixed_index
from .stage1_landmark_v33_review import image_png
from .stage1_landmark_v34_review import decoded, evaluation
from .stage1_landmark_v38 import SPEC
from .stage1_landmark_v38_shape import library, samples
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_a_v3_review import UI, js, packed, read_js
from .v36_surface import A3, V17, existing, public_pose

RELEASE = "MODEL_B_V38_ANATOMICAL_EVIDENCE_REVIEW.zip"
CASES = ("s0010", "s0915", "s0762")
ARM = "V38-Shape"
VARIANT = "V34-Repair"


def add_map(path, root, case, values):
    public = read_js(path, "SONO_CASE")
    baseline = public["methods"]["V34-Emit"]
    changed = values["C_shape"]
    np.testing.assert_array_equal(decoded(public["vertex"], "<u4"), values["vertex"])
    np.testing.assert_array_equal(decoded(baseline["values"], "u1"), values["Safeguarded_V34"])
    if np.array_equal(changed, values["Safeguarded_V34"]):
        return
    public["methods"][ARM] = {**baseline, "values": packed(changed, "u1"),
                             "measuredAssigned": int((changed > 0).sum())}
    audit = public["representationAudit"]
    audit["arms"][ARM] = {**audit["arms"]["V34-Emit"], "selectedSource": "Unrestricted V38 shape proposal"}
    joint = public.get("jointIdentity", {})
    if "sideRecovery" in joint:
        side_recovery = joint["sideRecovery"]
        if "restored" in side_recovery:
            side_recovery["restored"][ARM] = side_recovery["restored"].get("V34-Emit", packed(np.zeros(len(changed), dtype=np.uint8), "u1"))
    js(path, "SONO_CASE", public)
    variant = public["representations"][baseline["representation"]]
    geometry = {"xyz_mm": decoded(public["xyz"], "<f4").reshape(-1, 3), "vertex": values["vertex"],
                "part": decoded(variant["semantic"], "u1"), "membership": decoded(variant["membership"], "<i4")}
    truth, _ = reference(root / V17, case)
    ix = fixed_index(geometry["xyz_mm"], truth)
    target = path.with_name(f"{VARIANT}-evaluation.js")
    evaluator = read_js(target, "SONO_EVALUATION")
    evaluator["jointIdentity"][ARM] = evaluation(geometry, changed, decoded(baseline["side"], "i1"), truth, ix,
                                                {"fixed_index": ix, "fixed_part": truth["part"],
                                                 "vertex_index": values["vertex"]}, ARM)
    js(target, "SONO_EVALUATION", evaluator)


def shape_panel(path, case, hypotheses, template_by_id, raw, xyz, frame, member, pose, cfg):
    """Plot the same fitted surfaces and checked rays used by the sealed scorer."""
    available = [h for h in hypotheses if len(h["models"]["visible_surface"]) == 2]
    if not available:
        return None
    score = lambda h: h["models"]["visible_surface"]["adjacent"]["cost"] - h["models"]["visible_surface"]["same"]["cost"]
    examples = [max(available, key=score), min(available, key=score)]
    fig, axes = plt.subplots(len(examples), 2, figsize=(10, 7), layout="constrained")
    for row, h in enumerate(examples):
        first, second = h["i"], h["j"]
        sources = [samples(raw, pose, frame, member, k) for k in (first, second)]
        measured = np.concatenate([p for p, _, _ in sources])
        origin = np.concatenate([p for _, p, _ in sources])
        vectors = np.concatenate([p for _, _, p in sources])
        for col, hypothesis in enumerate(("same", "adjacent")):
            fit = h["models"]["visible_surface"][hypothesis]
            yaw = Rotation.from_euler("z", fit["degrees"], degrees=True)
            t = template_by_id[fit["template"]]
            points = yaw.apply(t["xyz"]) * cfg["shape_scale"] + fit["translation"]
            normal = yaw.apply(t["normal"])
            if hypothesis == "adjacent":
                points = np.concatenate((points, points + fit["displacement"]))
                normal = np.tile(normal, (2, 1))
            relative = points[None] - origin[:, None]
            depth = np.einsum("nkj,nj->nk", relative, vectors)
            radial = np.einsum("nkj,nkj->nk", relative, relative) - depth ** 2
            lift = np.where((depth > 0) & (radial <= cfg["shape_ray_lateral_mm"] ** 2) &
                            (-vectors @ normal.T >= cfg["shape_ray_min_cosine"]), depth, np.inf)
            chosen = np.argmin(lift, axis=1)
            valid = np.isfinite(lift[np.arange(len(chosen)), chosen])
            first_hits = np.unique(chosen[valid])
            ax = axes[row, col]
            ax.scatter(points[:, 0], points[:, 2], s=2, color="#a3a9ae", alpha=.32, label="Template surface")
            if len(first_hits):
                ax.scatter(points[first_hits, 0], points[first_hits, 2], color="#d67718", s=16,
                           label="Predicted first hit on checked ray")
            for group, color in ((first, "#1268b2"), (second, "#0a875e")):
                measured_points = xyz[group]
                ax.scatter(measured_points[:, 0], measured_points[:, 2], color=color, s=5, label=f"Measured cluster {group}")
            ax.set_title(f"{hypothesis.capitalize()} · {fit['cost']:.2f} mm · {fit['proximal_contradictions']}/{fit['rays']} contradictions",
                         fontsize=10)
            ax.set_xlabel("Registered x (mm)")
            ax.set_ylabel("Registered z (mm)")
            ax.set_aspect("equal", adjustable="datalim")
            ax.legend(fontsize=7, loc="best")
    fig.suptitle(f"{case} · Archived measured endpoints and fitted hypotheses")
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def export_case(root, work, stage, viewer, case, dataset, templates, cfg):
    prefix = f"v38/{case}"
    folder = viewer / prefix
    folder.mkdir(parents=True)
    actor_path = stage / "actor" / f"{case}.json"
    evaluation_path = stage / "evaluation" / f"{case}.json"
    actor = sealed(actor_path)
    evaluator = sealed(evaluation_path)
    check(actor_path, evaluator["actor"])
    physical = evaluation_path.with_suffix(".npz")
    check(physical, evaluator["arrays"])
    add_map(viewer / "cases" / case / f"{VARIANT}.js", root, case, npz(physical))
    image_path = root / A3 / "supervision" / case / "images.npy"
    check(image_path, dataset[case]["files"]["images.npy"])
    images = np.load(image_path, mmap_mode="r")
    examples, overlay = [], []
    for title, records in evaluator["review"].items():
        frames, labels = [], []
        for record in records:
            frame = record["frame_index"]
            photo = folder / f"frame-{frame}.png"
            if not photo.exists():
                image_png(np.squeeze(images[frame]), photo)
            frames.append({"frame": record["frame_id"], "path": str(photo.relative_to(viewer)),
                           "vertices": record["measured_pixels"], "cluster": record["cluster"]})
            labels.append({"subregion": cfg["native_parts"][str(record["subregion"])], "level": record["owner"],
                           "reference": record["evaluator_pixels"]})
        examples.append({"frames": frames})
        overlay.append({"title": title, "frames": labels})
    fits = actor["shape_hypotheses"]
    plot = None
    if fits:
        pose, _ = public_pose(root, case, {"cases": dataset})
        _, _, _, (raw, points, mapping, frame, _, member), _ = existing(root, work, case, pose)
        observed = np.where(mapping >= 0, member[mapping.clip(0)], -1)
        plot = shape_panel(folder / "shape.png", case, fits, templates, raw,
                           {k: points[member == k][::3] for k in np.unique(member) if k >= 0}, frame, observed, pose, cfg)
    js(folder / "actor.js", "SONO_V38_CASE", {"examples": examples, "fits": fits,
       "shapeImage": str(plot.relative_to(viewer)) if plot else None})
    js(folder / "evaluator.js", "SONO_V38_REFERENCE", overlay)
    return {"actor": f"{prefix}/actor.js", "evaluator": f"{prefix}/evaluator.js"}


def build(root, work, stage, review):
    previous = work / "sonogym-v37" / "review" / "viewer"
    viewer = review / "viewer"
    viewer.mkdir(parents=True)
    for name in ("viewer.css", "fusion.js", "viewer.js", "scan-calibration.js", "scan-display.js"):
        copy2(previous / name, viewer / name)
    config = read_js(previous / "configurations.js", "SONO_CONFIGS")
    config["cases"] = {case: [VARIANT] for case in CASES}
    config["routes"] = {case: {VARIANT: VARIANT} for case in CASES}
    config["methods"][ARM] = ["V38 shape proposal · research", "V38"]
    js(viewer / "configurations.js", "SONO_CONFIGS", config)
    index = read_js(previous / "index-data.js", "SONO_INDEX")
    index["cases"] = [r for r in index["cases"] if r["id"] in CASES]
    js(viewer / "index-data.js", "SONO_INDEX", index)
    page = (previous / "index.html").read_text()
    page = re.sub(r'<script defer src="v(?:33|34|35|37)[^"]+"></script>', '', page)
    page = re.sub(r'<button\b[^>]*id="v(?:33|34|35|37)-[^"]+"[^>]*>.*?</button>', '', page)
    hook = '<select id="method"></select>'
    if hook not in page:
        raise ValueError("Pipeline Replay method control changed")
    page = page.replace(hook, hook + '<button type="button" id="v38-open">V38 observed evidence</button>', 1)
    page = page.replace("</body>", (UI / "v38-evidence.html").read_text() + "</body>")
    (viewer / "index.html").write_text(page)
    copy2(UI / "v38-evidence.js", viewer / "v38-evidence.js")
    cfg = read_json(SPEC)
    dataset = sealed(root / A3 / "dataset.json")["cases"]
    library_, _ = library(root, dataset, cfg["template_anatomies"], cfg)
    templates = {t["id"]: t for t in library_}
    examples = {}
    for case in CASES:
        dest = viewer / "cases" / case
        dest.mkdir(parents=True)
        for path in (previous / "cases" / case).iterdir():
            if path.name.startswith((VARIANT, "scan-")):
                copy2(path, dest / path.name)
        examples[case] = export_case(root, work, stage, viewer, case, dataset, templates, cfg)
    js(viewer / "v38-cases.js", "SONO_V38_CASES", examples)
    (review / "START_HERE.md").write_text(
        "# V38 evidence review\n\nOpen **viewer/index.html#s0762** and choose **V38 observed evidence**. "
        "The s0762 method menu shows V34 and the unrestricted V38 shape proposal on the exact measured cloud. "
        "The evidence dialog shows registered B-mode and fitted-shape comparisons. Toggle evaluator annotation to reveal provisional labels. "
        "See the report and CSV files for negative and inconclusive results.\n")


def package(review, run, dest):
    stage = run / "stage1"
    summary = sealed(stage / "stage1_summary.json")
    assert (summary["baseline"]["fixed_lumbar"], summary["baseline"]["fixed_full"]) == (28138, 82788)
    evaluator_paths = sorted((stage / "evaluation").glob("*.json"))
    if len(evaluator_paths) != 44:
        raise ValueError("Full-cohort evaluator receipts are required")
    for evaluator_path in evaluator_paths:
        evaluator = sealed(evaluator_path)
        check(evaluator_path.with_suffix(".npz"), evaluator["arrays"])
        actor_path = stage / "actor" / evaluator_path.name
        check(actor_path, evaluator["actor"])
        actor = sealed(actor_path)
        check(actor_path.with_suffix(".npz"), actor["arrays"])
    matched = sealed(run / "matched" / "evaluation.json")
    check(run / "matched" / "actor.json", matched["actor"])
    print("Verified 44 archive actor/evaluator array seals and matched shape receipt", flush=True)
    files = {str(p.relative_to(review)): p for p in review.rglob("*") if p.is_file()}
    for item in ("stage1", "matched"):
        folder = run / item
        for p in folder.rglob("*"):
            if p.is_file() and p.suffix in (".csv", ".json", ".sha256", ".npz"):
                files[str(p.relative_to(run))] = p
    for p in Path("docs/research").glob("PHASE1_MODEL_B_V38*"):
        files[str(p)] = p
    files[str(SPEC)] = SPEC
    temp = dest.with_suffix(".writing")
    digests = []
    with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=3) as z:
        for name, p in sorted(files.items()):
            digests.append(f"{file_sha256(p)}  {name}\n")
            z.write(p, name, compress_type=ZIP_STORED if p.suffix in (".png", ".webp") else ZIP_DEFLATED)
        z.writestr("SHA256SUMS", "".join(digests))
    with ZipFile(temp) as z:
        if z.testzip() is not None:
            raise ValueError("ZIP CRC verification failed")
    temp.replace(dest)
    value = file_sha256(dest)
    dest.with_suffix(".zip.sha256").write_text(f"{value}  {dest.name}\n")
    print(value, dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("build", "package"))
    for name in ("root", "work", "run", "review"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    if a.mode == "build":
        build(a.root, a.work, a.run / "stage1", a.review)
    else:
        package(a.review, a.run, a.run / RELEASE)


if __name__ == "__main__":
    main()
