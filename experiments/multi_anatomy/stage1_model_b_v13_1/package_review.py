"""Verify and package the frozen V13.1 numerical and browser review."""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def digest(path):
    with path.open("rb") as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    value = sha256()
    for block in iter(lambda: stream.read(4 << 20), b""):
        value.update(block)
    return value.hexdigest()


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Changed artifact: {path}")


def sealed(path):
    stamp, name = path.with_suffix(".sha256").read_text().split()
    if name != path.name:
        raise ValueError(f"Invalid receipt: {path}")
    check(path, stamp)
    return json.loads(path.read_text())


def package(out, version="13_1", *, dependencies=()):
    ordinal = version == "13_4A"
    association = ordinal or version == "13_3"
    multitrack = association or version == "13_2"
    review = out/"review"
    review_manifest = sealed(review/"review_manifest.json")
    lock = sealed(out/"actor_freeze.json")
    selection = sealed(out/"selection.json")
    check(out/"selection.json", lock["selection_sha256"])
    check(out/"actor_freeze.json", review_manifest["actor_freeze_sha256"])
    if selection != review_manifest["selection"]:
        raise ValueError("Review and experiment selections differ")
    files = {}

    def add(path):
        files[str(path.relative_to(out))] = path

    for mode, name in (("actor", "index_actor.html"), ("evaluator", "index.html")):
        path = review/mode/name
        check(path, review_manifest[f"{mode}_index_sha256"])
        add(path)
    if not multitrack or "accuracy_coverage_sha256" in review_manifest:
        plot = review/"accuracy_coverage.png"
        check(plot, review_manifest["accuracy_coverage_sha256"])
        add(plot)
    if multitrack:
        for role in ("fitting", "calibration", "retrospective"):
            observability = sealed(out/f"observability_{role}.json")
            if observability["role"] != role:
                raise ValueError(f"Unexpected observability receipt for {role}")
    comparisons = set()
    if association:
        diagnostic = sealed(out/"failure_cases.json")
        comparisons = set(diagnostic["failed_cases"])
        if comparisons != set(review_manifest["comparison_cases"]):
            raise ValueError("Failure review cases differ from the sealed diagnostic cases")
    if ordinal:
        masks = sealed(out/"oracle_masks_manifest.json")["sessions"]
        receipts = review_manifest["evaluator_files_sha256"]
        expected = {f"oracle_masks/{sid}/{arm}.npz": receipt["sha256"]
                    for sid, session in masks.items() for arm, receipt in session["arms"].items()}
        if receipts != expected:
            raise ValueError("The Oracle mask inventory differs from the sealed evaluator receipt")
        for name, stamp in receipts.items():
            path = out/name
            check(path, stamp)
            add(path)
    regex = re.compile(r'<script id="dataset" type="application/json">(.*?)</script>', re.S)
    roles = {}
    for sid, row in review_manifest["sessions"].items():
        roles[row["role"]] = roles.get(row["role"], 0)+1
        actor = out/"actor"/f"{sid}.json"
        check(actor, lock["actors"][sid])
        sealed(actor)
        add(actor)
        add(actor.with_suffix(".sha256"))
        if ordinal:
            path = out/"actor_receipts"/actor.name
            ready = sealed(path)
            if ready["sha256"] != lock["actors"][sid] or ready["selection_sha256"] != lock["selection_sha256"]:
                raise ValueError(f"Actor completion receipt differs from the freeze: {sid}")
            add(path)
            add(path.with_suffix(".sha256"))
        if not row["exact_index_exports_verified"] or len(row["maps_sha256"]) < (84 if multitrack else 48):
            raise ValueError(f"Unverified exact-index exports on {sid}")
        for name, stamp in row["maps_sha256"].items():
            path = review/name
            check(path, stamp)
            add(path)
        for name, stamp in row["view_sha256"].items():
            path = review/name
            check(path, stamp)
            viewer = json.loads(regex.search(path.read_text())[1])[sid]
            view = viewer["v7"]
            if set(view["views"]) != set(row["methods"]):
                raise ValueError(f"Missing viewer methods on {sid}")
            upstream = viewer.get("layers", {})
            actor_page = name.startswith("actor/")
            if actor_page:
                if ("offline" in view or "CT_ref" in upstream or any("offline" in q or any(
                        "reference" in r for r in q["regions"]) for q in view["views"].values())):
                    raise ValueError(f"Privileged evidence in the actor page: {sid}")
            elif "identity" not in view["offline"] or any("offline" not in q for q in view["views"].values()):
                raise ValueError(f"Missing evaluator evidence: {sid}")
            if multitrack and not actor_page and set(view["offline"]["observability"]) != set(map(str, range(1,6))):
                raise ValueError(f"Incomplete evaluator observability on {sid}")
            if ordinal:
                evaluator_mask = view.get("offline", {}).get("oracle_conditioned")
                if actor_page and evaluator_mask is not None:
                    raise ValueError(f"Evaluator mask in the actor page: {sid}")
                if not actor_page and set(evaluator_mask or {}) != {"A0", "J0", "JH", "R2"}:
                    raise ValueError(f"Incomplete evaluator mask coverage: {sid}")
            add(path)
        if sid in comparisons:
            comparison = review/row["comparison_path"]
            if not row["comparison_path"].startswith(f"evaluator/{sid}/"):
                raise ValueError(f"Failure-case comparison leaves the evaluator package: {sid}")
            check(comparison, row["comparison_sha256"])
            add(comparison)
            if ordinal:
                actor_comparison = review/row["actor_comparison_path"]
                if not row["actor_comparison_path"].startswith(f"actor/{sid}/"):
                    raise ValueError(f"Actor comparison leaves the actor package: {sid}")
                check(actor_comparison, row["actor_comparison_sha256"])
                match = re.search(r'<script id="comparison-data" type="application/json">(.*?)</script>',
                                  actor_comparison.read_text(), re.S)
                actor_panels = json.loads(match[1])["panels"]
                if len(actor_panels) != 4 or any("Oracle" in q["title"] or "reference" in q["title"].lower()
                                                   for q in actor_panels):
                    raise ValueError(f"Incorrect comparison isolation on {sid}")
                add(actor_comparison)
    if roles != {"calibration": 4, "retrospective": 12}:
        raise ValueError("The review cohort differs from the registered cohort")
    browsers = set()
    reviewed_cases, reviewed_comparisons = set(), set()
    for path in review.glob("browser_*.json"):
        entry = json.loads(path.read_text())
        row = review_manifest["sessions"][entry["anatomy"]]
        if (not entry["native_browser_webgl"] or not entry["exact_viewer_index_and_xyz"]
                or entry["role"] != row["role"]):
            raise ValueError(f"Invalid Chromium review receipt: {path}")
        for mode in ("actor", "evaluator"):
            result = entry[mode]
            if not all(result[k] for k in ("rotation", "pan", "zoom", "loaded_through_index", "webgl")):
                raise ValueError(f"Incomplete Chromium checks for {mode}: {path}")
            if multitrack and not result.get("multitrack_controls"):
                raise ValueError(f"Missing multi-track Chromium interactions: {path}")
            if ordinal and not result.get("ordinal_controls"):
                raise ValueError(f"Missing ordinal-track Chromium interactions: {path}")
            if association and not result.get("association_controls"):
                raise ValueError(f"Missing 3D association Chromium interactions: {path}")
            name = next(k for k in row["view_sha256"] if k.startswith(mode+"/"))
            check(review/name, result["html_sha256"])
            screenshot = review/result["screenshot"]
            check(screenshot, result["screenshot_sha256"])
            add(screenshot)
        sid = entry["anatomy"]
        if sid in comparisons:
            verified = entry.get("comparison", {})
            if (verified.get("panels") != 6 or not all(verified.get(k) for k in
                    ("webgl", "synchronized_rotation", "loaded_through_index"))):
                raise ValueError(f"Missing native WebGL comparison evidence: {sid}")
            check(review/row["comparison_path"], verified["html_sha256"])
            screenshot = review/verified["screenshot"]
            check(screenshot, verified["screenshot_sha256"])
            add(screenshot)
            if ordinal:
                paired = entry.get("actor_comparison", {})
                if paired.get("panels") != 4 or not all(paired.get(k) for k in
                        ("webgl", "synchronized_rotation", "loaded_through_index")):
                    raise ValueError(f"Missing native Chromium actor comparison for {sid}")
                check(review/row["actor_comparison_path"], paired["html_sha256"])
                actor_screenshot = review/paired["screenshot"]
                check(actor_screenshot, paired["screenshot_sha256"])
                add(actor_screenshot)
            reviewed_comparisons.add(sid)
        browsers.add(entry["role"])
        reviewed_cases.add(sid)
        add(path)
    if association and (reviewed_comparisons != comparisons or diagnostic["control"] not in reviewed_cases):
        raise ValueError("Native Chromium checks must include all failure comparisons and the sealed control")
    if browsers != set(roles):
        raise ValueError("Native Chromium verification is required in both review cohorts")
    for pattern in ("*.json", "*.csv", "*.md", "*.log", "*.txt", "*.psv"):
        for path in out.glob(pattern):
            add(path)
            seal = path.with_suffix(".sha256")
            if path.suffix == ".json" and seal.exists():
                sealed(path)
                add(seal)
    add(review/"review_manifest.json")
    add(review/"review_manifest.sha256")
    previous = Path(__file__).resolve().parent
    project = previous.parents[2]
    config_name = version.lower() if ordinal else version
    config = previous.with_name(f"stage1_model_b_v{config_name}")
    suffix = "v" + version.replace("_", "").lower()
    for name in dependencies:
        files[name] = project/name
    for path in config.iterdir():
        if path.is_file() and path.suffix in (".py", ".md", ".json"):
            files[path.name] = path
    report = project/f"docs/research/PHASE1_MODEL_B_V{version}_REPORT.md"
    files["REPORT.md"] = report
    if ordinal:
        for summary in report.parent.glob(f"PHASE1_MODEL_B_V{version}_*.md"):
            if summary != report:
                files[summary.name] = summary
    for globs in (("tests", f"*{suffix}*"), ("workflows/multi_anatomy", f"stage1_landmark_{suffix}_*"),
                  ("hpg/jobs", f"stage1_landmark_{suffix}_*")):
        for path in (project/globs[0]).glob(globs[1]):
            if path.is_file():
                files[str(path.relative_to(project))] = path
    hashes = {name: digest(path) for name, path in sorted(files.items())}
    target = out/f"MODEL_B_V{version}_REVIEW.zip"
    pending = target.with_suffix(".pending.zip")
    with ZipFile(pending, "w", ZIP_DEFLATED, compresslevel=3) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, name)
        archive.writestr("SHA256SUMS", "".join(f"{stamp}  {name}\n" for name, stamp in hashes.items()))
    with ZipFile(pending) as archive:
        for name, stamp in hashes.items():
            with archive.open(name) as stream:
                if sha256_stream(stream) != stamp:
                    raise ValueError(f"ZIP member changed: {name}")
    pending.replace(target)
    stamp = digest(target)
    target.with_suffix(".zip.sha256").write_text(f"{stamp}  {target.name}\n")
    print(json.dumps({"archive": str(target), "bytes": target.stat().st_size, "sha256": stamp,
                      "review_sessions": sum(roles.values()), "browser_cohorts": sorted(browsers),
                      "vertices": sum(row["vertices"] for row in review_manifest["sessions"].values())}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    package(parser.parse_args().out)
