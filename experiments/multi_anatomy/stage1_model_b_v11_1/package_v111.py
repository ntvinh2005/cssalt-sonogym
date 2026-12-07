"""Verify V11.1 sealed evidence and package the measured review."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile


PREFIX = "anatomical_part_instances"
ARMS = ("B0", "B2-D16", "J1-D16")


def digest(path):
    with path.open("rb") as stream:
        value = sha256()
        for block in iter(lambda: stream.read(4 << 20), b""):
            value.update(block)
        return value.hexdigest()


def sealed(path):
    expected, name = path.with_suffix(".sha256").read_text().split()
    if name != path.name or digest(path) != expected:
        raise ValueError(f"Invalid SHA-256 seal on {path}")
    return json.loads(path.read_text())


def package(root, checkout):
    files = {}

    def add(path):
        files[str(path.relative_to(root))] = path

    def receipt(relative):
        path = root / relative
        row = sealed(path)
        add(path)
        add(path.with_suffix(".sha256"))
        return row

    roster = receipt("confirmation_plan.json")
    receipt("partitions.json")
    receipt("privileged/reference_policy.json")
    receipt("split.json")
    receipt("training_inputs.json")
    models = receipt("models.json")
    selection = receipt("selection.json")
    verdict = receipt("confirmation.json")
    actor_release = receipt("fresh_actor_manifest.json")
    fresh_freeze = receipt("benchmark/freeze.json")
    if (root / "replay_preservation.json").exists():
        replay = receipt("replay_preservation.json")
        for name, row in replay.items():
            before = root / "pre-replay" / f"{name}.json"
            assert digest(before) == row["before_sha256"]
            assert digest(root / f"{name}.json") == row["after_sha256"]
            receipt(str(before.relative_to(root)))
    assert fresh_freeze["selection_sha256"] == digest(root / "selection.json")
    assert actor_release["prediction_sha256"] == digest(root / "benchmark/freeze.json")
    assert selection["selected"] == verdict["selected_on_calibration"]
    expected = set(roster["calibration"] + roster["historical_comparison"] + verdict["fresh_anatomies"])
    for cohort in ("training", "calibration", "historical"):
        f = receipt(f"{cohort}_predictions.json")
        e = receipt(f"{cohort}_evaluation.json")
        assert e["prediction_sha256"] == digest(root / f"{cohort}_predictions.json")
        for arm in ARMS:
            for sid, known in f["predictions"][arm].items():
                path = root / "predictions" / arm / f"{sid}.npz"
                assert digest(path) == known
                add(path)
    for arm in ARMS:
        for sid, known in fresh_freeze["predictions"][arm].items():
            path = root / "predictions" / arm / f"{sid}.npz"
            assert digest(path) == known
            add(path)
    if verdict["references_opened"]:
        assert receipt("fresh_evaluation.json")["prediction_sha256"] == digest(root / "benchmark/freeze.json")
    else:
        assert not (root / "fresh_evaluation.json").exists()
    if (root / "replacements.json").exists():
        replacements = receipt("replacements.json")
        assert replacements["confirmation_plan_sha256"] == digest(root / "confirmation_plan.json")
        for row in replacements["substitutions"]:
            for name, h in row["failure_receipts"].items():
                path = Path(name)
                assert digest(path) == h
                add(path)
    for sid in verdict["fresh_anatomies"]:
        receipt(f"native/{sid}/provenance.json")
        for label in ("preparation", "capture", "reconstruction", "actor_release"):
            receipt(f"cases/{sid}/{label}.json")
        if verdict["references_opened"]:
            receipt(f"privileged/held/studies/{sid}.json")
    for name, row in models["models"].items():
        if name.endswith("-D12"):
            continue
        checkpoint = Path(row["checkpoint"])
        assert digest(checkpoint) == row["sha256"]
        assert digest(checkpoint.with_name("training.json")) == row["training_receipt_sha256"]
        receipt(str(checkpoint.with_name("training.json").relative_to(root)))
        add(checkpoint)
    review = receipt("review/review_manifest.json")
    assert set(review["sessions"]) == expected
    roles = set()
    match = re.compile(r'<script id="dataset" type="application/json">(.*?)</script>', re.S)
    for sid, row in review["sessions"].items():
        folder = root / "review" / sid
        assert row["exact_index_exports_verified"]
        for name, known in row["viewer_sha256"].items():
            path = folder / name
            assert digest(path) == known
            if not name.startswith(PREFIX):
                continue
            payload = json.loads(match.search(path.read_text())[1])[sid]["v7"]
            assert set(payload["views"]) == set(ARMS)
            if name.endswith("_actor.html") or not row["reference_available"]:
                assert "offline" not in payload and all("offline" not in r for r in payload["views"].values())
            else:
                assert "offline" in payload and "identity" in payload["offline"]
        assert len(row["numerical_sha256"]) == 9
        for name, known in row["numerical_sha256"].items():
            assert digest(folder / name) == known
        browser = folder / "viewer_test.json"
        if browser.is_file():
            receipt_ = json.loads(browser.read_text())
            assert receipt_["native_browser_webgl"] and receipt_["loaded_through_index"]
            assert receipt_["actor"]["glError"] == 0 and receipt_["side_by_side_loaded"]
            assert bool(receipt_["evaluator"]) and row["role"] not in roles
            for name, known in receipt_["html_sha256"].items():
                assert row["viewer_sha256"][name] == known
            roles.add(row["role"])
    assert roles == {"calibration", "historical", "fresh"}
    assert digest(root / "review/index_actor.html") == review["index_actor_sha256"]
    assert digest(root / "review/index.html") == review["index_evaluator_sha256"]
    for path in (root / "review").rglob("*"):
        if path.is_file():
            add(path)
    for glob in ("*.log", "batches/*.tsv", "batches/replacement-*.json", "batches/replacement-*.sha256",
                 "regression.txt", "slurm_accounting.psv", "verify_replay.py", "resume_replay.sh",
                 "resume_browser.sh",
                 "REPRODUCE.md", "package_v111.py", "merge_replacements.py"):
        for path in root.glob(glob):
            add(path)
    files["REPORT.md"] = checkout / "docs/research/PHASE1_MODEL_B_V11_1_REPORT.md"
    protocol = checkout / "experiments/multi_anatomy/stage1_model_b_v11_1/protocol.json"
    files["protocol.json"] = protocol
    files["tests/test_stage1_landmark_v111.py"] = checkout / "tests/test_stage1_landmark_v111.py"
    files["tests/stage1_model_b_v7_browser.mjs"] = checkout / "tests/stage1_model_b_v7_browser.mjs"
    hashes = {name: digest(path) for name, path in files.items()}
    archive = root / "MODEL_B_V11_1_REVIEW.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=3) as zip_file:
        for name, path in sorted(files.items()):
            zip_file.write(path, name)
        zip_file.writestr("SHA256SUMS", "".join(f"{h}  {name}\n" for name, h in sorted(hashes.items())))
    with ZipFile(archive) as zip_file:
        assert zip_file.testzip() is None
        for name, h in hashes.items():
            with zip_file.open(name) as stream:
                observed = sha256()
                for block in iter(lambda: stream.read(4 << 20), b""):
                    observed.update(block)
            assert observed.hexdigest() == h
    content_hash = digest(archive)
    archive.with_suffix(".zip.sha256").write_text(f"{content_hash}  {archive.name}\n")
    outcome = {"archive": str(archive), "archive_bytes": archive.stat().st_size, "sha256": content_hash,
               "calibration_selected": selection["selected"], "reference": verdict["reference"],
               "passed": verdict["passed"], "fresh_references_opened": verdict["references_opened"],
               "fresh_anatomies": len(verdict["fresh_anatomies"]), "viewer_anatomies": len(expected),
               "reference_receipt_sha256": digest(root / "confirmation.json"), "browser_verified_roles": sorted(roles),
               "clinical_validation": "NOT_ESTABLISHED"}
    protocol.with_name("outcome.json").write_text(json.dumps(outcome, indent=2) + "\n")
    print(json.dumps(outcome, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--checkout", type=Path)
    args = parser.parse_args()
    package(args.root, args.checkout or args.root / "checkout")
