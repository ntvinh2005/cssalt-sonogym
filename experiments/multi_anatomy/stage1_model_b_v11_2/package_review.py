"""Verify exact-index and viewer receipts before packaging the V11.2 release."""

import json
import re
import sys
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ARMS = {"A0", "B0", "J0", "B1", "J1", "B2", "J2"}


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sealed(path):
    stamp, filename = path.with_suffix(".sha256").read_text().split()
    if stamp != digest(path) or filename != path.name:
        raise ValueError(f"Invalid SHA-256 receipt: {path}")
    return json.loads(path.read_text())


def package(out):
    files = {}

    def include(path):
        files[str(path.relative_to(out))] = path

    def report(path):
        p = out / path
        include(p)
        include(p.with_suffix(".sha256"))
        return sealed(p)

    source = report("source_audit.json")
    selection = report("selection.json")
    for k in ("B0", "J0"):
        for suffix in ("affinity", "supervision", "calibration-oracle", "training-oracle"):
            report(f"{k}/{suffix}.json")
        weights = out / k / "affinity.npz"
        assert digest(weights) == selection["models"][k]
        include(weights)
    for role in ("training", "calibration", "historical", "fresh"):
        metrics = report(f"{role}.json")
        assert set(metrics["arms"]) == ARMS
        assert set(metrics["sessions"]) == set(source["verified_actor_manifests"][role]["cases"])
        if role in ("historical", "fresh"):
            frozen = report(f"{role}-predictions.json")
            assert metrics["prediction_sha256"] == digest(out / f"{role}-predictions.json")
            assert frozen["selection_sha256"] == digest(out / "selection.json")
    for role in ("calibration", "historical", "fresh"):
        for rep in ("B0", "J0"):
            for path in (out / rep / role).glob("*-operations.json"):
                report(str(path.relative_to(out)))
    view = report("review/review_manifest.json")
    assert len(view["sessions"]) == 28
    assert sum(q["vertices"] for q in view["sessions"].values()) == 355175
    browser_roles = set()
    pattern = re.compile(r'<script id="dataset" type="application/json">(.*?)</script>', re.S)
    for sid, q in view["sessions"].items():
        folder = out / "review" / sid
        assert q["exact_index_exports_verified"] and len(q["numerical_sha256"]) == 21
        for name, stamp in q["numerical_sha256"].items():
            assert digest(folder / name) == stamp
        for name, h in q["viewer_sha256"].items():
            path = folder / name
            assert digest(path) == h
            if name.startswith("comparison"):
                continue
            payload = json.loads(pattern.search(path.read_text())[1])[sid]["v7"]
            assert set(payload["views"]) == ARMS
            if name.endswith("_actor.html"):
                assert "offline" not in payload and all("offline" not in v for v in payload["views"].values())
            else:
                assert "identity" in payload["offline"] and all("offline" in v for v in payload["views"].values())
        browser = folder / "viewer_test.json"
        if browser.is_file():
            record = json.loads(browser.read_text())
            assert record["native_browser_webgl"] and record["loaded_through_index"] and record["side_by_side_loaded"]
            assert record["actor"]["glError"] == 0 and record["evaluator"]
            assert all(q["viewer_sha256"][name] == h for name, h in record["html_sha256"].items())
            browser_roles.add(q["role"])
    assert browser_roles == {"calibration", "fresh", "historical"}
    for key, filename in (("actor", "index_actor.html"), ("evaluator", "index.html")):
        assert digest(out / "review" / filename) == view[f"{key}_index_sha256"]
    for p in (out / "review").rglob("*"):
        if p.is_file():
            include(p)
    for pattern in ("*.log", "regression.txt", "slurm_accounting.psv"):
        for p in out.glob(pattern):
            include(p)
    doc = Path("docs/research/PHASE1_MODEL_B_V11_2_REPORT.md")
    config = Path(__file__).resolve().parent
    files["REPORT.md"] = doc
    for name in ("protocol.json", "REPRODUCE.md", "package_review.py"):
        files[name] = config / name
    for name in ("test_stage1_landmark_v112.py", "stage1_model_b_v7_browser.mjs"):
        files[f"tests/{name}"] = Path("tests") / name
    files["hpg/jobs/stage1_landmark_v112.sbatch"] = Path("hpg/jobs/stage1_landmark_v112.sbatch")
    hashes = {name: digest(path) for name, path in files.items()}
    archive = out / "MODEL_B_V11_2_REVIEW.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=3) as z:
        for name, path in sorted(files.items()):
            z.write(path, name)
        z.writestr("SHA256SUMS", "".join(f"{h}  {name}\n" for name, h in sorted(hashes.items())))
    with ZipFile(archive) as z:
        assert z.testzip() is None
        for name, expected in hashes.items():
            h = sha256()
            with z.open(name) as stream:
                for block in iter(lambda: stream.read(4 << 20), b""):
                    h.update(block)
            assert h.hexdigest() == expected
    stamp = digest(archive)
    archive.with_suffix(".zip.sha256").write_text(f"{stamp}  {archive.name}\n")
    outcome = {"archive": str(archive), "bytes": archive.stat().st_size, "sha256": stamp, "verified_entries": len(hashes),
               "reviewed_anatomies": len(view["sessions"]), "verified_browser_cohorts": sorted(browser_roles),
               "calibration_selected": selection["selected"], "retrospective_roles": ["historical", "fresh"],
               "clinical_validation": "NOT_ESTABLISHED"}
    (config / "outcome.json").write_text(json.dumps(outcome, indent=2) + "\n")
    print(json.dumps(outcome, indent=2))


if __name__ == "__main__":
    package(Path(sys.argv[1]))
