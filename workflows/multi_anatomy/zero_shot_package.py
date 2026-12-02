"""Package reviewed zero-shot evidence and references to the full dataset."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def file_hash(path):
    sha = hashlib.sha256()
    with path.open("rb") as data:
        for chunk in iter(lambda: data.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def selection(study, results):
    for name in ("REPORT.md", "FINAL_STATUS.txt", "jobs.txt", "slurm_accounting.psv", "regression.log",
                 "historical_parity/prediction_seal.json",
                 "SUBMIT.sh", "SUBMIT_CONTINUATION.sh", "SUBMIT_SCORE.sh", "SUBMIT_FINAL_CHAIN.sh",
                 "REPRODUCE.sh"):
        path = study / name
        yield path
    for name in ("zero_shot_results.json", "dataset_manifest.json", "historical_smoke_replay.json",
                 "visual_verification.json", "integrity_and_error_audit.json"):
        path = results / name
        yield path
    yield from (results / "figures").glob("*")
    yield from (study / "source_review").rglob("*.*")
    for case in ("s1082", "s1365", "s0058"):
        yield study / case / "survey.json"
        for name in ("reference.npz", "reference_and_geometry.json", "protocol.json", "guidance.yaml",
                     "primary_manifest.json", "primary_manifest.sha256", "survey_summary.json",
                     "capture/capture_summary.json", "capture/attempts.jsonl", "inference/prediction_seal.json"):
            for folder in (study / case, study / case / "continuation", study / case / "conservative"):
                path = folder / name
                if path.is_file() and not path.is_symlink():
                    yield path
        for name in ("case_results.json", "scored_frames.csv"):
            path = results / case / name
            yield path
        for name in ("continuation", "conservative"):
            path = study / case / name / "recovery.json"
            if path.is_file():
                yield path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "results", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(set(selection(args.study, args.results)))
    checks = {str(path.relative_to(args.study)): file_hash(path) for path in paths}
    manifests = "SHA256SUMS"
    with ZipFile(args.output.with_suffix(".tmp"), "x", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in paths:
            archive.write(path, str(path.relative_to(args.study)))
        archive.writestr(manifests, "".join(f"{sha}  {name}\n" for name, sha in checks.items()))
    with ZipFile(args.output.with_suffix(".tmp")) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(checks) + 1:
            raise RuntimeError("Compact review archive CRC or entry count failed")
        for name, sha in checks.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != sha:
                raise ValueError(f"Review archive payload hash failed: {name}")
    args.output.with_suffix(".tmp").rename(args.output)
    print(args.output, len(checks), args.output.stat().st_size, file_hash(args.output))


if __name__ == "__main__":
    main()
