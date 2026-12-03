"""Compare historical and reproduced Phase 1 results and write a replay receipt."""

import argparse
import hashlib
import json
from pathlib import Path


def compare(archive, output):
    deltas = []
    mismatches = []

    def walk(expected, observed, path):
        if type(expected) != type(observed):
            mismatches.append(path)
        elif isinstance(expected, dict) and expected.keys() == observed.keys():
            for key in expected:
                walk(expected[key], observed[key], path + (key,))
        elif isinstance(expected, list) and len(expected) == len(observed):
            for idx, (left, right) in enumerate(zip(expected, observed)):
                walk(left, right, path + (idx,))
        elif expected != observed:
            if isinstance(expected, float) and path[-1] in ("score", "selected_event_score"):
                deltas.append(abs(expected - observed))
            else:
                mismatches.append(path)

    reproductions = {}
    for name in ("actor_results", "evaluation_report"):
        sealed = [folder / f"{name}.json" for folder in (archive / "results", output)]
        blobs = [path.read_bytes() for path in sealed]
        receipts = [path.with_suffix(".sha256").read_text().split()[0] for path in sealed]
        assert receipts == [hashlib.sha256(blob).hexdigest() for blob in blobs]
        reports = [json.loads(blob) for blob in blobs]
        reproductions[name] = reports[1]
        metadata = ("elapsed_seconds", "actor_result_sha256") if name == "evaluation_report" else ("elapsed_seconds",)
        body = [{k: v for k, v in report.items() if k not in metadata} for report in reports]
        walk(*body, (name,))
    maximum = max(deltas, default=0.0)
    result = {
        "schema": "stage1-baseline-reproduction-v1", "reference_job": 51213110,
        "baseline_reproduced": not mismatches and maximum <= 1e-14,
        "exact_except_run_metadata": not mismatches and not deltas,
        "probability_score_roundoff_count": len(deltas), "probability_score_max_abs_delta": maximum,
        "non_score_mismatches": mismatches, "frame_count": sum(s["frame_count"] for s in reproductions["actor_results"]["results"]),
        "checkpoint_sha256": reproductions["actor_results"]["bundle_sha256"],
        "metrics": reproductions["evaluation_report"]["metrics"],
    }
    (output / "baseline_reproduction_receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    paths = parser.parse_args()
    result = compare(paths.archive, paths.output)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["baseline_reproduced"] else 1)
