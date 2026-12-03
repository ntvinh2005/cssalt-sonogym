"""Compare the legacy scan coordinate with the fresh acquisition snapshot."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def stats(values):
    values = np.asarray(values)
    return {
        "count": len(values),
        "median_mm": float(np.median(values)) if values.size else None,
        "p90_mm": float(np.quantile(values, .9)) if values.size else None,
        "maximum_mm": float(np.max(values)) if values.size else None,
        "at_least_2_mm": int(np.count_nonzero(values >= 2.0)),
        "at_least_5_mm": int(np.count_nonzero(values >= 5.0)),
        "within_0_001_mm": int(np.count_nonzero(values <= .001)),
    }


def audit(root, contact_offset_m):
    cohort_same, cohort_previous = defaultdict(list), defaultdict(list)
    sessions = []
    for path in sorted(root.glob("*/*/public/frames.jsonl")):
        session = path.parent.parent
        public = rows(path)
        private = rows(session / "privileged/annotations.jsonl")
        if not public or len(public) != len(private) or any(
            a["frame_sha256"] != b["frame_sha256"] or a["frame_sequence"] != b["frame_sequence"]
            for a, b in zip(public, private)
        ):
            raise ValueError(f"public and private frame identity mismatch in {session.name}")
        position = np.array([r["human_to_ee_position_m"] for r in private])
        orientation = np.array([r["human_to_ee_rotation_columns"] for r in private])
        live = (position + contact_offset_m * orientation[:, :, 2])[:, (0, 2)] * 1000.0
        legacy = np.array([r["realized_pose_index"][:2] for r in private]) * 1.5
        relative = np.array([r["relative_position_home_mm"] for r in public])
        if not np.allclose(relative, legacy - legacy[0], rtol=0, atol=.001):
            raise ValueError(f"saved public odometry differs from legacy pose deltas in {session.name}")
        same_frame = np.linalg.norm(live - legacy, axis=1)
        is_consecutive = np.diff([r["producer_sequence"] for r in public]) == 1
        previous_frame = np.linalg.norm(live[:-1] - legacy[1:], axis=1)[is_consecutive]
        patient = session.parent.name
        partition = public[0]["split"]
        for key in ("all", partition, patient):
            cohort_same[key].extend(same_frame)
            cohort_previous[key].extend(previous_frame)
        sessions.append({"patient": patient, "partition": partition, "session": session.name,
                         "same_frame": stats(same_frame), "previous_consecutive_frame": stats(previous_frame)})
    return {
        "scope": "Offline diagnostic. Archived scores, actor inputs, and prediction seals are preserved.",
        "contact_offset_m": contact_offset_m,
        "contact_offset_source": "US_slicer.US_Slicer height and GTDiscreteMotionGenerator.US_height",
        "coordinate": "Human-frame lateral and longitudinal contact position in mm",
        "same_frame": {key: stats(values) for key, values in sorted(cohort_same.items())},
        "previous_consecutive_frame": {key: stats(values) for key, values in sorted(cohort_previous.items())},
        "sessions": sessions,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("acquisition_root", type=Path)
    parser.add_argument("output_json", type=Path)
    parser.add_argument("--contact-offset-m", type=float, required=True)
    args = parser.parse_args()
    result = audit(args.acquisition_root, args.contact_offset_m)
    args.output_json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["same_frame"]["all"], indent=2))
