"""Reproduce the disjoint P2 transfer error counts from sealed actor outputs."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from experiments.multi_anatomy.stage1_v39.structure.archives import verified_arrays
from experiments.multi_anatomy.stage1_v40.integration.retrospective_p2.run import V17

from ..simulation.score import evidence, tally
from .retrospective import POLICIES, old_artifact, read


FIELDS = ("den", "joint", "missing", "part_error", "side_error", "wrong_level",
          "unnumbered_after_part_side", "gained", "damaged", "retained")
METHODS = ("v4_a", "wide_replay", "mixed_f")


def measured(result, archive, fold, case, policy, method):
    if method == "v4_a":
        source = archive / "p2" / method / "-1" / case / policy
        record = read(source / "complete.json")
    else:
        parent = result / "p2" / method / fold / case
        source = parent / policy
        record = read(parent / "complete.json")["outputs"][policy]
    actor, _ = old_artifact("p2", source, record)
    return {**actor, "part": actor["semantic"], "xyz": actor["xyz_mm"]}


def breakdown(result, archive, historical):
    with (result / "p2_private.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    scopes = {(r["fold"], r["case"]) for r in rows}
    out = {}
    for policy in POLICIES:
        totals = {k: Counter() for k in (*METHODS, "mixed_f_minus_wide")}
        for fold, case in sorted(scopes):
            ref, _ = verified_arrays(historical / V17 / "evaluation" / f"{case}.npz", "reference_sha256")
            obs = {m: measured(result, archive, fold, case, policy, m) for m in METHODS}
            base_a = obs["v4_a"]
            base_w = obs["wide_replay"]
            archive_base = evidence(base_a, base_a["level"], ref)
            pair_base = evidence(base_w, base_w["level"], ref)
            for method, actor in obs.items():
                totals[method].update(tally(actor, actor["level"], ref, archive_base)[0]["lumbar"])
            mix = obs["mixed_f"]
            totals["mixed_f_minus_wide"].update(tally(mix, mix["level"], ref, pair_base)[0]["lumbar"])
        out[policy] = {k: {field: values[field] for field in FIELDS} for k, values in totals.items()}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for label in ("result", "archive", "historical"):
        p.add_argument("--" + label, type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(breakdown(args.result, args.archive, args.historical), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
