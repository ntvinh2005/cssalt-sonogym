"""Aggregate held physical surface ablations by anatomy."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .examples import f1
from .score import paired


def contrast(records, candidate, baseline, mode="context"):
    by_anatomy = defaultdict(list)
    rows = {}
    for item in records:
        key = tuple(item[k] for k in ("case","fold","seed","arm"))
        if key in rows:
            raise ValueError("Duplicate anatomy exposure")
        rows[key] = item["counts"]
    for (*scope, arm), scores in rows.items():
        if arm != candidate:
            continue
        comparison = rows.get((*scope,baseline))
        if comparison is None:
            continue
        if any(scores[k] != comparison[k] for k in ("references","positive_frames","known_none_rays")):
            raise ValueError("Candidate and control use different physical support")
        by_anatomy[scope[0]].append((f1(scores,mode),f1(comparison,mode)))
    if not by_anatomy:
        return None
    a,b = np.asarray([np.mean(v,axis=0) for v in by_anatomy.values()]).T
    return dict(candidate=float(a.mean()), baseline=float(b.mean()),
                anatomy_seed_pairs=sum(map(len,by_anatomy.values())), **paired(a-b))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args = parser.parse_args()
    records = json.loads(args.rows.read_text())
    outcome = {f"{a}_vs_{b}":contrast(records,a,b) for a,b in (("C","B"),("C","D"),("C","E"),("F","G"))}
    args.output.write_text(json.dumps(outcome,indent=2,sort_keys=True,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
