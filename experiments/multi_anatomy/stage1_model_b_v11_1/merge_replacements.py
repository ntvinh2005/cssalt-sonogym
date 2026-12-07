"""Consolidate completed worker replacement receipts before model inference."""

import json
from hashlib import sha256
from pathlib import Path
import sys

root = Path(sys.argv[1])


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sealed(path):
    expected, name = path.with_suffix(".sha256").read_text().split()
    if name != path.name or digest(path) != expected:
        raise ValueError(f"Invalid receipt {path}")
    return json.loads(path.read_text())


plan_path = root / "confirmation_plan.json"
plan = sealed(plan_path)
path = root / "replacements.json"
by_original = {}
for ledger in [path, *sorted((root / "batches").glob("replacement-*.json"))]:
    if not ledger.exists():
        continue
    receipt = sealed(ledger)
    if receipt["confirmation_plan_sha256"] != digest(plan_path):
        raise ValueError(f"Replacement ledger differs from the agreed source cohort: {ledger}")
    for row in receipt["substitutions"]:
        prior = by_original.setdefault(row["original"], row)
        if prior != row:
            raise ValueError("Parallel workers activated two replacements for one assignment")
records = [by_original[sid] for sid in plan["initial"] if sid in by_original]
swap = {row["original"]: row["replacement"] for row in records}
roles = [swap.get(sid, sid) for sid in plan["initial"]]
if len(set(roles)) != len(roles):
    raise ValueError("A replacement appears twice in the fresh cohort")
for row in records:
    if not any(row["original"] in stratum["initial"] and row["replacement"] in stratum["replacements"]
               for stratum in plan["strata"]):
        raise ValueError(f"Replacement outside its initial source stratum: {row}")
    for file, expected in row["failure_receipts"].items():
        if digest(Path(file)) != expected:
            raise ValueError(f"Acquisition evidence changed: {file}")
for sid in roles:
    sealed(root / "cases" / sid / "actor_release.json")
    ref_check = root / "privileged" / "held" / "studies" / f"{sid}.sha256"
    if not ref_check.is_file():
        raise ValueError(f"Reference-generation receipt has not completed: {sid}")
if records:
    row = {"confirmation_plan_sha256": digest(plan_path), "substitutions": records}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)
    path.with_suffix(".sha256").write_text(f"{digest(path)}  {path.name}\n")
print("Finalized fresh cohort", " ".join(roles))
