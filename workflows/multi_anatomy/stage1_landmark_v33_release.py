"""Collect compact V33 receipts and publish tables without model weights or CT volumes."""

import argparse
from pathlib import Path
from shutil import copy2

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import sealed
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v81_data import receipt


PREFIX = "PHASE1_MODEL_B_V33_"
PUBLISHED = {
    "V32_TRANSVERSE": "acquisition/v32_transverse.csv",
    "DIRECT_ORIENTATION": "acquisition/direct_orientation.csv",
    "ROTATION_ORIENTATION": "acquisition/rotation_orientation.csv",
    "INFORMATION": "acquisition/information-summary.csv",
    "LEARNED_READOUT": "acquisition/learned_readout/information-summary.csv",
    "LEARNED_READOUT_PER_ANATOMY": "acquisition/learned_readout/information-case.csv",
    "ASSETS": "dataset/asset_inventory.csv",
    "HARD_DATA": "dataset/hard_examples.csv",
    "TRAINING_UTILITIES": "nested/utilities-fitting.csv",
    "VALIDATION_UTILITIES": "nested/utilities-validation.csv",
    "HELD_UTILITIES": "nested/utilities-held.csv",
    "PER_ANATOMY": "nested/evaluation-held.csv",
    "VALIDATION": "nested/evaluation-validation.csv",
    "PRESERVATION": "nested/actual-preservation.csv",
    "CAPACITY": "nested/capacity-expanded.csv",
    "SEQUENCE": "nested/sequence-natural.csv",
}
RECEIPTS = (
    "acquisition/capture_plan.json", "acquisition/engineering.json", "acquisition/information.json",
    "acquisition/learned_readout/engineering.json", "acquisition/learned_readout/information.json",
    "dataset/asset_decision.json", "dataset/training_gate.json",
    "nested/plan.json", "nested/selector.json", "nested/decision_lock.json", "nested/capacity.json",
    "nested/results-validation.json", "nested/results-held.json", "nested/sequence.json",
    "nested/actual_preservation.json", "review/manifest.json",
)
ROUTE_RECEIPTS = ("plan.json", "decoder.json", "graph.json", "candidate_seal.json",
                  "fits-b/E3/training.json", "fits-b/E3/history.json")


def copy_receipt(source, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    copy2(source, output)
    stamp = source.with_suffix(".sha256")
    if stamp.exists():
        copy2(stamp, output.with_suffix(".sha256"))


def run(out, docs, receipts=None):
    dest = receipts or out/"release_receipts"
    dest.mkdir(parents=True, exist_ok=True)
    docs.mkdir(parents=True, exist_ok=True)
    plan = sealed(out/"nested/plan.json")
    routes = []
    paths = set(RECEIPTS) | set(PUBLISHED.values())
    for route, split in plan["routes"].items():
        base = out/"nested"/route
        route_paths = [*ROUTE_RECEIPTS, f"fits/{route}/A2/seal.json", f"fits/{route}/A2/history.json"]
        paths.update(f"nested/{route}/{name}" for name in route_paths)
        a = base/f"fits/{route}/A2/seal.json"
        b = base/"fits-b/E3/training.json"
        model_a = sealed(a) if a.exists() else {}
        model_b = sealed(b) if b.exists() else {}
        routes.append({"route": route, "anatomies_fit": len(split["fit"]), "anatomies_excluded": len(split["targets"]),
                       "fit": "|".join(split["fit"]), "targets": "|".join(split["targets"]),
                       "A_sha256": model_a.get("checkpoint"), "A_updates": model_a.get("updates"),
                       "A_frame_exposures": model_a.get("examples_processed"), "A_seconds": model_a.get("seconds"),
                       "B_sha256": model_b.get("checkpoint"), "B_updates": model_b.get("updates"),
                       "B_seconds": model_b.get("seconds"),
                       **{f"B_{k}": v for k,v in model_b.get("exposure",{}).get("D1",{}).items()}})
    write_csv(docs/f"{PREFIX}LINEAGE.csv", routes)
    for case in sealed(out/"acquisition/capture_plan.json")["entries"]:
        capture = f"acquisition/full/{case['case']}/{case['arm']}"
        paths.add(f"{capture}/summary.json")
        paths.update(str(f.relative_to(out)) for f in (out/capture/"public").iterdir() if f.is_file())
        if case["arm"] == "rotation":
            paths.add(f"acquisition/full/{case['case']}/rotation/raster_commands.jsonl")
    if (out/"nested/results-held.json").exists():
        rows = []
        for role in ("validation", "held"):
            rows.extend({"scope": f"fold 2 {role}", "configuration": configuration, **metrics}
                        for configuration, metrics in sealed(out/f"nested/results-{role}.json").items())
        write_csv(docs/f"{PREFIX}COHORT.csv", rows)
    for tag, relative in PUBLISHED.items():
        if (out/relative).exists():
            (docs/f"{PREFIX}{tag}.csv").write_text((out/relative).read_text())
    for tag in ("LINEAGE", "COHORT"):
        table = docs/f"{PREFIX}{tag}.csv"
        if table.exists():
            table.write_text(table.read_text())
    audit = {}
    for file in sorted(paths):
        source = out/file
        if source.is_file():
            copy_receipt(source, dest/file)
            audit[file] = file_sha256(source)
    receipt(dest/"manifest.json", {"files": audit, "planned_records_absent": sorted(paths-set(audit))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("docs", type=Path)
    parser.add_argument("--receipts", type=Path)
    args = parser.parse_args()
    run(args.out, args.docs, args.receipts)
