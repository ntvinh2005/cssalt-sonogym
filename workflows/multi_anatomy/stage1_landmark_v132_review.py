"""Review the sealed multi-track predictions on the original measured points."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256

from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v9_review import PREFIX
from .stage1_landmark_v101_review import index
from .stage1_landmark_v13_data import scenes
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v131_review import ROLE_CASES, actor_views, metadata, render_case, template as base_template
from .stage1_multilane_review import encode


TRACKS = ("TP-A", "TP-B", "SAP-A", "SAP-B", "SP")
EXPORT_RULES = ("B0", "V13.1", "B1", "B2", "B3", "B4", "B4/best")
REQUIRED_RULES = {*EXPORT_RULES, "B4/unbounded", "B4/ordinary", "B4/TP", "B4/SAP", "B4/TP-SAP"}
FLAG_PROPAGATED = 4
FLAG_OUTSIDE = 8
FLAG_BEST_ESTIMATE_MAP = 16
FLAG_UNCERTAIN_ASSIGNMENT = 32


def template():
    script = Path(__file__).with_name("stage1_landmark_v132_viewer.js").read_text()
    return base_template("V13.2", script + "\n")


def numerical_layers(pred, result, rule):
    absolute, relative, side, flags = maps(pred, result)
    membership = pred["membership"]
    for cluster in result["clusters"]:
        status = FLAG_PROPAGATED if cluster.get("propagated") else 0
        status |= FLAG_OUTSIDE if cluster.get("outside_scope") else 0
        if rule.endswith("/best") and cluster["level"]:
            status |= FLAG_BEST_ESTIMATE_MAP
            if cluster.get("uncertain"):
                status |= FLAG_UNCERTAIN_ASSIGNMENT
        if status:
            flags[membership == cluster["id"]] |= status
    return absolute, relative, side, flags


def positions_for_review(positions, locations):
    return [
        {"slot": p["slot"], "level": p.get("level"), "center": p.get("center"),
         "tracks": p.get("tracks", ()), "support": p.get("support", p.get("weight")),
         "missing_tracks": p.get("missing_tracks", ()), "contradictory": p.get("contradictory", ()),
         "duplicate_ids": p.get("duplicate_ids", ()), "members": p.get("members", ()),
         "vertices": [locations[k] for k in p.get("members", ()) if k in locations]}
        for p in positions if not p.get("latent")
    ]


def multitrack_metadata(pred, result, original_anchor, improved_anchor, origin, locations, labels):
    common = metadata(pred, result, original_anchor, improved_anchor, origin, locations, labels)
    membership = pred["membership"]
    tracks = {
        name: positions_for_review(result.get("tracks", {}).get(name, {}).get("positions", ()), locations)
        for name in TRACKS
    }
    positions = positions_for_review(result["positions"], locations)
    consensus = np.zeros(len(membership), np.uint8)
    for position in positions:
        support = position["support"]
        if support is not None:
            vertices = np.isin(membership, position["members"])
            consensus[vertices] = int(round(255 * float(np.clip(support, 0, 1))))
    confidence = np.zeros(len(membership), np.uint8)
    tracks_by_vertex = np.zeros(len(membership), np.uint8)
    for cluster in result["clusters"]:
        vertices = membership == cluster["id"]
        support = cluster.get("confidence", cluster.get("evidence"))
        if support is not None:
            confidence[vertices] = int(round(255 * float(np.clip(support, 0, 1))))
    for i, name in enumerate(TRACKS):
        members = [k for position in tracks[name] for k in position["members"]]
        tracks_by_vertex[np.isin(membership, members)] |= 1 << i
    common["bins"].update({"confidence": encode(confidence, "u1"), "consensus": encode(consensus, "u1"),
                          "tracks": encode(tracks_by_vertex, "u1")})
    common["consensus"] = {
        "tracks": tracks, "positions": positions,
        "forward": positions_for_review(result.get("forward", ()), locations),
        "backward": positions_for_review(result.get("backward", ()), locations),
        "latent": [{"slot": p["slot"], "level": p.get("level"), "reason": p.get("reason")}
                   for p in result.get("latent_positions", ())],
    }
    return common


def render(root, out):
    freeze_path = out/"actor_freeze.json"
    freeze = sealed(freeze_path)
    check(out/"selection.json", freeze["selection_sha256"])
    selection = sealed(out/"selection.json")
    oracles = sealed(out/"evaluator_oracles.json")
    page = template()
    rows = {}
    builder = partial(actor_views, required=REQUIRED_RULES, export_rules=EXPORT_RULES,
                      metadata_fn=multitrack_metadata, map_fn=numerical_layers)
    for role, total in ROLE_CASES.items():
        audit = sealed(out/f"observability_{role}.json")["cases"]
        cases = list(scenes(root, role))
        if len(cases) != total or {case[0] for case in cases} != set(audit):
            raise ValueError(f"The {role} observability audit does not match the review cohort")
        for item in cases:
            sid = item[0]
            rows[sid] = render_case(out, role, item, selection, freeze["actors"][sid], oracles[sid], page,
                                    actor_builder=builder, offline_context={"observability": audit[sid]["levels"]},
                                    version="V13.2")
    review = out/"review"
    receipt(review/"review_manifest.json",
            {"sessions": rows, "selection": selection, "actor_freeze_sha256": file_sha256(freeze_path),
             "map_flag_bits": {"duplicate": 1, "outlier": 2, "propagated": FLAG_PROPAGATED,
                               "outside_scope": FLAG_OUTSIDE, "best_estimate_map": FLAG_BEST_ESTIMATE_MAP,
                               "uncertain_best_estimate": FLAG_UNCERTAIN_ASSIGNMENT},
             "actor_index_sha256": index(review/"actor", rows, False, prefix=PREFIX, version="V13.2"),
             "evaluator_index_sha256": index(review/"evaluator", rows, True, prefix=PREFIX, version="V13.2")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    render(args.root, args.out)
