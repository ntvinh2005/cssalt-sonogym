"""Verify approved anatomy roles and rebuild frozen measured actors where required."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v112_graph import build_graph, predict
from .stage1_landmark_v112_run import PROTOCOL as GRAPH_PROTOCOL, inputs, refined
from .stage1_landmark_v12_train import load_joint, prediction
from .stage1_landmark_v13_data import ARMS, reference_data, source
from .stage1_landmark_v131_data import scenes as old_scenes

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v13_4b/protocol.json")
FIELDS = ("xyz_mm", "vertex_index", "semantic", "probability", "membership", "decoder_eligible")
SOURCE_ROLE = {"D16": "training", "D12-Graph": "historical", "calibration": "calibration",
               "retrospective": "fresh"}


def archive(root):
    return root/"stage1-model-b-v13-4a-20261207"


def layout(root):
    data, previous, v12 = source(root)
    old = sealed(v12/"roles.json")["roles"]
    partitions = sealed(data/"partitions.json")
    groups = {"D16": old["D16-Core"], "D12-Graph": old["D12-Graph"],
              "calibration": old["calibration"], "retrospective": old["retrospective"]}
    expected = [(16, set(partitions["D16"])), (12, set(partitions["held"])), (4, set(partitions["calibration"]))]
    for group, (size, members) in zip(groups.values(), expected):
        if len(group) != size or set(group) != members:
            raise ValueError("V10.1 and V12 source partitions disagree")
    all_ids = [sid for ids in groups.values() for sid in ids]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Duplicated or overlapping anatomies")
    return groups


def fold_members(ids, groups, seed, count):
    blocks = [[] for _ in range(count)]
    for group in ("D16", "D12-Graph"):
        ordered = sorted(set(ids) & set(groups[group]), key=lambda s: sha256(f"{seed}/{s}".encode()).digest())
        for index, sid in enumerate(ordered):
            blocks[index % count].append(sid)
    return [{"fit": sorted(set(ids)-set(held)), "validation": sorted(held)} for held in blocks]


def source_item(item, role):
    sid, row, scene, actors, src, bundle, split, _ = item
    return sid, row, scene, actors, (src, bundle, scene, split, SOURCE_ROLE[role], None)


def original_development(root, role):
    if role not in ("D16", "D12-Graph"):
        raise ValueError("Development loader received an evaluation role")
    allowed = set(layout(root)[role])
    data, previous, _ = source(root)
    freeze = sealed(previous/f"{SOURCE_ROLE[role]}_predictions.json")
    if set(freeze["case_receipts"]) != allowed:
        raise ValueError("Prediction source does not match authorized anatomy IDs")
    for item in inputs(data, previous, SOURCE_ROLE[role]):
        if item[0] not in allowed:
            raise ValueError("Unexpected anatomy in upstream source")
        yield source_item(item, role)


def cache_case(out, sid, actor):
    return emit(out/"input"/sid/f"{actor[0]}.npz", **{k: actor[1][k] for k in FIELDS})


def verify_cloud(scene, actor):
    np.testing.assert_array_equal(actor["xyz_mm"], scene["xyz"])
    np.testing.assert_array_equal(actor["vertex_index"], scene["vertex_index"])
    if len(np.unique(actor["vertex_index"])) != len(actor["vertex_index"]) or not np.isfinite(actor["xyz_mm"]).all():
        raise ValueError("Invalid original measured geometry or duplicate indices")


def prepare(root, out, shard):
    torch.set_num_threads(1)
    groups = layout(root)
    _, _, v12 = source(root)
    lock = sealed(v12/"selection.json")
    check(v12/"roles.json", lock["roles_sha256"])
    check(v12/"Graph-Hard.json", lock["Graph-Hard_sha256"])
    if not lock["target_views_used"]:
        raise ValueError("The requested R2 arm uses the targeted V12 release")
    for name, digest in lock["actor_code_sha256"].items():
        check(Path(name), digest)
    graph_path = v12/"heads/hard.npz"
    cp = v12/"joint/JH/checkpoints/J1/checkpoint.pt"
    check(graph_path, lock["trained_heads"]["hard"])
    check(cp, lock["checkpoints"]["JH"])
    graph_head = npz(graph_path)
    model = load_joint(cp, torch.device("cpu"))
    config = read_json(GRAPH_PROTOCOL)
    d16 = root/"stage1-model-b-v13-1-20261207"
    old_jh = sealed(d16/"fitting_actor.json")
    if old_jh["checkpoint_sha256"] != lock["checkpoints"]["JH"]:
        raise ValueError("D16 JH checkpoint lineage differs")
    # Verify the current frozen graph procedure on the already-authorized archived calibration actor.
    if shard == 0:
        data, previous, _ = source(root)
        for sid, _, _, upstream, *_ in inputs(data, previous, "calibration"):
            if sid != groups["calibration"][0]:
                continue
            check(v12/"eval/calibration"/sid/"R2.npz", lock["calibration_actor"][sid]["R2"])
            old = npz(v12/"eval/calibration"/sid/"R2.npz")
            base = upstream["J0"]
            graph = build_graph(base, config["graph"])
            replay, _ = refined(base, graph, predict(graph, graph_head), config["partition"], True)
            for k in FIELDS:
                np.testing.assert_array_equal(old[k], replay[k])
            receipt(out/"R2_replay.json", {"anatomy": sid, "fields": FIELDS, "exact": True,
                "archive_sha256": lock["calibration_actor"][sid]["R2"],
                "head_sha256": lock["trained_heads"]["hard"]})
            break
    for role in ("D16", "D12-Graph"):
        selected = set(groups[role][shard::2])
        for item in original_development(root, role):
            sid, row, scene, upstream, args = item
            if sid not in selected:
                continue
            destination = out/"input"/sid/"source.json"
            if destination.exists():
                card = sealed(destination)
                for arm, digest in card["actors"].items():
                    check(destination.with_name(f"{arm}.npz"), digest)
                continue
            base = upstream["J0"]
            graph = build_graph(base, config["graph"])
            r2, _ = refined(base, graph, predict(graph, graph_head), config["partition"], True)
            if role == "D16":
                path = d16/"fitting_actor"/f"{sid}.npz"
                check(path, old_jh["predictions"][sid])
                jh = npz(path)
            else:
                jh = prediction(scene, args[3], model, torch.device("cpu"))
            actors = {"A0": upstream["A0"], "J0": base, "JH": jh, "R2": r2}
            for actor in actors.values():
                verify_cloud(scene, actor)
            manifest = {arm: cache_case(out, sid, (arm, actor)) for arm, actor in actors.items()}
            receipt(destination, {"anatomy": sid, "source_role": role, "vertex_count": len(scene["xyz"]),
                "geometry_sha256": sha256(scene["xyz"].tobytes()+scene["vertex_index"].tobytes()).hexdigest(),
                "model_a_cloud_sha256": row["cloud_sha256"], "actors": manifest,
                "jh_source": "sealed V13.1" if role == "D16" else "frozen JH decoder replay",
                "jh_sha256": lock["checkpoints"]["JH"], "r2_source": "frozen V12 hard-head graph replay",
                "r2_head_sha256": lock["trained_heads"]["hard"], "coordinate_frame": "original actor mm",
                "source_prediction_role": SOURCE_ROLE[role]})
            print("Verified frozen actors", role, sid, len(scene["xyz"]), flush=True)


def inventory(root, out):
    groups = layout(root)
    sources = {}
    identities = set()
    ids = sum([groups["D16"], groups["D12-Graph"]], [])
    cards = []
    for sid in ids:
        path = out/"input"/sid/"source.json"
        card = sealed(path)
        if card["anatomy"] != sid or card["geometry_sha256"] in identities or set(card["actors"]) != set(ARMS):
            raise ValueError("Non-unique or incompatible measured development scene")
        identities.add(card["geometry_sha256"])
        for arm, digest in card["actors"].items():
            check(path.with_name(f"{arm}.npz"), digest)
        cards.append(card)
        sources[str(path)] = file_sha256(path)
    data, previous, v12 = source(root)
    for path in (data/"partitions.json", data/"source.json", previous/"training_predictions.json",
                 previous/"historical_predictions.json", previous/"models.json", v12/"roles.json",
                 v12/"selection.json", v12/"Graph-Hard.json", out/"R2_replay.json"):
        sealed(path)
        sources[str(path)] = file_sha256(path)
    cfg = read_json(PROTOCOL)
    folds = fold_members(ids, groups, cfg["fold_seed"], cfg["folds"])
    if any(len(f["validation"]) != 7 or len(f["fit"]) != 21 for f in folds):
        raise ValueError("Incomplete D28 fold design")
    receipt(out/"inventory.json", {"groups": groups, "actors": cards, "sources": sources, "folds": folds,
        "policy_sha256": file_sha256(PROTOCOL), "reserved_or_unused_access": False,
        "limitations": {"D16": "upstream fitting exposure", "D12-Graph": "V12 affinity development exposure",
                        "scope": "numbering cross-validation on frozen upstream representations"}})
    print("Frozen D28", {r:len(v) for r,v in groups.items()}, flush=True)


def development(root, out, ids, *, references=False):
    selected = set(ids)
    authorized = sealed(out/"inventory.json")
    permitted = set(authorized["groups"]["D16"]+authorized["groups"]["D12-Graph"])
    if not selected <= permitted:
        raise PermissionError("Numbering development loader received unauthorized IDs")
    for role in ("D16", "D12-Graph"):
        for item in original_development(root, role):
            sid, row, scene, _, args = item
            if sid not in selected:
                continue
            path = out/"input"/sid/"source.json"
            check(path, authorized["sources"][str(path)])
            card = sealed(path)
            actors = {}
            for arm, digest in card["actors"].items():
                p = path.with_name(f"{arm}.npz")
                check(p, digest)
                actors[arm] = npz(p)
                verify_cloud(scene, actors[arm])
            yield (sid, row, scene, actors, args), reference_data(args) if references else None


def historical(root, out, role):
    if role not in ("calibration", "retrospective"):
        raise PermissionError("Cannot access a different evaluation cohort")
    allowed = set(sealed(out/"inventory.json")["groups"][role])
    known = set(layout(root)[role])
    if allowed != known:
        raise ValueError("Evaluation roles differ from verified prior exposure")
    for item in old_scenes(root, root/"stage1-model-b-v13-1-20261207", role):
        if item[0] not in allowed:
            raise ValueError("Unexpected calibration or retrospective anatomy")
        yield item


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "inventory"))
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--shard", type=int, choices=range(2), default=0)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.root, args.out, args.shard)
    else:
        inventory(args.root, args.out)
