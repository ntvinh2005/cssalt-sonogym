"""Pinned expanded roster and private artifacts for the direct-mask study."""

from ..stage1_v44_1.common import *
from ..stage1_v44_1.prepare import pack, rec, source
from types import SimpleNamespace
import torch
import time

BASE = SHARED / "cssalt-sonogym-v44-1/artifacts/stage1-v44-1"
ROOT = Path("artifacts/stage1-v45")
CODE = Path(__file__).parent
SEED = 43043


def plan(f):
    bank, m = inventory()
    row = read(BASE / "canonical/expanded.json")[f]
    assert len(row["fit"]) == m["after"][f]
    assert not set(row["fit"]) & set(row["test"] + row["validation"])
    from ..stage1_v42.lineage.semantic import blocks

    return bank, m, row, blocks(row)


def label_geometry(case, bank):
    from workflows.multi_anatomy.stage1_model_a_v2_evaluate import (
        Geometry,
        anatomy_geometry,
        side_labels,
    )

    if case in bank.cases:
        return Geometry(
            DATA, case, bank.cases[case], arrays(bank._folder(case) / "rays.npz")
        )
    from workflows.multi_anatomy.stage1_multilane_actor import public_frames
    from workflows.multi_anatomy.stage1_multilane_clouds import image_points, stack

    src = source.V / "cases" / case
    ras = src / "acquisitions" / (case + "_raster")
    g = Geometry.__new__(Geometry)
    g.sim = source.nib.load(src / "packages" / case / "combined_label_map.nii.gz")
    g.seg = source.nib.load(V44 / "segments" / case / (case + ".nii.gz"))
    vol = np.asarray(g.sim.dataobj, dtype=np.uint8)
    bound = np.array(vol.shape) - 1
    poses = source.read_jsonl(ras / "privileged/annotations.jsonl")
    raw = np.load(ras / "privileged/raw_labels.npz")["raw_labels"]
    config = read(source.BASELINE)
    rules = read(Path(config["echo_rule_source"]))
    u, v = np.meshgrid((np.arange(150) - 75) * 0.5, np.arange(200) * 0.5)
    iface = []
    first = None
    for (meta, image, snap), priv, plane in zip(
        public_frames(ras / "public"), poses, raw, strict=True
    ):
        assert all(
            meta[k] == priv[k] for k in ("frame_sequence", "frame_sha256", "session_id")
        )
        rot = (
            np.asarray(snap.rotation)
            @ np.asarray(priv["human_to_ee_rotation_columns"]).T
        )
        off = np.asarray(snap.position_mm) - rot @ (
            1000 * np.asarray(priv["human_to_ee_position_m"])
        )
        if first is None:
            first = (rot, off)
        assert np.linalg.norm(off - first[1]) <= 0.02
        if "lane_id" not in meta:
            continue
        basis = rot.T @ np.asarray(snap.rotation)
        origin = (np.asarray(snap.image_origin_mm) - off) @ rot
        native = (
            origin + u[..., None] * basis[:, 0] + v[..., None] * basis[:, 2]
        ) / source.SPACING
        inside = ((native >= 0) & (native <= bound)).all(2)
        hit = np.isin(plane, source.BONE_CODES) & inside
        col = np.flatnonzero(hit.any(0))
        y = hit.argmax(0)[col]
        depth, conf, q = source.cortical_peaks(image, rules)
        match = q[:, col] & (
            abs(depth[:, None] - y) <= config["oracle_echo_match_depth_pixels"]
        )
        keep = match.any(0)
        col = col[keep]
        y = y[keep]
        s = np.max(np.where(match[:, keep], conf[:, col], 0), axis=0)
        iface.append(dict(image_points(snap, y, col, s, meta), level=plane[y, col]))
    rot, off = first
    g.r2 = stack(iface, {"level": ("u1", ())}.items())
    g.proposal, g.valid, g.boundary, g.owners = source.owner_labels(
        g.r2,
        g.sim,
        vol,
        g.seg,
        dict(native_to_base_rotation=rot, native_to_base_translation_mm=off),
        ras,
        source.V5CFG,
    )
    g.valid &= np.isin(g.r2["level"], source.CODES)
    _, g.mid = anatomy_geometry(vol, g.sim.affine)
    g.tree = source.cKDTree(
        source.exterior_faces(vol, np.isin(vol, source.BONE_CODES))[0] @ rot.T + off
    )
    return g


def runtime(stage):
    import sys, os
    import hashlib

    records = {}
    for name, module in list(sys.modules.items()):
        if name.startswith(("experiments.multi_anatomy", "workflows.multi_anatomy")):
            file = getattr(module, "__file__", None)
            if file and Path(file).is_file():
                records[name] = dict(
                    path=str(Path(file).resolve()), sha256=digest(Path(file))
                )
    save(
        ROOT / "runtime-imports" / (stage + "-" + str(os.getpid()) + ".json"),
        dict(
            modules=records,
            torch=torch.__version__,
            precision=torch.get_float32_matmul_precision(),
        ),
    )
