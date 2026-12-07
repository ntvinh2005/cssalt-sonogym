"""Reproduce frozen R2-61 encoder features for the measured V8.2 clouds."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v5_model import CONFIG as V5_CONFIG
from .stage1_landmark_v51_experiment import frozen
from .stage1_landmark_v51_model import batch_inputs
from .stage1_landmark_v51_train import CONFIG as V51_CONFIG
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, receipt
from .stage1_multilane_clouds import read_cloud

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v9/protocol.json")


def build(release, v51, out, cohort):
    cfg = read_json(PROTOCOL)
    manifest = sealed(release / "actor_manifest.json")
    sessions = manifest["sessions"]
    checkpoint = v51 / "models/R2-61"
    model, meta = frozen(checkpoint, v51, "cpu")
    model.eval()
    retained = []
    handle = model.out.register_forward_pre_hook(lambda _module, args: retained.append(args[0]))
    v51_cfg, v5_cfg = read_json(V51_CONFIG), read_json(V5_CONFIG)
    for sid in cfg[cohort]:
        row = sessions[sid]
        source = Path(row["actor"]) / "A_fused.npz"
        check(source, row["cloud_sha256"])
        cloud = read_cloud(source)
        path = Path(row["frozen_clusters"])
        check(path, row["frozen_clusters_sha256"])
        with np.load(path, allow_pickle=False) as cached:
            xyz = cached["xyz_mm"]
            vertex = cached["vertex_index"]
            probability = cached["probability"]
            semantic = cached["semantic"]
        np.testing.assert_array_equal(xyz, cloud["xyz_mm"])
        np.testing.assert_array_equal(vertex, np.arange(len(xyz)))
        with torch.inference_mode():
            logits = model(*batch_inputs(meta["arm"], xyz, v51_cfg, v5_cfg, "cpu"))
            replay = logits.softmax(-1).numpy()
        np.testing.assert_allclose(replay, probability, rtol=2e-4, atol=3e-5)
        np.testing.assert_array_equal(replay.argmax(axis=1), semantic)
        data = out / "features" / f"{sid}.npz"
        digest = emit(data, xyz_mm=xyz, vertex_index=vertex, probability=probability, semantic=semantic,
                      features=retained.pop().numpy())
        receipt(data.with_suffix(".json"), {"actor_array_sha256": digest, "cloud_sha256": file_sha256(source),
                "frozen_checkpoint_sha256": meta["checkpoint_sha256"], "reference_input": False,
                "max_semantic_probability_delta": float(np.max(np.abs(probability - replay)))})
        print(sid, len(xyz), digest, flush=True)
    handle.remove()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("release", "v51", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("cohort", choices=("fitting", "calibration", "validation", "retrospective"))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    build(args.release, args.v51, args.out, args.cohort)
