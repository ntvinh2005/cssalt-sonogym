"""Decode an anonymous anatomical-part map from one measured XYZ cloud."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from run_stage1_confirmation import read_json
from .stage1_landmark_v5_model import CONFIG as V5_CONFIG
from .stage1_landmark_v51_experiment import frozen
from .stage1_landmark_v51_model import batch_inputs
from .stage1_landmark_v51_train import CONFIG as V51_CONFIG
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit
from .stage1_landmark_v9_features import PROTOCOL
from .stage1_landmark_v9_model import PartEmbedding, decode


def infer(input_cloud, semantic_run, selection_file, output, checkpoint=None):
    cfg = read_json(PROTOCOL)
    selection = sealed(selection_file)
    check(PROTOCOL, selection["protocol_sha256"])
    settings = selection["arms"][selection["selected"]]
    checkpoint = checkpoint or Path(settings["path"])
    check(checkpoint, settings["sha256"])
    with np.load(input_cloud, allow_pickle=False) as file:
        xyz = file["xyz_mm"]
        vertex = file["vertex_index"] if "vertex_index" in file else np.arange(len(xyz))
    if (xyz.ndim != 2 or xyz.shape[-1] != 3 or len(xyz) == 0 or not np.isfinite(xyz).all()
            or vertex.shape != (len(xyz),) or len(np.unique(vertex)) != len(vertex)):
        raise ValueError("Expected a finite, indexed measured XYZ cloud in millimetres")

    encoder, metadata = frozen(semantic_run / "models/R2-61", semantic_run, "cpu")
    encoder.eval()
    captured = []
    handle = encoder.out.register_forward_pre_hook(lambda _layer, args: captured.append(args[0]))
    head = PartEmbedding(cfg["embedding_dimension"])
    head.load_state_dict(torch.load(checkpoint, weights_only=True))
    head.eval()
    xyz_features = xyz.astype(np.float32)
    centered = (xyz_features - xyz_features.mean(axis=0, dtype=np.float64)) / cfg["coordinate_scale_mm"]
    try:
        with torch.inference_mode():
            inputs = batch_inputs(metadata["arm"], xyz_features, read_json(V51_CONFIG), read_json(V5_CONFIG), "cpu")
            probability = encoder(*inputs).softmax(-1)
            embedding = head(torch.from_numpy(centered.astype(np.float32)), captured[0], probability).numpy()
    finally:
        handle.remove()
    probability = probability.numpy()
    threshold = settings["distance"]
    membership = decode(embedding, probability, cfg, [threshold])[threshold]
    return emit(output, xyz_mm=xyz, vertex_index=vertex, probability=probability, semantic=probability.argmax(axis=1),
                embedding=embedding, membership=membership)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("input_cloud", "semantic_run", "selection_file", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    print(infer(args.input_cloud, args.semantic_run, args.selection_file, args.output, args.checkpoint))
