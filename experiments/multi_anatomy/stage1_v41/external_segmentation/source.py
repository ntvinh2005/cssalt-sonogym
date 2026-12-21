"""Versioned image inputs and weights for the external architecture comparisons."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from data import digest, evaluator_for


SOURCE_MEAN = .17475835978984833
SOURCE_STD = .16475939750671387


def native_cache(args):
    evaluator = evaluator_for(args)
    published = evaluator.manifest()
    manifest_path = args.archived / "cache/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    result = []
    for record in manifest["scans"]:
        scan = record["scan"]
        source = args.data / f"{scan}.labels.zip"
        if not source.exists():
            source = args.archived / "source" / source.name
        evaluator.verify(source, published[scan]["labels_md5"])
        raster = evaluator.Raster(record["modality"])
        with ZipFile(source) as stream:
            entries = evaluator.file_map(stream)
            indices = np.load(args.archived / "cache" / scan / "reference.npz")["frames"]
            np.testing.assert_array_equal(indices, [entry[0] for entry in entries])
            path = args.output / "native" / f"{scan}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            values = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(len(entries), 200, 150))
            for i, entry in enumerate(entries):
                values[i] = raster.image(evaluator.metaimage(stream, entry[1])) / 255.
            values.flush()
        result.append(dict(scan=scan, frames=len(entries), source_md5=published[scan]["labels_md5"],
                           array_sha256=digest(path)))
        print("Bound native raster", len(result), len(entries), flush=True)
    (args.output / "native_manifest.json").write_text(json.dumps({
        "adaptation_manifest_sha256": digest(manifest_path), "native": result,
        "sampling": "scanner ROI with calibrated 0.5 mm grid, original intensity divided by 255",
    }, sort_keys=True, indent=2) + "\n")


def fpn():
    from segmentation_models_pytorch import FPN

    return FPN(encoder_name="resnet34", encoder_weights=None, in_channels=1, classes=1)


def source_state(path):
    from collections import OrderedDict

    from segmentation_models_pytorch.base.heads import SegmentationHead
    from segmentation_models_pytorch.base.modules import Activation
    from segmentation_models_pytorch.decoders.fpn.decoder import (
        Conv3x3GNReLU, FPNBlock, FPNDecoder, MergeBlock, SegmentationBlock,
    )
    from segmentation_models_pytorch.decoders.fpn.model import FPN
    from segmentation_models_pytorch.encoders.resnet import ResNetEncoder
    from torchvision.models.resnet import BasicBlock

    allowed = [set, OrderedDict, SegmentationHead, Activation, Conv3x3GNReLU,
               FPNBlock, FPNDecoder, MergeBlock, SegmentationBlock, FPN, ResNetEncoder, BasicBlock]
    allowed += [getattr(torch.nn, name) for name in (
        "ReLU", "BatchNorm2d", "ModuleList", "Sequential", "Conv2d", "Dropout2d", "Identity",
        "GroupNorm", "MaxPool2d", "UpsamplingBilinear2d",
    )]
    with torch.serialization.safe_globals(allowed):
        released = torch.load(path, map_location="cpu", weights_only=True)
    if type(released) is not FPN:
        raise ValueError("Released artifact is not the expected FPN")
    model = fpn()
    state = released.state_dict()
    model.load_state_dict(state, strict=True)
    released.eval()
    model.eval()
    sample = torch.linspace(-1, 1, 256**2).reshape(1, 1, 256, 256)
    with torch.no_grad():
        torch.testing.assert_close(released(sample), model(sample), atol=1e-7, rtol=1e-6)
    return state


def imagenet_state(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    state.pop("fc.weight")
    state.pop("fc.bias")
    state["conv1.weight"] = state["conv1.weight"].sum(dim=1, keepdim=True)
    return state
