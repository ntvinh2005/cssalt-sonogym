"""Actor-only B2.3 interface for compatible 0.5-mm simulated image slabs."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from composed import CandidateView
from fit_verifier import Verifier, choose, infer
from prepare import candidates, feature_pack


class NominalRaster:
    """Original simulator aperture, with its origin at row zero and column 75."""
    scale = .5
    valid = np.ones((200, 150), dtype=bool)
    spacing = np.ones(2)
    offset = np.array((0, -37.5))

    def prediction(self, rows, columns):
        return np.column_stack((rows, columns))*self.scale + self.offset


class SimulationVerifier:
    """Freeze the real fold-zero model and its validation-only threshold."""
    def __init__(self, verifier_run: Path, device="cuda"):
        fold = verifier_run/"fold_00"
        checkpoint = fold/"fusion/checkpoint.pt"
        self.checkpoint_sha256 = sha256(checkpoint.read_bytes()).hexdigest()
        selector = json.loads((verifier_run/"simulation_selector.json").read_text())
        if selector["fold_index"] != 0 or selector["mode"] != "fusion" or (
                selector["weights_sha256"] != self.checkpoint_sha256):
            raise ValueError("Real-only validation selector checkpoint mismatch")
        self.threshold = float(selector["threshold"])
        if not 0 < self.threshold <= 1:
            raise ValueError("Nonpositive or unusable verifier threshold")
        self.model = Verifier("fusion").to(device).eval()
        self.model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        self.device = device

    def estimate(self, detector, images, batch_size=32):
        """Return selection depth and score; compare the score to self.threshold."""
        if len(images.shape) != 4 or images.shape[1:] != (1, 200, 150):
            raise ValueError("Verifier requires normalized N×1×200×150 simulated images")
        raster = NominalRaster()
        valid = torch.from_numpy(raster.valid).to(self.device)
        depths, confidences = [], []
        for start in range(0, len(images), batch_size):
            stacked = np.asarray(images[start:start+batch_size], dtype=np.float32)
            if not np.isfinite(stacked).all() or stacked.min() < 0. or stacked.max() > 1.:
                raise ValueError("Simulator actor image normalization contract changed")
            x = torch.as_tensor(stacked, device=self.device)
            with torch.inference_mode():
                posterior = detector(x).float().softmax(1)
                decoded = candidates(posterior, valid, raster.scale, 2)
                probabilities = posterior.to(torch.float16).cpu().numpy()
            unknown = [np.empty((0, 2), dtype=np.float32)] * len(stacked)
            candidates_in_batch = feature_pack(probabilities, decoded, raster, unknown, "A")
            result = CandidateView(stacked[:, 0], candidates_in_batch, self.device)
            scores = infer(self.model, result, np.arange(len(candidates_in_batch["frame"])), 2048)
            pick = choose(candidates_in_batch, scores)
            row = np.zeros((len(stacked), 150), dtype=np.int16)
            confidence = np.zeros(row.shape, dtype=np.float32)
            idx = (candidates_in_batch["frame"][pick], candidates_in_batch["col"][pick])
            row[idx] = candidates_in_batch["row"][pick]
            confidence[idx] = scores[pick]
            depths.append(row)
            confidences.append(confidence)
        score = np.concatenate(confidences)
        return [np.concatenate(depths), score, np.zeros_like(score)]
