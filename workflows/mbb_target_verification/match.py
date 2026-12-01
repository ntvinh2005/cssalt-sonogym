"""Match independent achieved-pose neighborhoods without reading predictions."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from workflows.mbb_target_training.data import pose_arrays, pose_distances


def match(rows, cfg):
    distance, angle = pose_distances(pose_arrays(rows), pose_arrays(rows))
    maximum_mm, maximum_deg = cfg["translation_mm"], cfg["rotation_deg"]
    close = (distance <= maximum_mm) & (angle <= maximum_deg)
    _, groups = connected_components(csr_matrix(close), directed=False)
    labels = np.asarray([r["visibility"] for r in rows])
    positive = np.isin(labels, ("TARGET_VISIBLE", "TARGET_PARTIALLY_VISIBLE"))
    categories = {
        "supervised_negative": np.isin(labels, ("TARGET_OUT_OF_PLANE", "TARGET_OUT_OF_FOV")),
        "occluded": labels == "TARGET_OCCLUDED",
        "uncertain": labels == "VISIBILITY_UNCERTAIN",
    }
    cost = np.hypot(distance / maximum_mm, angle / maximum_deg)
    result = {}
    for name, category in categories.items():
        best = {}
        for i, j in zip(*np.nonzero(close & positive[:, None] & category)):
            group = int(groups[i])
            key = (cost[i, j], int(i), int(j))
            if group not in best or key < best[group]:
                best[group] = key
        result[name] = [
            {"neighborhood": group, "positive_index": i, "comparison_index": j,
             "translation_mm": float(distance[i, j]), "rotation_deg": float(angle[i, j]),
             "strict": bool(distance[i, j] <= cfg["strict_translation_mm"] and angle[i, j] <= cfg["strict_rotation_deg"]),
             "effectively_identical": bool(distance[i, j] <= cfg["identical_translation_mm"] and
                                           angle[i, j] <= cfg["identical_rotation_deg"]),
             "positive_visibility": labels[i], "comparison_visibility": labels[j]}
            for group, (_, i, j) in sorted(best.items())
        ]
    return result
