"""Private predictions and unchanged fixed-domain stage scoring."""

from .common import *
from ..stage1_v44_1.metrics import measure
from ..stage1_v42.lineage.relations import model_raw
from ..stage1_v44_1.metrics import rows
from .data import scene, number, spatial_indices
from scipy.optimize import linear_sum_assignment


def save_actor(f, arm, c, a, level, receipt):
    d = ROOT / "outputs" / str(f) / arm
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / (c + ".npz"), **dict(a, levels=level))
    save(d / (c + ".json"), dict(prediction=digest(d / (c + ".npz")), **receipt))


def instance_counts(a, level, lab):
    group = np.where(level > 0, level, -1) if "incumbent_levels" in a else a["group"]
    known = (lab["part"] >= 0) & (lab["part"] < 5)
    truth = lab["owner"]
    ids = np.unique(truth[(lab["part"] < 3) & known & (truth > 0)])
    all_groups = np.unique(group[group >= 0])
    groups = np.unique(group[known & (group >= 0)])
    iou = np.zeros((len(groups), len(ids)))
    for i, k in enumerate(groups):
        p = (group == k) & known
        for j, v in enumerate(ids):
            gt = (truth == v) & known & (lab["part"] < 3)
            iou[i, j] = (p & gt).sum() / max(1, (p | gt).sum())
    matched = linear_sum_assignment(-iou) if iou.size else ([], [])
    vals = iou[matched] if iou.size else np.array([])
    return dict(
        iou_sum=float(vals.sum()),
        reference=len(ids),
        predicted=len(groups),
        unsupported_queries=len(all_groups) - len(groups),
        at50=int((vals >= 0.5).sum()),
        at75=int((vals >= 0.75).sum()),
    )


def metrics(f, c, a, levels):
    bank, _ = inventory()
    original, lab, _, card = scene(f, c)
    np.testing.assert_array_equal(a["xyz"], original["xyz"])
    np.testing.assert_array_equal(a["vertex"], original["vertex"])
    ref = score.verified_arrays(
        DATA / "stage1-model-b-v17-20261211/evaluation" / f"{c}.npz", "reference_sha256"
    )[0]
    out = measure(a, levels, ref, original["surface"], bank._labels(c)["target"])
    out["instances"] = instance_counts(a, levels, lab)
    ev = score.evidence(a, levels, ref)
    seen, _, _, ix = ev
    lum = ref["part"] < 3
    l5 = seen & lum & (levels[ix.clip(0)] == 5)
    votes = np.bincount(ref["owner"][l5].astype(int), minlength=6)
    out["L5_attachment"] = [
        int(l5.any() and votes[5] > max(votes[:5])),
        int(l5.any()),
        int((lum & (ref["owner"] == 5)).any()),
    ]
    verified = lab["part"] >= 0
    sac = (a["part"] == 3) & verified
    sac_ok = bool(sac.any() and (lab["part"][sac] == 3).mean() > 0.5)
    available = bool(
        (lab["part"] == 3).any()
        and ((lab["owner"] == 5) & (lab["part"] < 3) & verified).any()
    )
    out["qualified_Sacrum_L5_output"] = [
        int(available and sac_ok and bool(out["L5_attachment"][0])),
        int(available and sac.any() and l5.any()),
        int(available),
    ]
    return out


@torch.inference_mode()
def infer(model, a, x, prior):
    device = next(model.parameters()).device
    idx = spatial_indices(a["xyz"])
    memory = model.encode(torch.as_tensor(x[idx], device=device))
    query = model.query(memory)
    presence = model.presence(query).sigmoid()[:, 0]
    masks = []
    part = []
    prob = []
    for start in range(0, len(x), 8192):
        feat = model.encode(torch.as_tensor(x[start : start + 8192], device=device))
        m, p = model.heads(feat, query)
        masks.append(m.sigmoid().float().cpu().numpy())
        part.append(p.argmax(1).cpu().numpy())
        prob.append(p.softmax(1).float().cpu().numpy())
    m = np.concatenate(masks)
    part = np.concatenate(part).astype(np.int8)
    prob = np.concatenate(prob)
    m[:, presence.cpu().numpy() < 0.5] = 0
    group = m.argmax(1).astype(np.int32)
    group[(m.max(1) < 0.5) | ~np.isin(part, [0, 1, 2])] = -1
    # Single argmax gives every measured point at most one SAP membership.
    side, levels = number(a, part, group, prior, prob)
    actor = dict(
        xyz=a["xyz"],
        vertex=a["vertex"],
        part=part,
        side=side,
        group=group,
        probability=prob,
        confidence=m.max(1),
        object_presence=presence.cpu().numpy(),
        mask_probability=m,
    )
    return actor, levels


def validation_score(a, levels, c):
    """Exact checkpoint-selection fields, excluding invariant surface rescoring."""
    ref = score.verified_arrays(
        DATA / "stage1-model-b-v17-20261211/evaluation" / f"{c}.npz", "reference_sha256"
    )[0]
    seen, _, correct, index = score.evidence(a, levels, ref)
    predicted = np.where(seen, a["part"][index.clip(0)], 4)
    cm = np.bincount(5 * ref["part"].astype(int) + predicted, minlength=25).reshape(
        5, 5
    )
    return int((correct & (ref["part"] < 3)).sum()), cm
