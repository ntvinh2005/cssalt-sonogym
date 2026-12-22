"""Training-only checks for the direct set objective, masks, and geometry."""

from .common import *
from .model import MaskNet, objective
from .data import features, number
from .evaluate import infer
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    xyz = np.concatenate(
        [
            rng.normal([x, y, 0], [2, 2, 1], size=(32, 3))
            for x, y in [(0, -15), (0, 15), (30, -15), (30, 15), (-30, 0)]
        ]
    )
    part = np.digitize(xyz[:, 2], [-0.4, 0.4])
    part[-32:] = 3
    owner = np.repeat([5, 5, 4, 4, 0], 32)
    a = dict(
        xyz=xyz,
        vertex=np.arange(len(xyz)),
        vertex_confidence=np.ones(len(xyz)),
        vertex_lanes=np.ones(len(xyz)) * 2,
        vertex_observations=np.ones(len(xyz)) * 3,
    )
    x = torch.as_tensor(features(a), device="cuda")
    t = torch.as_tensor(part.astype(np.int64), device="cuda")
    o = torch.as_tensor(owner, device="cuda")
    results = {}
    for arm in ["B", "C"]:
        model = MaskNet(arm == "C").cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        for step in range(400):
            opt.zero_grad(set_to_none=True)
            loss, terms = objective(model(x), t, o)
            loss.backward()
            assert all(
                torch.isfinite(p.grad).all()
                for p in model.parameters()
                if p.grad is not None
            )
            opt.step()
        model.eval()
        out = model(x)
        loss, _ = objective(out, t, o)
        permutation = torch.tensor([4, 2, 0, 1, 3], device="cuda")
        other, _ = objective(
            (out[0][:, permutation], out[1][permutation], out[2]), t, o
        )
        torch.testing.assert_close(loss, other, atol=2e-5, rtol=2e-5)
        masks = out[0].sigmoid().detach().cpu().numpy()
        g = masks.argmax(1)
        g[masks.max(1) < 0.5] = -1
        same = bool(len(np.unique(g[:64])) == 1 and g[0] >= 0)
        separate = bool(g[0] != g[64] and g[64] >= 0)
        empty = int((masks.max(0) > 0.5).sum()) == 2
        p = out[2].argmax(1).detach().cpu().numpy()
        acc = float((p == part).mean())
        print(
            "Learned check",
            arm,
            "loss",
            float(loss),
            "parts",
            acc,
            "group counts",
            np.unique(g, return_counts=True),
            "slotmax",
            masks.max(0),
            "terms",
            {k: float(v.detach()) for k, v in terms.items()},
            flush=True,
        )
        np.savez_compressed(
            ROOT / ("verification-" + arm + ".npz"),
            xyz=xyz,
            owner=owner,
            part=part,
            masks=masks,
            predicted_parts=p,
        )
        assert same and separate and empty and acc > 0.95, (
            arm,
            same,
            separate,
            empty,
            acc,
        )
        unknown = torch.full_like(t, -1)
        z, _ = objective(model(x), unknown, o)
        assert torch.isfinite(z) and abs(float(z)) < 1e-7
        moved = {**a, "xyz": xyz + [51, -39, 20]}
        np.testing.assert_allclose(features(a), features(moved), atol=2e-6)
        fig, axes = plt.subplots(1, 2, figsize=(9, 3))
        for ax, value, title in zip(
            axes,
            [owner, g],
            ["Fitting-only anonymous reference", "Learned direct masks"],
        ):
            ax.scatter(xyz[:, 0], xyz[:, 1], c=value, s=10)
            ax.set_title(title)
        fig.tight_layout()
        fig.savefig(CODE / ("verification-" + arm + ".png"))
        plt.close(fig)
        results[arm] = dict(
            disconnected_same_mask=same,
            adjacent_separated=separate,
            nonempty_masks=2,
            part_accuracy=acc,
            points=len(xyz),
            loss=float(loss),
            updates=400,
            permutation_delta=float(abs(loss - other)),
        )
    # Canonical labels are owners 1..5; Sacrum has owner zero and part 3.
    assert owner[0] == 5 and owner[-1] == 0 and part[-1] == 3
    # Calibrated sign change is geometric, never a learned side target.
    from .data import number

    local = np.column_stack(
        [
            np.r_[np.repeat(20.0, 64), np.repeat(50.0, 64), np.linspace(-30, -10, 32)],
            xyz[:, 1],
            xyz[:, 2],
        ]
    )
    physical = {**a, "xyz": local * np.array([-1, 1, 1])}
    p = np.r_[np.repeat(0, 128), np.repeat(3, 32)].astype(np.int8)
    group = np.r_[np.repeat(0, 64), np.repeat(1, 64), np.repeat(-1, 32)]
    prob = np.eye(5)[p]
    sd, lev = number(physical, p, group, dict(first=32.0, spacing=30.0), prob)
    assert np.all(lev[:64] == 5) and np.all(lev[64:128] == 4)
    assert set(sd[:128]) == {0, 1}
    no_sac = p.copy()
    no_sac[-32:] = 4
    _, abstain = number(physical, no_sac, group, dict(first=32.0, spacing=30.0), prob)
    assert not abstain.any()
    results["geometry"] = dict(
        L5=5, adjacent=4, sacrum_part=3, side_sign=True, missing_sacrum_abstains=True
    )
    save(CODE / "verification.json", results)
    print("Passed learned mask checks", results, flush=True)


if __name__ == "__main__":
    main()
