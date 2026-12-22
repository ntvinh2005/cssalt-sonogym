"""Simulation-only examples of measured masks and fixed-bin gains/damage."""

from .common import *
from .data import scene
from scipy.spatial import cKDTree
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    bank, _ = inventory()
    out = read(ROOT / "per_anatomy.json")
    items = []
    for f in range(5):
        for c in bank.roster(f, "test"):
            items.append(
                (
                    out[c]["C"]["scopes"]["lumbar"]["joint"]
                    - out[c]["A"]["scopes"]["lumbar"]["joint"],
                    f,
                    c,
                )
            )
    for name, (_, f, c) in zip(
        ["best-change", "worst-change"], [max(items), min(items)]
    ):
        a = arrays(ROOT / "outputs" / str(f) / "A" / (c + ".npz"))
        b = arrays(ROOT / "outputs" / str(f) / "C" / (c + ".npz"))
        ref = score.verified_arrays(
            DATA / "stage1-model-b-v17-20261211/evaluation" / f"{c}.npz",
            "reference_sha256",
        )[0]
        before = score.evidence(a, a["levels"], ref)[2]
        after = score.evidence(b, b["levels"], ref)[2]
        x = -ref["xyz"][:, 0]
        y = ref["xyz"][:, 1]
        lum = ref["part"] < 3
        color = np.where(after & ~before, 2, np.where(before & ~after, 1, 0))
        idx = np.arange(len(b["xyz"]))[:: max(1, len(b["xyz"]) // 10000)]
        fig, axs = plt.subplots(1, 3, figsize=(12, 4))
        axs[0].scatter(
            -b["xyz"][idx, 0], b["xyz"][idx, 1], c=b["group"][idx], s=2, cmap="tab10"
        )
        axs[0].set_title("Predicted anonymous masks, measured points")
        axs[1].scatter(x[lum], y[lum], c=ref["owner"][lum], s=3, cmap="tab10")
        axs[1].set_title("Evaluator-only reference vertebrae")
        for value, label, col in [
            (0, "Unchanged", "lightgray"),
            (1, "Previously correct, damaged", "red"),
            (2, "Recovered", "green"),
        ]:
            sel = lum & (color == value)
            axs[2].scatter(x[sel], y[sel], s=4, c=col, label=f"{label} ({sel.sum()})")
        axs[2].legend(fontsize=6)
        axs[2].set_title("C versus matched A, fixed lumbar bins")
        for ax in axs:
            ax.set_xlabel("Longitudinal mm")
            ax.set_ylabel("Lateral mm")
        fig.tight_layout()
        fig.savefig(CODE / (name + ".png"), dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
