"""Release-safe executed-fit inventory, hashes and allocation accounting."""

from .common import *
from ..stage1_v44_1.receipts import scheduler
from collections import Counter
import sys


def main():
    folds = []
    losses = []
    surfaces = []
    for f in range(5):
        _, m, fold, blocks = plan(f)
        upper = ROOT / "baseline" / str(f) / "f7" / f"fold-{f}"
        models = []
        for omitted in ["all", "omit-0", "omit-1", "omit-2", "omit-3"]:
            p = upper / "semantic" / omitted
            a = read(p / "fit.json")
            verified(p / "E3/checkpoint.pt", a["checkpoint_sha256"])
            assert not set(a["fit"] + a["det_influence"]) & set(
                fold["test"] + fold["validation"]
            )
            models.append(
                dict(
                    name=omitted,
                    fit=len(a["fit"]),
                    updates=a["updates"],
                    checkpoint=a["checkpoint_sha256"],
                )
            )
        detector = []
        for p in sorted((ROOT / "surface" / str(f)).glob("*/seal.json")):
            s = read(p)
            assert set(s["fit"]).isdisjoint(s["held"])
            r = read(p.parent / "result.json")
            detector.append(
                dict(
                    name=p.parent.name,
                    fit=len(s["fit"]),
                    held=len(s["held"]),
                    checkpoint=s["checkpoint"],
                    selected=r["selected"],
                    updates=r["updates"],
                )
            )
        assert len(detector) == 11
        heads = {}
        for arm in ["B", "C"]:
            d = ROOT / "models" / str(f) / arm
            v = read(d / "complete.json")
            verified(d / "checkpoint.pt", v["checkpoint"])
            assert set(v["fit"]) == set(fold["fit"]) and set(v["test"]) == set(
                fold["test"]
            )
            heads[arm] = {
                k: v[k]
                for k in [
                    "selected",
                    "updates",
                    "parameters",
                    "seconds",
                    "checkpoint",
                    "seed",
                ]
            }
            history = read(d / "history.json")
            for h in history:
                losses.append(dict(arm=arm, fold=f, **h))
        e = read(upper / "e2.json")
        folds.append(
            dict(
                fold=f,
                fit=len(fold["fit"]),
                validation=len(fold["validation"]),
                test=len(fold["test"]),
                F7=detector,
                JLong=models,
                E2=dict(
                    trained=e["model"] is not None,
                    fit=len(e["direct_fit"]),
                    hash=digest(upper / "e2.json"),
                    reason=e["reason"],
                ),
                mask=heads,
            )
        )
    # The old scheduler helper resolves a V44.1 private log directory. Source
    # revisions for V45 are taken from the actual V45 runtime log headers below.
    slurm = scheduler(sys.argv[1:])
    for r in slurm["records"]:
        file = ROOT / (r["JobIDRaw"] + ".log")
        if file.exists():
            first = file.read_text().splitlines()[0].split()
            if len(first) >= 3:
                r.update(
                    source_revision=first[0],
                    stage=" ".join(first[2:]),
                    log_sha256=digest(file),
                )
    save(
        CODE / "execution.json",
        dict(
            folds=folds,
            slurm=slurm,
            protocol=digest(CODE / "protocol.json"),
            base_revision="28deb98ba226c5e03b0db82d350657a774641f16",
            folds_sha256=digest(FOLDS),
            manifest_sha256=digest(V44 / "manifest.json"),
        ),
    )
    save(CODE / "curves.json", losses)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(9, 3))
    for arm in ["B", "C"]:
        v = [p for p in losses if p["arm"] == arm]
        epochs = sorted(set(p["epoch"] for p in v))
        for ax, key in zip(axs, ["validation_joint", "validation_part_F1"]):
            values = [np.mean([p[key] for p in v if p["epoch"] == e]) for e in epochs]
            ax.plot(epochs, values, label=arm)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(key)
            ax.legend()
    fig.tight_layout()
    fig.savefig(CODE / "learning-curves.png", dpi=150)


if __name__ == "__main__":
    main()
