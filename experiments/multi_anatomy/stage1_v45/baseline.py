"""J-Long and E2 fitted in the F7 domain, recursively excluding every held identity."""

from .common import *
from .prepare import tag
from ..stage1_v42.lineage import semantic as sem, relations as rel
from itertools import combinations
from .data import scene


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        dst.symlink_to(src.resolve())


def main(f):
    torch.set_num_threads(1)
    bank, m, fold, blocks = plan(f)
    root = ROOT / "baseline" / str(f)
    root.mkdir(parents=True, exist_ok=True)
    outer = root / "f7" / f"fold-{f}"
    outer.mkdir(parents=True, exist_ok=True)
    settings = (
        *rel.config(),
        sealed(DATA / "stage1-model-b-v16-1-20261210/protocol.json"),
        sealed(DATA / "stage1-model-b-v16-0-20261210/protocol.json"),
    )
    for omitted in [(), *((k,) for k in range(4))]:
        work = root / tag(omitted)
        fitted = [c for k, b in enumerate(blocks) if k not in omitted for c in b]
        held = fold["test"] + fold["validation"] if not omitted else blocks[omitted[0]]
        protected = set(fold["test"] + fold["validation"]) | set(held)
        for c in fitted + held:
            index = next(((k,) for k, b in enumerate(blocks) if c in b), ())
            use = tuple(sorted(set(index) | set(omitted)))
            folder = ROOT / "surface" / str(f) / tag(use)
            src = folder / (c + ".npz")
            lab = folder / (c + ".labels.npz")
            seal = read(folder / "seal.json")
            assert c not in seal["fit"] and not set(seal["fit"]) & set(
                fold["test"] + fold["validation"]
            )
            if c in fitted:
                assert not set(seal["fit"]) & set(held)
            for source, role, name in [
                (src, "measured", "observations.npz"),
                (lab, "supervision", "reference.npz"),
            ]:
                link(source, work / "f7" / role / c / name)
            save(
                work / "f7/measured" / c / "actor.json",
                dict(
                    observations_sha256=digest(src),
                    checkpoint_sha256=seal["checkpoint"],
                ),
            )
            save(
                work / "f7/supervision" / c / "supervision.json",
                dict(reference_sha256=digest(lab), actor_sha256=digest(src)),
            )
        current = dict(fold=f, fit=sorted(fitted), test=sorted(held), validation=[])
        fp = work / "folds.json"
        save(fp, [current])
        sem.roles = lambda path: [current]
        sem.combinations = lambda items, n: combinations(items, n) if n == 0 else ()
        args = SimpleNamespace(
            out=work, detector="f7", folds=fp, historical=DATA, fold=[f]
        )
        sem.semantic(args)
        trained = work / "f7" / f"fold-{f}" / "semantic/all"
        fitcard = read(trained / "fit.json")
        ancestors = set()
        for c in fitted:
            use = tuple(
                sorted(set(omitted) | {next(k for k, b in enumerate(blocks) if c in b)})
            )
            ancestors.update(
                read(ROOT / "surface" / str(f) / tag(use) / "seal.json")["fit"]
            )
        assert not ancestors & protected
        fitcard["det_influence"] = sorted(ancestors)
        save(trained / "fit.json", fitcard)
        dispatch = read(trained / "actor.json")
        dispatch["fit_sha256"] = digest(trained / "fit.json")
        save(trained / "actor.json", dispatch)
        link(trained, outer / "semantic" / sem.mark(omitted))
        if not omitted:
            for role in ("measured", "supervision"):
                link(work / "f7" / role, root / "f7" / role)
    args = SimpleNamespace(
        out=root, detector="f7", folds=FOLDS, historical=DATA, fold=[f]
    )
    dest = outer / "e2.json"
    if not dest.exists():
        record = rel.fit_e2(args, fold, blocks, outer, (), settings)
        save(dest, rel.encode_json(record))
    record = read(dest)
    from .evaluate import save_actor

    for c in fold["test"] + fold["validation"]:
        pred, _, deps, _ = rel.sealed_prediction(
            args, outer, (), c, set(fold["test"] + fold["validation"])
        )
        a = arrays(Path(read(ROOT / "data" / str(f) / (c + ".json"))["observation"]))
        result, details = rel.decode_baseline(pred, a, record, settings)
        result["group"] = np.where(
            result["incumbent_levels"] > 0, result["incumbent_levels"], -1
        ).astype(np.int32)
        save_actor(
            f,
            "A",
            c,
            result,
            result["incumbent_levels"],
            dict(ancestry=sorted(deps), detail=details),
        )
    save(root / "complete.json", dict(fit=fold["fit"], model="F7-domain J-Long/E2"))


if __name__ == "__main__":
    import sys

    main(int(sys.argv[1]))
