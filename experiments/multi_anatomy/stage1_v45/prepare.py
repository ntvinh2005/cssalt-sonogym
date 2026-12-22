"""Nested F7 fits and qualified measured clouds; all reference use confined to preparation."""

from .common import *
from .surface import fit_surface, material
from ..stage1_v44_1.surface_fit import SurfaceUNet, decode
from itertools import combinations
from functools import lru_cache
from ..stage1_v42.lineage import semantic as sem, relations as rel
from ..stage1_v44_1.metrics import rows
import pickle, fcntl


@lru_cache(2)
def geometry(case):
    bank, _ = inventory()
    dst = ROOT / "geometry" / case
    dst.mkdir(parents=True, exist_ok=True)
    with (dst / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        file = dst / "reference.pkl"
        if not file.exists():
            g = label_geometry(case, bank)
            with file.open("wb") as f:
                pickle.dump(g, f, protocol=5)
        with file.open("rb") as f:
            return pickle.load(f)


def tag(omit):
    return "all" if not omit else "omit-" + "-".join(map(str, sorted(omit)))


def qualify(folder, c):
    obs = arrays(folder / (c + ".npz"))
    if not len(obs["xyz"]):
        raise ValueError("No measured cloud")
    target = folder / (c + ".labels.npz")
    if not target.exists():
        g = geometry(c)
        raw = rel.model_raw(obs)
        fused = rec.fuse(raw, 1.5)
        np.testing.assert_array_equal(fused["xyz_mm"], obs["xyz"])
        lab, _ = g.native(raw, fused, dict(raw_to_fused=obs["raw_to_fused"]))
        np.savez_compressed(
            target,
            vertex=obs["vertex"],
            **{
                k: lab[k]
                for k in ["part", "side", "owner", "truth", "joint", "sacrum", "lumbar"]
            },
        )
    return target


def main(f):
    torch.set_num_threads(1)
    bank, m, fold, blocks = plan(f)
    cfg = sealed(
        DATA / "stage1-3d-landmark-detection-20261204/model_a_data/protocol.json"
    )
    omitted = [s for n in range(3) for s in combinations(range(4), n)]
    import time

    if "reverse" in __import__("sys").argv:
        omitted = list(reversed(omitted))
    while not all(
        (ROOT / "surface" / str(f) / tag(k) / "seal.json").exists() for k in omitted
    ):
        for omit in omitted:
            dst = ROOT / "surface" / str(f) / tag(omit)
            dst.mkdir(parents=True, exist_ok=True)
            with (dst / "training.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if (dst / "seal.json").exists():
                    continue
                prepare_one(bank, m, fold, blocks, cfg, f, omit)
        if not all(
            (ROOT / "surface" / str(f) / tag(k) / "seal.json").exists() for k in omitted
        ):
            time.sleep(5)
    with (ROOT / "surface" / str(f) / "manifest.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        materialize(f, fold, blocks)


def prepare_one(bank, m, fold, blocks, cfg, f, omit):
    fit = sorted(c for k, b in enumerate(blocks) if k not in omit for c in b)
    held = (
        fold["test"] + fold["validation"]
        if not omit
        else sorted(c for k in omit for c in blocks[k])
    )
    dst = ROOT / "surface" / str(f) / tag(omit)
    dst.mkdir(parents=True, exist_ok=True)
    if not omit:
        old = BASE / "surface-fit" / str(f)
        for p in old.iterdir():
            if p.name != "training.lock" and not (dst / p.name).exists():
                (dst / p.name).symlink_to(p.resolve())
    if not (dst / "result.json").exists():
        fit_surface(
            bank,
            m,
            cfg,
            round(cfg["neighborhood_mm"] / cfg["spacing_mm"]),
            fit,
            held,
            dst,
        )
    record = read(dst / "result.json")
    assert set(record["fit"]) == set(fit) and not set(record["fit"]) & set(held)
    verified(dst / "checkpoint.pt", record["checkpoint"])
    missing = [c for c in held if not (dst / (c + ".npz")).exists()]
    if missing:
        model = SurfaceUNet().cuda().eval()
        model.load_state_dict(torch.load(dst / "checkpoint.pt", weights_only=True))
        with torch.inference_mode():
            for c in missing:
                images, _, _, _ = material(bank, m, c)
                pose = (
                    arrays(V44 / "bank" / c / "data.npz")
                    if c in m["cases"]
                    else bank.public(c)[1]
                )
                chunks = [
                    decode(
                        model(
                            torch.as_tensor(np.array(x), device="cuda").float()
                        ).softmax(1),
                        3,
                    )
                    for x in np.array_split(images, (len(images) + 15) // 16)
                ]
                r, s, n = [
                    np.concatenate([v[k].cpu().numpy() for v in chunks])
                    for k in range(3)
                ]
                threshold = record["threshold"]
                accepted = np.where((s >= threshold) & (s > n), r, 255).astype(np.uint8)
                obs = pack(
                    rec.raw_cloud(pose, (r, s, n), threshold, rec.configuration())
                )
                np.savez_compressed(dst / (c + ".npz"), surface=accepted, **obs)
    for c in held:
        qualify(dst, c)
    save(
        dst / "seal.json",
        dict(
            fit=fit,
            held=held,
            checkpoint=record["checkpoint"],
            observations={c: digest(dst / (c + ".npz")) for c in held},
            references={c: digest(dst / (c + ".labels.npz")) for c in held},
        ),
    )
    print("F7 complete", f, tag(omit), len(fit), len(held), flush=True)


def materialize(f, fold, blocks):
    # Canonical fitting observation for each case excludes its entire inner block.
    dest = ROOT / "data" / str(f)
    dest.mkdir(parents=True, exist_ok=True)
    for c in fold["fit"] + fold["test"] + fold["validation"]:
        omit = next(((k,) for k, b in enumerate(blocks) if c in b), ())
        path = ROOT / "surface" / str(f) / tag(omit)
        seal = read(path / "seal.json")
        assert c not in seal["fit"]
        save(
            dest / (c + ".json"),
            dict(
                observation=str((path / (c + ".npz")).resolve()),
                label=str((path / (c + ".labels.npz")).resolve()),
                detector_fit=seal["fit"],
                checkpoint=seal["checkpoint"],
                observation_sha256=seal["observations"][c],
                label_sha256=seal["references"][c],
            ),
        )
    save(dest / "ready.json", dict(fold=fold, blocks=blocks))


if __name__ == "__main__":
    import sys

    main(int(sys.argv[1]))
