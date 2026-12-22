"""Fresh baseline actor timing on immutable F7 clouds, without opening reference labels."""

from .common import *
from ..stage1_v42.lineage import semantic as sem, relations as rel
from workflows.multi_anatomy.stage1_landmark_v11_model import JointAnatomicalModel
from .evaluate import infer
from .model import MaskNet
from .data import scene


def main():
    runtime("timing")
    torch.set_num_threads(1)
    results = {k: [] for k in ["A", "B", "C"]}
    parameters = {}
    for f in range(5):
        bank, m, fold, _ = plan(f)
        root = ROOT / "baseline" / str(f)
        args = SimpleNamespace(out=root / "all", detector="f7")
        src = root / "f7" / f"fold-{f}" / "semantic/all"
        card = read(src / "fit.json")
        net = JointAnatomicalModel().cuda().eval()
        verified(src / "E3/checkpoint.pt", card["checkpoint_sha256"])
        net.load_state_dict(torch.load(src / "E3/checkpoint.pt", weights_only=True))
        parameters["A_JLong"] = sum(p.numel() for p in net.parameters())
        e2 = read(root / "f7" / f"fold-{f}" / "e2.json")
        settings = (
            *rel.config(),
            sealed(DATA / "stage1-model-b-v16-1-20261210/protocol.json"),
            sealed(DATA / "stage1-model-b-v16-0-20261210/protocol.json"),
        )
        decoder = dict(decoder=read(sem.V91), decoder_factor=1.0)
        for c in fold["test"]:
            a, _, x, _ = scene(f, c)
            torch.cuda.synchronize()
            start = time.monotonic()
            value = sem.scene(args, c, torch.device("cuda"), read(sem.V9), False)[0]
            pred = sem.decode_case(net, value, decoder)
            actor, _ = rel.decode_baseline(pred, a, e2, settings)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - start
            old = arrays(ROOT / "outputs" / str(f) / "A" / (c + ".npz"))
            mismatch = int(np.count_nonzero(actor["incumbent_levels"] != old["levels"]))
            results["A"].append(dict(seconds=elapsed, numbering_mismatches=mismatch))
        for arm in ["B", "C"]:
            model = MaskNet(arm == "C").cuda().eval()
            p = ROOT / "models" / str(f) / arm / "checkpoint.pt"
            model.load_state_dict(torch.load(p, weights_only=True))
            parameters[arm] = sum(v.numel() for v in model.parameters())
            prior = read(ROOT / "models" / str(f) / "numbering.json")
            for c in fold["test"]:
                a, _, x, _ = scene(f, c)
                torch.cuda.synchronize()
                start = time.monotonic()
                actor, level = infer(model, a, x, prior)
                torch.cuda.synchronize()
                extra = ROOT / "fresh-masks" / str(f) / arm
                extra.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    extra / (c + ".npz"),
                    mask_probability=actor["mask_probability"],
                    object_presence=actor["object_presence"],
                )
                old = arrays(ROOT / "outputs" / str(f) / arm / (c + ".npz"))
                mismatch = int(np.count_nonzero(level != old["levels"]))
                results[arm].append(
                    dict(
                        seconds=time.monotonic() - start, numbering_mismatches=mismatch
                    )
                )
    aggregate = {}
    for arm, v in results.items():
        times = [a["seconds"] for a in v]
        aggregate[arm] = dict(
            anatomies=len(v),
            median_seconds=float(np.median(times)),
            quartiles=np.quantile(times, [0.25, 0.75]).tolist(),
            min_seconds=min(times),
            max_seconds=max(times),
            numbering_mismatches=sum(a["numbering_mismatches"] for a in v),
        )
    save(
        CODE / "timing.json",
        dict(
            arms=aggregate,
            parameters=parameters,
            scope="F7 surface detection excluded; A includes geometric preprocessing, B/C use cached observation-only point features",
        ),
    )
    print("Fresh actor timing complete", flush=True)


if __name__ == "__main__":
    main()
