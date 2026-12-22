"""Matched 60-epoch whole-vertebra mask fits, with outer predictions after selection."""

from .common import *
from .model import MaskNet, objective
from .data import scene, spatial_indices, spacing_prior
from .evaluate import infer, metrics, save_actor, validation_score
import copy
import fcntl


def main(f):
    torch.set_num_threads(1)
    _, _, fold, _ = plan(f)
    root = ROOT / "models" / str(f)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (root / "numbering.json").exists():
            save(root / "numbering.json", spacing_prior(f))
        prior = read(root / "numbering.json")
    cfg = read(CODE / "protocol.json")
    for arm in ("B", "C"):
        dest = ROOT / "models" / str(f) / arm
        dest.mkdir(parents=True, exist_ok=True)
        with (dest / "training.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (dest / "complete.json").exists():
                fit_arm(f, arm, fold, prior, cfg, dest)


def fit_arm(f, arm, fold, prior, cfg, dest):
    torch.manual_seed(SEED + f)
    np.random.seed(SEED + f)
    model = MaskNet(arm == "C").cuda()
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    best = (-1, -1)
    history = []
    updates = 0
    begin = time.monotonic()
    first_epoch = 1
    if (dest / "resume.pt").exists():
        state = torch.load(dest / "resume.pt", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history = state["history"]
        updates = state["updates"]
        best = state["best"]
        chosen = state["chosen"]
        first_epoch = state["epoch"] + 1
        torch.set_rng_state(state["torch_rng"].cpu())
        np.random.set_state(state["numpy_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    for epoch in range(first_epoch, cfg["epochs"] + 1):
        model.train()
        loss_sum = {}
        norm_sum = 0
        exposure = 0
        task_grads = {}
        class_exposure = np.zeros(5, np.int64)
        for c in np.random.permutation(fold["fit"]):
            a, lab, x, card = scene(f, c)
            assert set(card["detector_fit"]).isdisjoint(
                fold["test"] + fold["validation"]
            )
            i = spatial_indices(a["xyz"])
            tx = torch.as_tensor(x[i], device="cuda")
            part = torch.as_tensor(lab["part"][i].astype(np.int64), device="cuda")
            owner = torch.as_tensor(lab["owner"][i].astype(np.int64), device="cuda")
            opt.zero_grad(set_to_none=True)
            loss, terms = objective(model(tx), part, owner)
            assert torch.isfinite(loss)
            if not task_grads:
                for name, v in terms.items():
                    grads = torch.autograd.grad(
                        v,
                        tuple(model.parameters()),
                        retain_graph=True,
                        allow_unused=True,
                    )
                    task_grads[name] = float(
                        torch.sqrt(
                            sum(
                                (
                                    g.detach().square().sum()
                                    for g in grads
                                    if g is not None
                                ),
                                torch.zeros((), device="cuda"),
                            )
                        )
                    )
            class_exposure += np.bincount(
                lab["part"][i][lab["part"][i] >= 0].astype(int), minlength=5
            )[:5]
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            assert torch.isfinite(norm)
            opt.step()
            updates += 1
            exposure += len(i)
            norm_sum += float(norm)
            for k, v in terms.items():
                loss_sum[k] = loss_sum.get(k, 0) + float(v.detach())
        model.eval()
        joint = 0
        macro = []
        for c in fold["validation"]:
            a, lab, x, _ = scene(f, c)
            pred, levels = infer(model, a, x, prior)
            value, cf = validation_score(pred, levels, c)
            joint += value
            tp = cf.diagonal()[:4]
            macro.append(
                np.mean(2 * tp / np.maximum(1, cf[:4].sum(1) + cf[:, :4].sum(0)))
            )
        current = (joint, float(np.mean(macro)))
        if current > best:
            best = current
            chosen = epoch
            torch.save(model.state_dict(), dest / "checkpoint.pt")
        history.append(
            dict(
                epoch=epoch,
                updates=updates,
                exposure=exposure,
                gradient_norm=norm_sum / len(fold["fit"]),
                losses={k: v / len(fold["fit"]) for k, v in loss_sum.items()},
                task_gradient_norms=task_grads,
                class_exposure=class_exposure.tolist(),
                validation_joint=joint,
                validation_part_F1=current[1],
                selected=chosen,
            )
        )
        save(dest / "history.json", history)
        torch.save(
            dict(
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                history=history,
                updates=updates,
                epoch=epoch,
                best=best,
                chosen=chosen,
                torch_rng=torch.get_rng_state(),
                numpy_rng=np.random.get_state(),
                cuda_rng=torch.cuda.get_rng_state_all(),
            ),
            dest / "resume.tmp",
        )
        (dest / "resume.tmp").replace(dest / "resume.pt")
        print("Mask fit", f, arm, epoch, joint, current[1], chosen, flush=True)
    model.load_state_dict(torch.load(dest / "checkpoint.pt", weights_only=True))
    model.eval()
    for c in fold["test"]:
        a, lab, x, card = scene(f, c)
        start = time.monotonic()
        pred, levels = infer(model, a, x, prior)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        save_actor(
            f,
            arm,
            c,
            pred,
            levels,
            dict(
                input_sha256=card["observation_sha256"],
                checkpoint=digest(dest / "checkpoint.pt"),
                seconds=elapsed,
            ),
        )
    save(
        dest / "complete.json",
        dict(
            arm=arm,
            fold=f,
            fit=fold["fit"],
            validation=fold["validation"],
            test=fold["test"],
            seed=SEED + f,
            epochs=cfg["epochs"],
            selected=chosen,
            updates=updates,
            parameters=sum(p.numel() for p in model.parameters()),
            seconds=time.monotonic() - begin,
            checkpoint=digest(dest / "checkpoint.pt"),
        ),
    )


if __name__ == "__main__":
    import sys

    main(int(sys.argv[1]))
