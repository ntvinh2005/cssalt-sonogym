from .common import *
from ..stage1_v44_1.surface_fit import (
    material as original_material,
    lane_roles,
    SurfaceUNet,
    DataLoader,
    TensorDataset,
    Counter,
    F,
    IGNORE,
    decode,
    rec,
    pack,
)

_verified_materials = {}


def material(bank, m, case):
    # Immutable acquisition hashes are checked once per case in this process.
    # Cached image arrays stay memory-mapped; fitting still copies its own batches.
    if case not in _verified_materials:
        _verified_materials[case] = original_material(bank, m, case)
    return _verified_materials[case]


def fit_surface(bank, m, cfg, rad, fit, held, dst):
    assert set(fit).isdisjoint(held)
    f = str(dst.name)
    images = {}
    targets = {}
    indices = {r: [] for r in ("fit", "selection", "calibration")}
    hashes = {}
    for c in fit:
        if c in m["cases"]:
            path = (
                source.V
                / "cases"
                / c
                / "acquisitions"
                / (c + "_raster")
                / "public/frames.jsonl"
            )
            hashes[c] = [
                row["frame_sha256"]
                for row in source.read_jsonl(path)
                if "lane_id" in row
            ]
        else:
            with np.load(bank._folder(c) / "rays.npz") as rays:
                hashes[c] = list(rays["image_sha256"].astype(str))
    occurrences = Counter(h for values in hashes.values() for h in values)
    for c in fit:
        images[c], targets[c], lane, origin = material(bank, m, c)
        roles, _ = lane_roles(
            [
                dict(lane_id=l, calibrated_image_origin_robot_base_mm=o)
                for l, o in zip(lane, origin)
            ],
            cfg["pose_gap_mm"],
            allow_buffer=True,
        )
        roles[np.asarray([occurrences[h] > 1 for h in hashes[c]])] = "buffer"
        for role in indices:
            indices[role].extend((c, i) for i in np.flatnonzero(roles == role))

    def dataset(role):
        rows = indices[role]
        img = torch.from_numpy(np.stack([images[c][i] for c, i in rows]))
        tgt = torch.from_numpy(
            np.stack([targets[c][i] for c, i in rows]).astype(np.int64)
        )
        tgt[tgt < 0] = IGNORE
        return TensorDataset(img, tgt)

    train, val, cal = (dataset(r) for r in indices)
    actual = sorted(set(c for c, i in indices["fit"]))
    seed = cfg["seed"] + 7
    torch.manual_seed(seed)
    model = SurfaceUNet().cuda()
    batches = DataLoader(
        train,
        batch_size=cfg["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=0.01
    )
    history = []
    win = float("inf")
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        tot = torch.zeros(2, device="cuda", dtype=torch.float64)
        for x, y in batches:
            x = x.cuda().float()
            y = y.cuda()
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y, ignore_index=IGNORE, reduction="sum")
            n = (y != IGNORE).sum()
            (loss / n.clamp_min(1)).backward()
            opt.step()
            tot += torch.stack([loss.detach(), n])
        model.eval()
        vs = 0.0
        with torch.inference_mode():
            for x, y in DataLoader(val, batch_size=cfg["batch_size"]):
                vs += float(
                    F.cross_entropy(
                        model(x.cuda().float()),
                        y.cuda(),
                        ignore_index=IGNORE,
                        reduction="sum",
                    )
                )
        vl = vs / int((val.tensors[1] != IGNORE).sum())
        history.append([epoch, float(tot[0] / tot[1]), vl])
        if vl < win:
            win, chosen = vl, epoch
            torch.save(model.state_dict(), dst / "checkpoint.pt")
        save(dst / "history.json", history)
        print("Surface refit", f, epoch, chosen, flush=True)
    model.load_state_dict(torch.load(dst / "checkpoint.pt", weights_only=True))

    def outputs(data):
        ans = [[], [], []]
        with torch.inference_mode():
            for x in data.split(cfg["batch_size"]):
                for a, v in zip(ans, decode(model(x.cuda().float()).softmax(1), rad)):
                    a.append(v.cpu().numpy())
        return [np.concatenate(a) for a in ans]

    row, sc, no = outputs(cal.tensors[0])
    gt = cal.tensors[1].numpy()
    valid = gt >= 0
    pos = valid & (gt < 200)
    correct = pos & (abs(row - gt) * cfg["spacing_mm"] <= cfg["matching_mm"])
    curve = []
    for t in np.linspace(0, 1, 101):
        accept = (sc >= t) & (sc > no) & valid
        tp = int((accept & correct).sum())
        curve.append(
            (
                2 * tp / max(1, int(accept.sum() + pos.sum())),
                tp / max(1, int(accept.sum())),
                float(t),
            )
        )
    threshold = max(curve)[2]
    res = {}
    for c in held:
        x, gt, _, _ = material(bank, m, c)
        pose = (
            arrays(V44 / "bank" / c / "data.npz")
            if c in m["cases"]
            else bank.public(c)[1]
        )
        r, s, n = outputs(torch.from_numpy(np.array(x)))
        accepted = np.where((s >= threshold) & (s > n), r, 255).astype(np.uint8)
        obs = pack(rec.raw_cloud(pose, (r, s, n), threshold, rec.configuration()))
        np.savez_compressed(dst / (c + ".npz"), surface=accepted, **obs)
        z = score.surface_outcomes(
            gt, np.stack([accepted, accepted, np.ones_like(accepted)], -1)
        )
        res[c] = [
            z[k]
            for k in (
                "context_accepted_within_1mm",
                "context_qualified_accepted",
                "context_references_within_1mm",
                "references",
            )
        ]
    assert set(actual) <= set(fit)
    save(
        dst / "result.json",
        dict(
            fit=fit,
            active=actual,
            exposures=len(train) * cfg["epochs"],
            updates=len(batches) * cfg["epochs"],
            selected=chosen,
            threshold=threshold,
            seed=seed,
            checkpoint=digest(dst / "checkpoint.pt"),
            counts={r: len(v) for r, v in indices.items()},
            surface=res,
        ),
    )
