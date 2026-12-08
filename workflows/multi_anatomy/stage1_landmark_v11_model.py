"""Train the archived R2 encoder and M1 head with matched scene updates."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v5_model import CONFIG as V5
from .stage1_landmark_v51_model import batch_inputs, network, semantic_loss
from .stage1_landmark_v51_train import CONFIG as V51
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v9_model import PartEmbedding, instance_loss
from .stage1_landmark_v11_data import PROTOCOL, V9


class JointAnatomicalModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.r2 = network("R2", read_json(V51))
        self.m1 = PartEmbedding(read_json(V9)["embedding_dimension"])

    def forward(self, measured, xyz, instance_cfg=None):
        features = self.r2.features(*measured)
        logits = self.r2.out(features)
        embedding = self.embed(xyz, features, logits.softmax(-1), instance_cfg)
        return logits, embedding

    def embed(self, xyz, features, probabilities, instance_cfg):
        if instance_cfg is not None:
            jitter = instance_cfg["center_jitter_mm"] / instance_cfg["coordinate_scale_mm"]
            xyz = xyz + jitter * torch.randn(1, 3, device=xyz.device)
            features = F.dropout(features, p=instance_cfg["feature_dropout"])
        return self.m1(xyz, features, probabilities)


def initialized(split, device):
    model = JointAnatomicalModel().to(device)
    for key, module in (("R2", model.r2), ("M1", model.m1)):
        entry = split["initialization"][key]
        check(Path(entry["path"]), entry["sha256"])
        module.load_state_dict(torch.load(entry["path"], map_location=device, weights_only=True))
    return model


def geometry(xyz, device):
    return batch_inputs("R2", xyz, read_json(V51), read_json(V5), device)


def centered(xyz, cfg):
    x = xyz.astype(np.float32)
    return ((x - x.mean(axis=0, dtype=np.float64)) / cfg["coordinate_scale_mm"]).astype(np.float32)


def load_training(out, split, cfg, plan, device, encoder_input):
    cases = []
    for sid in split["training"]:
        from .stage1_landmark_v92_evaluate import npz

        actor = out / "actor/fitting" / f"{sid}.npz"
        target = out / "privileged/training" / f"{sid}.npz"
        check(actor, plan["cases"][sid]["actor_sha256"])
        check(target, plan["cases"][sid]["training_target_sha256"])
        public, labels = npz(actor), npz(target)
        np.testing.assert_array_equal(public["vertex_index"], labels["vertex_index"])
        tensor = lambda val: torch.as_tensor(val, device=device)
        pairs = []
        for i in range(int(labels["classes_with_instance_targets"])):
            row = tuple(labels[f"{key}_{i}"] for key in ("points", "groups", "n", "positive", "negative"))
            pairs.append(tuple(int(array) if index == 2 else tensor(array) for index, array in enumerate(row)))
        cases.append({"case": sid, "shape": tensor(centered(public["xyz_mm"], cfg)),
                      "features": tensor(public["features"]), "probability": tensor(public["probability"]),
                      "geometry": geometry(public["xyz_mm"], device) if encoder_input else None,
                      "semantic": tensor(labels["semantic_target"]), "pairs": pairs})
    return cases


def shared_grad(loss, model):
    parameters = tuple(p for name, p in model.r2.named_parameters() if not name.startswith("out."))
    values = torch.autograd.grad(loss, parameters, retain_graph=True)
    return float(torch.stack([g.detach().square().sum() for g in values]).sum().sqrt())


def loss_balance(model, dataset, cfg, protocol):
    rows = []
    for case in dataset:
        logits, embedding = model(case["geometry"], case["shape"])
        semantic = semantic_loss(logits, case["semantic"])
        instance, terms = instance_loss(embedding, case["pairs"], cfg)
        rows.append({"case": case["case"], "semantic_loss": float(semantic.detach()),
                     "instance_loss": float(instance.detach()), "components": terms.detach().tolist(),
                     "semantic_shared_gradient": shared_grad(semantic, model),
                     "instance_shared_gradient": shared_grad(instance, model)})
    median_semantic = float(np.median([r["semantic_shared_gradient"] for r in rows]))
    median_instance = float(np.median([r["instance_shared_gradient"] for r in rows]))
    if not np.isfinite([median_instance, median_semantic]).all() or min(median_instance, median_semantic) <= 0:
        raise ValueError("The two supervised tasks must reach the shared R2 encoder")
    ratio = median_semantic / median_instance
    lo, hi = protocol["unit_weight_gradient_ratio_range"]
    weight = protocol["instance_weight"] if lo <= ratio <= hi else float(np.clip(ratio, lo, hi))
    return weight, rows


def epoch_cases(dataset, order, epoch, alternate_views, schedule):
    for i in order:
        original = dataset[i]
        alternate = alternate_views.get(original["case"]) if alternate_views and epoch % 2 == 0 else None
        yield original, alternate if alternate is not None and schedule == "substitute" else original, False
        if alternate is not None and schedule != "substitute":
            yield original, alternate if schedule == "append" else original, True


def optimize(model, optimizer, dataset, mode, cfg, protocol, weight=1., alternate_views=None,
             *, schedule="substitute", step_log=None):
    rng = np.random.default_rng(protocol["seed"])
    torch.manual_seed(protocol["seed"])
    history, gradient = [], []
    for epoch in range(1, protocol["epochs"] + 1):
        values = []
        order = rng.permutation(len(dataset))
        for step, (parent, case, extra) in enumerate(epoch_cases(dataset, order, epoch, alternate_views, schedule)):
            optimizer.zero_grad(set_to_none=True)
            if mode == "joint":
                logits, embedding = model(case["geometry"], case["shape"], cfg)
            elif mode == "semantic":
                logits = model.r2(*case["geometry"])
            else:
                embedding = model.embed(case["shape"], case["features"], case["probability"], cfg)
            semantic = semantic_loss(logits, case["semantic"]) if mode != "instance" else None
            instance, components = (None, None)
            if mode != "semantic":
                keep = torch.rand(len(embedding), device=embedding.device) < cfg["point_keep_probability"]
                instance, components = instance_loss(embedding, case["pairs"], cfg, keep)
            if mode == "joint" and step == 0 and epoch in (1, protocol["epochs"] // 2, protocol["epochs"]):
                gradient.append({"epoch": epoch, "case": case["case"], "semantic_shared_gradient": shared_grad(semantic, model),
                                 "instance_shared_gradient": shared_grad(instance, model)})
            loss = instance if mode == "instance" else semantic if mode == "semantic" else semantic + weight * instance
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite training loss at {mode} epoch {epoch}")
            loss.backward()
            optimizer.step()
            values.append([float(loss.detach()), float(semantic.detach()) if semantic is not None else 0.0,
                           float(instance.detach()) if instance is not None else 0.0,
                           *(components.detach().tolist() if components is not None else [0.0] * 4)])
            if step_log is not None:
                norms = {}
                for name, group in zip(("R2", "M1"), optimizer.param_groups, strict=True):
                    norms[name] = float(torch.stack([p.grad.detach().square().sum() for p in group["params"]
                                                     if p.grad is not None]).sum().sqrt())
                step_log.append({"epoch":epoch,"step":step,"parent":parent["case"],"view":case["case"],
                                 "extra":extra,"points":len(case["shape"]),
                                 "semantic_points":int((case["semantic"]>=0).sum()),
                                 "sampled_instance_points":sum(int(keep[row[0]].sum()) for row in case["pairs"]),
                                 "loss":values[-1],"gradient_norms":norms})
        history.append(np.mean(values, axis=0).tolist())
        if epoch == 1 or epoch % 6 == 0:
            print(mode, epoch, history[-1], flush=True)
    return history, gradient


def train(out, arm, device, *, seed=None, checkpoint_dir=None, schedule="substitute", expected_weight=None):
    if schedule not in ("substitute", "append", "replay") or (schedule != "substitute" and arm != "J1"):
        raise ValueError("Additional observations require joint training")
    torch.set_num_threads(2)
    split = sealed(out / "split.json")
    plan = sealed(out / "training_inputs.json")
    check(PROTOCOL, split["protocol_sha256"])
    check(out / "split.json", plan["split_sha256"])
    protocol, cfg = read_json(PROTOCOL), read_json(V9)
    if seed is not None:
        protocol["seed"] = seed
    torch.manual_seed(protocol["seed"])
    start = perf_counter()
    model = initialized(split, device)
    dataset = load_training(out, split, cfg, plan, device, encoder_input=arm != "B1")
    alternatives = split.get("alternates", {})
    if schedule == "replay":
        alternate_views = {c["case"]:c for c in dataset if c["case"] in alternatives}
    else:
        alternate_views = dict(zip(alternatives, load_training(
            out, {"training": list(alternatives.values())}, cfg, plan, device, encoder_input=True
        )))
    step_log = [] if schedule != "substitute" else None
    sizes = {key: sum(p.numel() for p in component.parameters()) for key, component in (("R2", model.r2), ("M1", model.m1))}
    history, diagnostics, gradients = {}, [], []
    weight = protocol["instance_weight"]
    semantic_lr = protocol["semantic_learning_rate"]
    instance_lr = protocol["instance_learning_rate"]
    seconds = {}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def run(mode, groups):
        started = perf_counter()
        opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
        history[mode], flow = optimize(model, opt, dataset, mode, cfg, protocol, weight, alternate_views,
                                       schedule=schedule, step_log=step_log)
        gradients.extend(flow)
        seconds[mode] = perf_counter() - started

    semantic_group = {"params": model.r2.parameters(), "lr": semantic_lr}
    instance_group = {"params": model.m1.parameters(), "lr": instance_lr}
    if arm == "J1":
        weight, diagnostics = loss_balance(model, dataset, cfg, protocol)
        if expected_weight is not None and weight != expected_weight:
            raise ValueError(f"Archived common instance weight differed from replay: {weight}")
        run("joint", [semantic_group, instance_group])
    else:
        if arm == "B2":
            run("semantic", [semantic_group])
            with torch.no_grad():
                for case in dataset:
                    case["features"] = model.r2.features(*case["geometry"])
                    case["probability"] = model.r2.out(case["features"]).softmax(-1)
        model.r2.requires_grad_(False)
        run("instance", [instance_group])

    if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
        raise ValueError("Non-finite checkpoint parameters")
    path = (checkpoint_dir or out / "checkpoints") / arm / "checkpoint.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    updates = len(dataset) * protocol["epochs"]
    schedule_info = {}
    if step_log is not None:
        baseline_updates = updates
        additional_updates = len(alternatives) * (protocol["epochs"] // 2)
        updates += additional_updates
        if len(step_log) != updates or sum(r["extra"] for r in step_log) != additional_updates:
            raise ValueError("The paired update schedule changed")
        if any(r["view"] != (alternatives[r["parent"]] if schedule == "append" and r["extra"] else r["parent"])
               for r in step_log):
            raise ValueError("An observation escaped its matched update slot")
        receipt(path.with_name("updates.json"), {"schedule":schedule,"updates":step_log})
        schedule_info = {"schedule":schedule,"original_slots":baseline_updates,
                         "additional_slots":additional_updates,
                         "update_manifest_sha256":file_sha256(path.with_name("updates.json")),
                         "forward_point_exposures":sum(r["points"] for r in step_log),
                         "qualified_semantic_exposures":sum(r["semantic_points"] for r in step_log),
                         "sampled_instance_exposures":sum(r["sampled_instance_points"] for r in step_log),
                         "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type=="cuda" else None}
    checkpoint = path if step_log is None else path.with_suffix(".pending.pt")
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, checkpoint)
    if checkpoint != path:
        checkpoint.replace(path)
    receipt(path.with_name("training.json"), {
        "arm": arm, "training": split["training"], "internal_test_loaded": False,
        "alternate_views": alternatives, "updates_per_alternate_view": protocol["epochs"] // 2 if alternatives else 0,
        "split_sha256": file_sha256(out / "split.json"), "input_sha256": file_sha256(out / "training_inputs.json"),
        "checkpoint_sha256": file_sha256(path), "checkpoint": str(path),
        "parameters": sizes, "updates": {"R2": 0 if arm == "B1" else updates, "M1": updates},
        "runtime_s": perf_counter() - start, "optimization_s": seconds, "device": str(device), "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "seed": protocol["seed"], "epochs": protocol["epochs"], "instance_weight": weight, "gradient_at_initialization": diagnostics,
        "sampled_gradient_flow": gradients, "loss_columns": ["total", "semantic", "instance", "pull", "push", "reg", "hard"],
        "history": history, **schedule_info,
    })
