"""Fuse real-adapted Model A returns and replay frozen P2 on held simulation."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.multi_anatomy.stage1_v39.structure.archives import (
    arrays, digest, index_for, score, sealed, verified, verified_arrays,
)
from workflows.multi_anatomy.stage1_landmark_v6_data import check, fusion_membership
from workflows.multi_anatomy.stage1_landmark_v12_train import load_joint, prediction
from workflows.multi_anatomy.stage1_landmark_v13_evaluate import maps
from workflows.multi_anatomy.stage1_landmark_v134a_evaluate import perfect_mask
from workflows.multi_anatomy.stage1_landmark_v151 import load_stage
from workflows.multi_anatomy.stage1_landmark_v161 import V160
from workflows.multi_anatomy.stage1_landmark_v162_reproduce import V161
from workflows.multi_anatomy.stage1_landmark_v163_reproduce import V162, archived
from workflows.multi_anatomy.stage1_landmark_v164_actor import P2, V163
from workflows.multi_anatomy.stage1_learned_surface import decode
from workflows.multi_anatomy.stage1_model_a_v2 import WideSurfaceUNet, raw_cloud
from workflows.multi_anatomy.stage1_model_a_v2_actor import numbering
from workflows.multi_anatomy.stage1_model_a_v3 import configuration
from workflows.multi_anatomy.stage1_multilane_clouds import fuse, read_cloud

SOURCE = "stage1-model-a-v3-20261211"
V17 = "stage1-model-b-v17-20261211"
LONG = "stage1-model-b-v13-9-20261208"
V11 = "stage1-model-b-v11-1-20261207"
STAGE = "retrospective"
THRESHOLD = .45
BATCH = 32
SEED = 40907


def save_json(path, record):
    path.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n")


def inputs(args):
    root = args.root
    v4 = args.v4
    dataset_path = root / SOURCE / "dataset.json"
    dataset = sealed(dataset_path)
    p2_archive = sealed(root / V163 / "development.json")
    v4_cohort = sealed(v4 / "cohort.json")
    membership = set(args.adapt_fit.parts)
    if args.adapt_fit.name != "fold_00" or "finetune" not in membership:
        raise ValueError("The authorized experiment preselects the full fine-tuned fold 0.")
    fit = json.loads((args.adapt_fit / "complete.json").read_text())
    if fit["method"] != "finetune" or fit["fold"]["fold"] != 0:
        raise ValueError("Adaptation checkpoint is outside the frozen method and fold.")
    source_checkpoint = v4 / "training/matched/A/fits/final/A2/checkpoint.pt"
    version = sealed(source_checkpoint.with_name("seal.json"))
    trained = args.adapt_fit / "best.pt"
    check(source_checkpoint, version["checkpoint"])
    check(trained, fit["checkpoint_sha256"])
    if fit["initialization_sha256"] != version["checkpoint"] or version["threshold"] != THRESHOLD:
        raise ValueError("Fine-tuned model does not match verified V4 A ancestry.")
    model_b = root / LONG / "models/J-Long/J1/checkpoint.pt"
    long_card = sealed(model_b.with_name("training.json"))
    check(model_b, long_card["checkpoint_sha256"])
    decoder_path = root / V11 / "split.json"
    decoder = sealed(decoder_path)
    setup = load_stage(root, STAGE)[4]
    fitted_dir, _ = archived(root, STAGE)
    fitted = sealed(fitted_dir / "fitting.json")
    # All 12 were already a distinct retrospective cohort in the original
    # downstream release, unlike the four downstream calibration cases.
    cohort = sorted(case for case, meta in dataset["cases"].items() if meta["cohort"] == STAGE)
    if set(cohort) != set(fitted["held"]) or set(cohort) != set(setup["validation"]):
        raise ValueError("Archived retrospective membership changed.")
    if not set(cohort) <= set(v4_cohort["historical_held"]):
        raise ValueError("V4 ancestry has no independently held role for this cohort.")
    excluded = set(v4_cohort["fit_28"]) | set(long_card["training"]) | set(decoder["training"])
    excluded |= set(fitted["fit"]) | set(setup["fit"])
    selected = sorted(set(cohort) - excluded)
    if len(selected) != 12 or p2_archive["historical"]["chosen"] != "V163-H2":
        raise ValueError("Retrospective eligibility or historical actor policy changed.")
    if set(p2_archive["evaluation"]) != {f"fold-{i}" for i in range(4)}:
        raise ValueError("The historical actor was not locked from the four D28 folds.")
    allowed_decoder = {k: decoder[k] for k in ("decoder", "decoder_factor")}
    context = dict(model_b=model_b, setup=setup, fit=fitted, graph=sealed(root / V161 / "protocol.json"),
                   solver=sealed(root / V160 / "protocol.json"),
                   p2_protocol=sealed(root / V163 / "protocol.json"),
                   retain_h3=bool(p2_archive["historical"]["h3_active"]), decoder=allowed_decoder)
    lineage = dict(selected=selected, pretrained_checkpoint_sha256=version["checkpoint"],
                   adapted_checkpoint_sha256=fit["checkpoint_sha256"],
                   frozen_operating_mass=THRESHOLD, frozen_none_margin="positive mass above NONE",
                   stage=STAGE, altered_policy=False,
                   files={str(path):digest(path) for path in (
                       dataset_path, args.adapt_fit/"complete.json", source_checkpoint.with_name("seal.json"),
                       v4/"cohort.json", model_b.with_name("training.json"), decoder_path,
                       root/V162/"actor"/STAGE/"fitting.json", root/V163/"development.json")})
    return dataset, selected, {"v4_a": source_checkpoint, "finetune_fold0": trained}, context, lineage


def apply_p2(raw, fused, context, joint):
    xyz = fused["xyz_mm"]
    mapped = fusion_membership(raw, fused, 1.5)
    geo = {"xyz": xyz, "vertex_index": np.arange(len(xyz))}
    if not len(xyz):
        empty = np.empty(0, dtype=np.int8)
        return {**geo, "xyz_mm": xyz, "semantic": empty, "level": empty, "side": empty,
                "membership": np.empty(0, dtype=int), "raw_to_fused": mapped}, None
    pred = prediction(geo, context["decoder"], joint, torch.device("cpu"))
    _, predictions = numbering(pred, raw, mapped, context["setup"], context["fit"],
                               context["graph"], context["solver"], context["retain_h3"],
                               context["p2_protocol"]["h3_edge_penalty_nats"], record_rejections=True)
    result = predictions["arms"][P2]["numbering"]
    level, relative, side, _ = maps(pred,result)
    return {**pred,"level":level,"relative":relative,"side":side,"raw_to_fused":mapped}, result


def smoke(root, case, context, joint):
    archive = root / SOURCE / "pipeline/E1" / case
    card = sealed(archive / "actor.json")
    stored = archive / "prediction.npz"
    verified(stored, card["sha256"])
    geometry = Path(card["reconstruction_dir"])
    record = sealed(geometry / "actor.json")
    for name in ("A_raw.npz","A_fused.npz"):
        check(geometry/name,record["files"][name])
    raw, fused = (read_cloud(geometry/f"A_{part}.npz") for part in ("raw", "fused"))
    pred, _ = apply_p2(raw, fused, context, joint)
    original = arrays(stored)
    for field in ("xyz_mm", "vertex_index", "semantic", "membership", "level", "side", "raw_to_fused"):
        np.testing.assert_array_equal(pred[field], original[field], err_msg=f"Archived E1 P2 parity for {case} {field}")
    return {"case":case,"checked":True,"actor_sha256":card["sha256"],"vertices":len(pred["xyz_mm"])}


@torch.inference_mode()
def estimate(detector, images):
    values = []
    for start in range(0, len(images), BATCH):
        x = torch.from_numpy(np.asarray(images[start:start+BATCH], dtype=np.float32)).cuda()
        logits = detector(x).float()
        values.append([item.cpu().numpy() for item in decode(logits.softmax(dim=1), 2)])
    return [np.concatenate(batch) for batch in zip(*values, strict=True)]


def actor(args):
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("Allocated CUDA is required for the fixed full-frame inference.")
    dataset, cohort, paths, context, lineage = inputs(args)
    args.output.mkdir(parents=True, exist_ok=True)
    joint = load_joint(context["model_b"], torch.device("cpu"))
    lineage["archived_same_actor_smoke"] = smoke(args.root, cohort[0], context, joint)
    save_json(args.output / "lineage.json", lineage)
    print("Exact archived E1 re-computation checked; start altered detector paths", flush=True)
    bank = {}
    config = configuration()
    if config["voxel_mm"] != 1.5:
        raise ValueError("Unexpected archived fusion scale.")
    for arm, checkpoint in paths.items():
        destination = args.output / arm / "actor"
        destination.mkdir(parents=True, exist_ok=True)
        net = WideSurfaceUNet().cuda().eval()
        state = torch.load(checkpoint, map_location="cuda", weights_only=True)
        net.load_state_dict(state)
        bank[arm] = {}
        for case in cohort:
            start = perf_counter()
            folder = args.root / SOURCE / "supervision" / case
            for file in ("images.npy","rays.npz"):
                verified(folder/file, dataset["cases"][case]["files"][file])
            images = np.load(folder/"images.npy", mmap_mode="r")
            with np.load(folder/"rays.npz", allow_pickle=False) as record:
                rays = {k:record[k] for k in ("frame","lane","origin","basis")}
            if len(images) != len(rays["frame"]):
                raise ValueError("Actor image and pose count mismatch.")
            decoded = estimate(net, images)
            raw = raw_cloud(rays, decoded, THRESHOLD, config, adaptive=False)
            if len(raw["xyz_mm"]):
                fused = fuse(raw, 1.5)
            else:
                fused = {"xyz_mm": np.empty((0, 3), dtype=np.float32)}
            pred, result = apply_p2(raw, fused, context, joint)
            point_file = destination / f"{case}.npz"
            raw_file = destination / f"{case}_raw.npz"
            np.savez_compressed(point_file, **{k:pred[k] for k in
                                ("xyz_mm","vertex_index","semantic","membership","level","side","raw_to_fused")})
            np.savez_compressed(raw_file, **raw)
            bank[arm][case] = {"points_sha256":digest(point_file),"raw_sha256":digest(raw_file),
                               "frames":len(images),"raw":len(raw["xyz_mm"]),"fused":len(fused["xyz_mm"]),
                               "qualified_anchor":bool((result or {}).get("anchor",{}).get("valid")),
                               "seconds":perf_counter()-start}
            print(arm, case, len(images), len(raw["xyz_mm"]), len(fused["xyz_mm"]), flush=True)
    save_json(args.output/"actor_lock.json", {"lineage_sha256":digest(args.output/"lineage.json"),"arms":bank})


def domain(actor, ref):
    index = index_for(actor["xyz_mm"],ref) if len(actor["xyz_mm"]) else np.full(len(ref["part"]),-1)
    if len(actor["xyz_mm"]):
        seen, _, correct = score({"part":actor["semantic"],"side":actor["side"]}, actor["level"],index,ref)
    else:
        seen = correct = index >= 0
    return seen, correct, index


def native(geometry, raw, pred):
    if not len(pred["xyz_mm"]):
        return 0, 0
    fused = fuse(raw,1.5)
    np.testing.assert_array_equal(fused["xyz_mm"],pred["xyz_mm"])
    reference, _ = geometry.native(raw,fused,pred)
    qualified = perfect_mask(pred,reference).target & (reference["side"] >= 0)
    side = np.where(pred["semantic"]==2,2,pred["side"])
    good = qualified & (pred["semantic"]==reference["part"]) & (pred["level"]==reference["owner"]) & (side==reference["side"])
    return int(good.sum()),int(qualified.sum())


def compare(rows, method, control):
    by_arm = {arm:{row["case"]:row for row in rows if row["arm"]==arm} for arm in (method,control)}
    cases = sorted(by_arm[method])
    if cases != sorted(by_arm[control]) or len(cases) != 12:
        raise ValueError("Paired case inventory does not match the fixed subset.")
    paired = [(by_arm[method][case],by_arm[control][case]) for case in cases]
    draws = np.random.default_rng(SEED).integers(len(cases),size=(10000,len(cases)))
    denom = np.array([a["lumbar_den"] for a,b in paired])
    diff = np.array([a["lumbar_correct"]-b["lumbar_correct"] for a,b in paired])
    interval = np.quantile(100*diff[draws].sum(axis=1)/denom[draws].sum(axis=1),[.025,.975])
    return {"absolute_change_pp":100*float(diff.sum()/denom.sum()),"ci95_pp":interval.tolist(),
            "improved":int((diff>0).sum()),"deteriorated":int((diff<0).sum())}


def evaluate(args):
    # NIfTI surfaces and reference ownership are opened only by this phase,
    # after both complete actor paths have been sealed.
    from workflows.multi_anatomy.stage1_model_a_v2_evaluate import Geometry
    dataset = sealed(args.root/SOURCE/"dataset.json")
    lineage = json.loads((args.output/"lineage.json").read_text())
    bank = json.loads((args.output/"actor_lock.json").read_text())
    verified(args.output/"lineage.json",bank["lineage_sha256"])
    rows = []
    for case in lineage["selected"]:
        ref, _ = verified_arrays(args.root/V17/"evaluation"/f"{case}.npz","reference_sha256")
        measured_v34, _ = verified_arrays(Path(sealed(args.shared/"sonogym-v34/repair/actor_seal.json")["maps"][case]).with_suffix(".npz"))
        v34 = {"xyz_mm":measured_v34["xyz_mm"],"semantic":measured_v34["part"],"side":measured_v34["side"],
               "level":measured_v34["levels"][0]}
        present, correct, index = domain(v34,ref)
        np.testing.assert_array_equal(index,ref["E0_fixed_index"])
        values = {"archived_v34":(v34,present,correct,None)}
        archived = args.root/SOURCE/"pipeline/E0"/case
        record = sealed(archived/"actor.json")
        verified(archived/"prediction.npz",record["sha256"])
        p2 = arrays(archived/"prediction.npz")
        p2_support, p2_correct, p2_index = domain(p2,ref)
        np.testing.assert_array_equal(p2_index,ref["E0_fixed_index"])
        np.testing.assert_array_equal(p2_correct,ref["E0_fixed_correct"])
        values["archived_e0_p2"] = (p2,p2_support,p2_correct,None)
        where = args.root/SOURCE/"supervision"/case/"rays.npz"
        verified(where,dataset["cases"][case]["files"]["rays.npz"])
        geometry = Geometry(args.root,case,dataset["cases"][case],arrays(where))
        for arm in ("v4_a","finetune_fold0"):
            folder = args.output/arm/"actor"
            saved = folder/f"{case}.npz"
            raw_file = folder/f"{case}_raw.npz"
            verified(saved,bank["arms"][arm][case]["points_sha256"])
            verified(raw_file,bank["arms"][arm][case]["raw_sha256"])
            pred = arrays(saved)
            matched, good, _ = domain(pred,ref)
            val = native(geometry,arrays(raw_file),pred)
            values[arm] = (pred,matched,good,val)
        frozen = values["v4_a"]
        lumbar = ref["part"] < 3
        for arm,(actor,matched,chosen,val) in values.items():
            shared_support = lumbar & matched & frozen[1]
            prior_correct = frozen[2] & lumbar
            rows.append({"case":case,"arm":arm,"lumbar_den":int(lumbar.sum()),
                         "lumbar_matched":int((lumbar&matched).sum()),"lumbar_correct":int((lumbar&chosen).sum()),
                         "full_den":int(len(lumbar)),"full_correct":int(chosen.sum()),
                         "abstained_lumbar":int(np.sum(lumbar & matched & (actor["level"][np.maximum(domain(actor,ref)[2],0)] <= 0))) if len(actor["xyz_mm"]) else 0,
                         "fixed_gained_vs_v4":int(np.sum(chosen&~prior_correct&lumbar)),
                         "fixed_damaged_vs_v4":int(np.sum(~chosen&prior_correct)),
                         "shared_correct_vs_v4":int(np.sum(chosen&prior_correct&shared_support)),
                         "shared_correct_v4_den":int(np.sum(prior_correct&shared_support)),
                         "native_joint":None if val is None else val[0],"native_den":None if val is None else val[1]})
        print("Scored held retrospective case",case,flush=True)
    with (args.output/"per_anatomy.csv").open("w",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    totals = {}
    for arm in sorted({r["arm"] for r in rows}):
        rr = [r for r in rows if r["arm"] == arm]
        source = {key:sum(r[key] for r in rr if r[key] is not None)
                  for key in rr[0] if key not in ("case","arm")}
        source["fixed_macro"] = float(np.mean([r["lumbar_correct"]/r["lumbar_den"] for r in rr]))
        source["below20"] = sum(r["lumbar_correct"]/r["lumbar_den"] < .20 for r in rr)
        totals[arm] = source
    result = {"anatomies":12,"scope":"historical retrospective only; V16.4 P2; unchanged V17 reference subset",
              "paired_resamples":10000,"paired_seed":SEED,"modes":totals,
              "fine_tune_vs_frozen":compare(rows,"finetune_fold0","v4_a"),
              "fine_tune_vs_archived_p2":compare(rows,"finetune_fold0","archived_e0_p2")}
    save_json(args.output/"summary.json",result)
    print(json.dumps(result,indent=2),flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("actor","evaluate"))
    for key in ("root","shared","v4","adapt-fit","output"):
        ap.add_argument("--"+key,type=Path,required=True)
    args = ap.parse_args()
    (actor if args.phase=="actor" else evaluate)(args)


if __name__ == "__main__":
    main()
