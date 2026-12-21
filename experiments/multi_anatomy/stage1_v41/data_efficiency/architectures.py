"""Validation-only categorical architecture screen followed by fixed nine-fold refitting."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from data import common_args, digest
from depth_candidates import true_peaks
from engine import fit, geometry_smoke, load_inputs, validation, SEED, ARCHIVE_HASH, THRESHOLDS, write_json
from detector_architectures import NEW
from workflows.multi_anatomy.stage1_learned_surface import decode


DEVELOPMENT_FOLD = 1


def find_fit(root, name, fold):
    return root / "fits/common" / name / f"fold{fold:02d}_n7_r0_scratch"


def export_model(model, fit_folder, held):
    settings = json.loads((fit_folder / "complete.json").read_text())
    model.load_state_dict(torch.load(fit_folder / "best.pt", map_location="cuda", weights_only=True))
    model.eval()
    for case in held:
        ix, valid = case["indices"], case["trace"].valid
        parts, rows, confidences, nones = [], [], [], []
        with torch.inference_mode():
            for k in np.array_split(ix, max(1,(len(ix)+31)//32)):
                logits = model(case["images"][k].float()[:, None])
                if isinstance(logits,tuple):
                    logits=logits[-1]
                depth = logits[:, :-1].masked_fill(~valid,-1e4)
                prob = torch.cat((depth,logits[:, -1:]),dim=1).softmax(dim=1)
                row, confidence, none = decode(prob,2)
                rows.append(row.to(torch.int16).cpu().numpy())
                confidences.append(confidence.cpu().numpy())
                nones.append(none.cpu().numpy())
                parts.append(prob.to(torch.float16).cpu().numpy())
        v = np.concatenate(parts)
        np.savez_compressed(fit_folder / f"{case['entry']['scan']}.predictions.npz",
                           row=np.concatenate(rows), confidence=np.concatenate(confidences),
                           none=np.concatenate(nones), probability=v, indices=ix, frame=case["native_frames"][ix],
                           ranked_peaks=true_peaks(v,valid.cpu().numpy(),.5),
                           threshold=settings["threshold"])


def main():
    p=common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--v40",type=Path,required=True)
    p.add_argument("--job")
    args=p.parse_args()
    parent = args.output.parent / "model_a_architectures"
    args.output = parent
    args.schedule="common"
    args.exposure=768
    args.epochs=8
    args.validate_epochs={2,4,6,8}
    args.batch_size=16
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device=torch.device("cuda")
    data, init = load_inputs(args,device,use_sim=False)
    geometry_smoke(args,data[1],device)
    screen = dict(fold=DEVELOPMENT_FOLD,size=7,repeat=0,arm="scratch",validation_only=True,
                  split=data[0]["folds"][DEVELOPMENT_FOLD])
    ranks=[]
    for arch,factory in NEW.items():
        fit(args,dict(screen,architecture="screen_"+arch),data,init,device,factory)
        card=json.loads((find_fit(parent,"screen_"+arch,DEVELOPMENT_FOLD)/"complete.json").read_text())
        if card["outer"]:
            raise ValueError("Architecture screen accessed outer outcome")
        ranks.append({"architecture":arch,"inner_f1":card["validation_f1"],"selected_epoch":card["selected_epoch"],
                      "selected_threshold":card["threshold"],"parameters":card["parameters"],
                      "checkpoint_sha256":card["checkpoint_sha256"]})
    winner=max(ranks,key=lambda r:(r["inner_f1"],-r["parameters"]))["architecture"]
    write_json(parent/"validation_screen.json",dict(chosen=winner,fold=DEVELOPMENT_FOLD,models=ranks,
                                                   qualified_cache=ARCHIVE_HASH))
    print("Validation-only architecture winner",winner,flush=True)
    order = [winner] + [a for a in NEW if a != winner]
    selections = []
    for split in data[0]["folds"]:
        validators=[]
        for name in order:
            factory=NEW[name]
            record=dict(fold=split["fold"],size=7,repeat=0,arm="scratch",split=split,architecture=name)
            fit(args,record,data,init,device,factory)
            output=find_fit(parent,name,split["fold"])
            card=json.loads((output/"complete.json").read_text())
            validators.append((card["validation_f1"],-card["parameters"],name))
        _, _, chosen = max(validators)
        output=find_fit(parent,chosen,split["fold"])
        held=[s for s in data[1] if s["entry"]["subject"]==split["test"]]
        export_model(NEW[chosen]().to(device),output,held)
        selections.append({"fold":split["fold"],"architecture":chosen,"selection":"own inner validation only"})
        write_json(parent/"nested_architecture_private.json",selections)
    write_json(parent/"nested_choice_counts.json",dict(Counter(r["architecture"] for r in selections)))


if __name__=="__main__":
    main()
