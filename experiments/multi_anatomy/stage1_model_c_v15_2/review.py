"""Export measured maps and example predictions without changing the viewer."""

import argparse
import base64
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

from experiments.multi_anatomy.stage1_model_b_v14_3_v14_4.replay_review import layer
from run_stage1_confirmation import read_json
from workflows.multi_anatomy.stage1_landmark_v6_data import sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v92_evaluate import npz
from workflows.multi_anatomy.stage1_multilane_review import cameras
from workflows.multi_anatomy.stage1_transition_v152_data import CASE_LABELS, PIXEL_MM, SPEC
from workflows.multi_anatomy.stage1_transition_v152_evaluate import AXIS, error_stats, held_prediction
from workflows.multi_anatomy.stage1_transition_v152_model import ARMS, load_case, observation_filter, projected

COLORS = ("#ffc359", "#44e6dc")


def table(path,rows):
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compose_tables(out,results):
    numbers = []
    recognitions = []
    localizations = []
    for sid,row in results["cases"].items():
        for arm,result in row["numbering"].items():
            s = result["score"]
            z = s["domains"]["target_semantic"]
            index = result["candidate_index"]
            numbers.append({"anatomy":sid,"arm":arm,"candidate_rank":None if index is None else index+1,
                            "qualified":z["qualified"],"assigned":z["assigned"],"correct":z["correct"],
                            "L5_correct":s["L5_first_correct"],"strict":s["numbered_50"],
                            "eligible_structures":s["eligible_instances"],
                            "systematic_shift":s["domain_systematic_shifts"]["target_semantic"],
                            "candidate_ceiling":row["numbering"]["pool_oracle"]["score"]["domains"]["target_semantic"]["correct"],
                            "perfect":row["perfect"],**{f"{ref}_{k}":v for ref,t in result["transitions"].items() for k,v in t.items()}})
        for arm,roles in row["recognition"].items():
            for scope,stat in roles.items():
                recognitions.append({"anatomy":sid,"arm":arm,"scope":scope,
                                     **{k:v for k,v in stat.items() if k!="counts"},
                                     **{f"{k}_{metric}":v for k,z in stat["counts"].items() for metric,v in z.items()}})
                loc = row["localization"][arm][scope]
                center = loc.get("center_error_mm",[None]*3)
                localizations.append({"anatomy":sid,"arm":arm,"scope":scope,"supported":loc["supported"],
                                      "margin_pass":loc["passed_margin_checks"],"accepted_negative":loc["wrong_category_accepted"],
                                      "accepted_ambiguous":loc["ambiguous_accepted"],"center_cranial_mm":center[0],
                                      "center_lateral_mm":center[1],"center_posterior_mm":center[2],
                                      "center_euclidean_mm":loc.get("center_euclidean_mm"),
                                      **{f"{n}_3D_median_mm":v["world_cranial_lateral_posterior_mm"]["euclidean_median"]
                                         if v["world_cranial_lateral_posterior_mm"] else None for n,v in loc["errors"].items()}})
    for name,rows in (("numbering",numbers),("recognition",recognitions),("localization",localizations)):
        table(out/f"{name}.csv",rows)


def map_viewer(out):
    folder = out/"review"/"maps"
    template = Path("workflows/multi_anatomy/stage1_multilane_viewer.html").read_text().replace(
        "Float32Array.from(decode(l.xyz,Int16Array),v=>v/10)",
        "Float32Array.from(decode(l.xyz,Float32Array),(v,i)=>v-l.origin[i%3])").replace(
        "Anatomy · evaluator only","Vertebral level")
    decks = {"predictions":{},"evaluator":{}}
    camera = {k:v.tolist() for k,v in cameras(np.array([[0,0,-1],[1,0,0],[0,-1,0]])).items()}
    for f in sorted((folder/"measured").glob("*.npz")):
        data = npz(f)
        xyz = data["xyz_mm"]
        origin = xyz.mean(0).tolist()
        layers = {}
        diagnostics = {}
        for label,values in data.items():
            if label in ("xyz_mm","vertex_index","membership"):
                continue
            if label!="B0" and np.array_equal(data["B0"],values):
                continue
            key = "A_fused" if label=="B0" else label
            layers[key] = layer(xyz,origin,label.replace("_"," "),[.36,.61,.8],values)
        np.testing.assert_array_equal(xyz,np.frombuffer(base64.b64decode(layers["A_fused"]["xyz"]),
                                                        dtype="<f4").reshape(xyz.shape))
        ref = npz(folder/"evaluator"/f.name)
        np.testing.assert_array_equal(data["vertex_index"],ref["vertex_index"])
        for label,values in ref.items():
            if label.startswith(("B1","pool_oracle")):
                diagnostics[label] = layer(xyz,origin,label.replace("_"," "),[.29,.79,.54],values)
        diagnostics["qualified_reference"] = layer(xyz,origin,"Qualified reference",[.75,.75,.75],ref["reference_level"])
        for mode in decks:
            decks[mode][f.stem] = {"layers":{**layers,**(diagnostics if mode=="evaluator" else {})},"cameras":camera}
    for mode,scenes in decks.items():
        (folder/f"{mode}.html").write_text(template.replace("__DATA__",json.dumps(scenes,separators=(",",":"))))


def heat_overlay(ax,raw,p,k):
    ax.imshow(raw,cmap="gray",extent=(-.5,149.5,199.5,-.5))
    positions = {int(j):i for i,j in enumerate(p["inferred"])}
    if k not in positions:
        return "window unavailable"
    for j,color in enumerate(COLORS):
        grid = p["heatmaps"][positions[k],j]/255.
        overlay = np.zeros((*grid.shape,4))
        overlay[:,:,:3] = to_rgb(color)
        overlay[:,:,3] = .60*grid**4
        ax.imshow(overlay,extent=(-.5,149.5,199.5,-.5))
        ax.scatter(*p["uv"][k,j],edgecolors=color,facecolors="none",s=42,linewidths=1.1)
    return f"score {p['score'][k]:.3f}"


def frame_panels(out,sid,indices,title,public,a,source,policy):
    review = out/"review"/"images"
    review.mkdir(parents=True,exist_ok=True)
    paths = {}
    for kind,ncol in (("predictions",3),("evaluator",2)):
        fig,axs = plt.subplots(len(indices),ncol,figsize=(3*ncol,2.75*len(indices)),squeeze=False,layout="constrained")
        for row,(k,note) in enumerate(indices):
            axes = axs[row]
            raw = public[k]
            header = f"{sid} · frame {a['frame'][k]} · lane {a['lane'][k]} · station {a['station'][k]}"
            for ax in axes:
                ax.set_axis_off()
            axes[0].imshow(raw,cmap="gray")
            axes[0].set_title(header+("\n"+note if kind=="evaluator" else ""),fontsize=8)
            if kind=="predictions":
                for ax,(arm,p) in zip(axes[1:],source.items(),strict=True):
                    msg = heat_overlay(ax,raw,p,k)
                    ax.set_title(f"{arm} · {msg}\nthreshold {policy['arms'][arm]['threshold']:.2f}",fontsize=9)
            else:
                axes[1].imshow(raw,cmap="gray")
                axes[1].set_title(CASE_LABELS[a["category"][k]],fontsize=9)
                if a["category"][k]==1:
                    for j,color in enumerate(COLORS):
                        axes[1].scatter(*a["uv"][k,j],edgecolors=color,facecolors="none",s=42)
                        axes[1].scatter(*a["echo_uv"][k,j],c=color,s=15,marker="+")
        fig.suptitle("B-mode predictions · L5 gold, S1 cyan" if kind=="predictions"
                     else "Evaluator proxy targets · circles: projected margins · plus: paired Model A echoes",fontsize=11)
        path = review/f"{title}_{kind}.png"
        fig.savefig(path,dpi=120)
        plt.close(fig)
        paths[kind] = str(path.relative_to(out))
    return paths


def example_frames(out,freeze,policy,cfg):
    plan = ("s1391","s0703","s1029")
    examples = {}
    for sid in plan:
        a = load_case(out,sid)
        public = sealed(out/"public"/f"{sid}.json")
        with np.load(Path(public["public"])/"ultrasound.npz",allow_pickle=False) as stream:
            raw = stream["ultrasound"][a["frame"]]
        source = {arm:held_prediction(out,freeze,arm,sid) for arm in ARMS}
        labels = a["category"]
        common = a["windows"][:,0]>=0
        p = source["C2"]
        score = p["score"]
        threshold = policy["arms"]["C2"]["threshold"]
        passed = observation_filter(p,threshold,cfg)
        picks = []
        for label,eligible,highest in (
            ("Supported detection",common&(labels==1)&passed,True),
            ("L4–L5 false positive",common&(labels==2)&(score>=threshold),True),
            ("L4–L5 comparator",common&(labels==2),True),
            ("Missed support",common&(labels==1)&~passed,False),
            ("Ambiguous",common&(labels==0),True),
        ):
            ix = np.flatnonzero(eligible)
            if len(ix) and not (label=="L4–L5 comparator" and any("false positive" in n for _,n in picks)):
                picks.append((int(ix[np.argmax(score[ix]) if highest else np.argmin(score[ix])]),label))
        if picks:
            examples[sid] = frame_panels(out,sid,picks,sid,raw,a,source,policy)
        if sid=="s1391":
            pos = np.flatnonzero(common&(labels==1))
            center = min(pos,key=lambda j:abs(a["frame"][j]-420)) if len(pos) else np.flatnonzero(common)[0]
            indices = [(int(j),"Ordered sweep") for j in a["windows"][center]]
            examples["s1391_sequence"] = frame_panels(out,sid,indices,"s1391_sequence",raw,a,source,policy)
    return examples


def plot_landmarks(out):
    folder = out/"review"
    fig = plt.figure(figsize=(11,5),layout="constrained")
    audit = sealed(out/"actor"/"s1391.json")
    for i,arm in enumerate(ARMS,1):
        ax = fig.add_subplot(1,2,i,projection="3d")
        data = audit["arms"][arm]["measurement"]
        for a,b in data.get("pairs_mm",[]):
            segment = np.vstack((a,b)).T
            ax.plot(*segment,color="#547894",alpha=.5)
            ax.scatter(*a,color=COLORS[0],s=8)
            ax.scatter(*b,color=COLORS[1],s=8)
        if "center_mm" in data:
            c = np.array(data["center_mm"])
            ax.scatter(*c,color="#be4294",marker="x",s=65)
            for r,style in ((2,"-"),(5,"--")):
                ax.plot(*np.vstack((c-[r,0,0],c+[r,0,0])).T,style,color="#be4294",label=f"{r} mm assumed radius")
            ax.legend(loc="upper left",fontsize=7)
        ax.set(xlabel="Robot X (mm)",ylabel="Robot Y (mm)",zlabel="Robot Z (mm)",
               title=f"{arm} · {len(data['accepted'])} frames after margin checks\n{data['reason']}")
    fig.savefig(folder/"s1391_predicted_3d.png",dpi=135)
    plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
    for arm in ARMS:
        history = sealed(out/"models"/arm/"training.json")
        rows = np.asarray(history["train_loss"])
        marks = history["calibration_loss"]
        for i,name in enumerate(("classification","heatmap")):
            ax = axes[i]
            ax.plot(rows[:,0].reshape(-1,25).mean(1),rows[:,i+2].reshape(-1,25).mean(1),label=f"{arm} training")
            ax.scatter([x["step"] for x in marks],[x[name] for x in marks],marker="x",label=f"{arm} calibration")
            ax.set(xlabel="Optimizer update",ylabel="Cross-entropy",title=name.title())
    axes[1].legend(fontsize=8)
    fig.savefig(folder/"training_losses.png",dpi=135)
    plt.close(fig)


def spatial_summary(out,freeze,policy,cfg):
    result = {}
    for arm in ARMS:
        images,world = [],[]
        for sid in sealed(out/"split.json")["held"]:
            a = load_case(out,sid)
            pred = held_prediction(out,freeze,arm,sid)
            selected = observation_filter(pred,policy["arms"][arm]["threshold"],cfg) & (a["category"]==1)
            projected_peaks = projected(a,pred["uv"])
            images.append(pred["uv"][selected]-a["uv"][selected])
            world.append((projected_peaks[selected]-a["xyz"][selected])*AXIS)
        image = np.concatenate(images)
        xyz = np.concatenate(world)
        result[arm] = {}
        for j,name in enumerate(("L5","S1","midpoint")):
            points = image[:,j] if j<2 else image.mean(1)
            mm = xyz[:,j] if j<2 else xyz.mean(1)
            result[arm][name] = {"image_pixels":error_stats(points),"image_mm":error_stats(points*PIXEL_MM),
                                 "world_cranial_lateral_posterior_mm":error_stats(mm)}
    receipt(out/"localization_summary.json",result)


def review(out):
    e = sealed(out/"evaluator.json")
    compose_tables(out,e)
    map_viewer(out)
    plot_landmarks(out)
    p = sealed(out/"policy.json")
    f = sealed(out/"inference_freeze.json")
    cfg = read_json(SPEC)
    spatial_summary(out,f,p,cfg)
    examples = example_frames(out,f,p,cfg)
    receipt(out/"review"/"example_manifest.json",examples)


if __name__=="__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("out",type=Path)
    review(arg.parse_args().out)
