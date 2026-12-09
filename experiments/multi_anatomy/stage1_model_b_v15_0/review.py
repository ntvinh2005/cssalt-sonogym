"""Render the archived B-mode examples and evaluator-only overlays."""

import argparse
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from run_stage1_confirmation import read_json
from workflows.multi_anatomy.stage1_landmark_v6_data import sealed
from workflows.multi_anatomy.stage1_landmark_v92_evaluate import npz

COLOR = {25:"#56b4e9",26:"#58d7ba",27:"#e7a756",28:"#ae94f1",29:"#e16eac",
         30:"#80bd4b",31:"#b5c9ff"}
NAME = {25:"Sacrum",26:"S1",27:"L5",28:"L4",29:"L3",30:"L2",31:"L1"}


def bmode(ax, img, title, *, detail=False):
    v = np.quantile(img,[.01,.995])
    ax.imshow(img,cmap="gray",vmin=v[0],vmax=max(v[0]+1e-4,v[1]),interpolation="nearest")
    ax.set_title(title,fontsize=9)
    if detail:
        ax.set_xticks([25,75,125],[-25,0,25])
        ax.set_yticks([0,50,100,150],[0,25,50,75])
        ax.set_xlabel("Image width (mm)")
        ax.set_ylabel("Depth (mm)")
    else:
        ax.set_axis_off()


def pixel(chords, frame):
    rotation=np.array(frame["rotation"])
    xyz=(np.asarray(chords)-frame["origin_mm"])@rotation
    return xyz*[2,1,2]+[75,0,0]


def details(folder, card, frames, data, label, fid):
    f=frames[fid]
    close=[i for i,r in frames.items() if r["lane"]==f["lane"] and abs(i-fid)<=2 and f"{i}_bmode" in data]
    fig=plt.figure(figsize=(14,8.3), layout="constrained")
    layout=fig.add_gridspec(2,4,height_ratios=[2.3,1])
    ax=[fig.add_subplot(layout[0,i],projection="3d" if i==3 else None) for i in range(4)]
    img=data[f"{fid}_bmode"]
    bmode(ax[0],img,"Original B-mode",detail=True)
    bmode(ax[1],img,"Evaluator geometry and first-hit rays",detail=True)
    bmode(ax[2],img,"Frozen Model A measured returns",detail=True)
    pixel_row=data[f"{fid}_ray_row"]
    pixel_col=data[f"{fid}_ray_col"]
    levels=data[f"{fid}_ray_level"]
    subpart=data[f"{fid}_ray_subpart"]
    for code,color in COLOR.items():
        at=levels==code
        if code in range(27,32):
            ax[1].scatter(pixel_col[at],pixel_row[at],s=3,c=color,alpha=.35)
            at &= subpart==3
        ax[1].scatter(pixel_col[at],pixel_row[at],s=9,c=color,alpha=.9)
    for k in ("27","28","29"):
        trace=f["gaps"][k]["pair"]
        if trace is not None:
            xy=pixel(trace,f)
            ax[1].plot(xy[:,0],xy[:,2],c="white",linewidth=1.4)
            ax[1].scatter(xy[:,0],xy[:,2],edgecolors="white",facecolors="none",s=80,linewidth=.9)
    ax[2].scatter(data[f"{fid}_model_col"],data[f"{fid}_model_row"],color="#ff9f61",s=4,alpha=.7)
    xmin,xmax=-.5,149.5
    for a in ax[:3]:
        a.set(xlim=[xmin,xmax],ylim=[199.5,-.5])
    ax[1].legend(handles=[Line2D([0],[0],color=COLOR[k],label=NAME[k]) for k in (25,26,27,28)],
                 loc="lower right",ncol=2,fontsize=7)
    rotation=np.asarray(f["rotation"])
    origin=np.asarray(f["origin_mm"])
    corner=origin+np.array([[-37.5,0,0],[37,0,0],[37,0,99.5],[-37.5,0,99.5]])@rotation.T
    local = data["region_27"].reshape(-1,3)
    ref=local.mean(0) if len(local) else origin
    for k in ("25","26","27","28"):
        mk=data[f"surface_{k}"]
        keep=np.linalg.norm(mk-ref,axis=1)<72.
        mk=mk[keep]-ref
        ax[3].scatter(*mk.T,s=1.3,alpha=.32,c=COLOR[int(k)])
    for chord in data["region_27"]-ref:
        ax[3].plot(*chord.T,color="#d73027",alpha=.7,lw=1.)
    box=corner-ref
    xx=np.linspace(0,1,4)
    surface=box[0]+xx[:,None,None]*(box[1]-box[0])+xx[None,:,None]*(box[3]-box[0])
    ax[3].plot_surface(*surface.transpose(2,0,1),alpha=.21,color="#505050",edgecolor="#555555",linewidth=.3)
    ax[3].view_init(23,30)
    ax[3].set_title("Calibrated field of view in 3D",fontsize=9)
    ax[3].set_box_aspect((1.1,1,1.1))
    ax[3].set(xlabel="Robot X",ylabel="Robot Y",zlabel="Robot Z")
    ax[3].tick_params(labelsize=6)
    montage=layout[1,:].subgridspec(1,len(close))
    for j,k in enumerate(close):
        bmode(fig.add_subplot(montage[0,j]),data[f"{k}_bmode"],
              f"{k} · {frames[k]['time_s']:.3f} s"+(" · selected" if k==fid else ""))
    title=f"{card['anatomy']} | {label} | frame {fid} | station {f['station']} | lane {f['lane']} | {f['time_s']:.3f} s"
    fig.suptitle(title+"\n"+f"Probe XYZ in robot mm {np.round(f['probe_mm'],2)} · "
                 f"normal to lateral axis {f['normal_angle_to_lateral_deg']:.1f}°",fontsize=12)
    target=folder/f"{card['anatomy']}_{fid}.png"
    fig.savefig(target,dpi=155)
    plt.close(fig)
    return target.name


def report_figure(out):
    cases = [("s1391",420,"27","s1391 · L5–S1 candidate"),
             ("s1391",401,"28","s1391 · L4–L5 comparator"),
             ("s1123",295,"27","s1123 · weak deep echoes")]
    fig, axes = plt.subplots(2,3,figsize=(7.4,6.1),layout="constrained")
    for i,(sid,fid,key,title) in enumerate(cases):
        folder = out/"observability"/sid
        card = sealed(folder/"inventory.json")
        frame = next(r for r in card["frames"] if r["frame"]==fid)
        data = npz(folder/"evaluator_review.npz")
        img = data[f"{fid}_bmode"]
        bmode(axes[0,i],img,title)
        bmode(axes[1,i],img,f"Reference overlay · frame {fid}")
        for code,color in COLOR.items():
            visible = data[f"{fid}_ray_level"]==code
            axes[1,i].scatter(data[f"{fid}_ray_col"][visible],data[f"{fid}_ray_row"][visible],
                              s=2,c=color,alpha=.78)
        if frame["gaps"][key]["pair"]:
            line = pixel(frame["gaps"][key]["pair"],frame)
            axes[1,i].plot(line[:,0],line[:,2],c="white",lw=.9)
        axes[1,i].set(xlim=[-.5,149.5],ylim=[199.5,-.5])
    fig.savefig(out/"review/v15_0_ultrasound_examples.png",dpi=105)
    plt.close(fig)


def isolated_echoes(out):
    """Find non-transition frames dominated by a single predicted source subtype."""
    import nibabel as nib
    from workflows.multi_anatomy.stage1_landmark_v5_data import sample_semantic
    from workflows.multi_anatomy.stage1_landmark_v150 import chart_sources
    from workflows.multi_anatomy.stage1_multilane_clouds import read_cloud
    from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
    from workflows.multi_anatomy.stage1_multilane_evaluate import SPACING
    from types import SimpleNamespace

    parts = {4:"SP",5:"TP",6:"SAP"}
    best = {}
    root=out.parent
    folder=out/"review"
    for sid in ("s1267","s1372","s1391"):
        p=out/"observability"/sid
        card=sealed(p/"inventory.json")
        public=Path(card["public"])
        label,seg,transform,registration,_=chart_sources(root,sid,SimpleNamespace(public=public))
        vol, native = nib.load(label), nib.load(seg)
        r=read_cloud(transform.with_name("R1_raw.npz"))
        xyz = (r["xyz_mm"]-registration["native_to_base_translation_mm"])@np.array(registration["native_to_base_rotation"])
        vox=np.floor(xyz/SPACING).astype(int)
        codes=sample_semantic(vox,vol.affine,np.asarray(native.dataobj),np.linalg.inv(native.affine))
        codes[~np.isin(r["level"],range(27,32))]=0
        frames={f["frame"]:f for f in card["frames"]}
        support=np.zeros((len(frames)+1,8),int)
        np.add.at(support,(r["frame"],codes),1)
        for k,pn in parts.items():
            eligible=[f for f in frames if not frames[f]["gaps"]["27"]["near"] and support[f,k]>=8]
            if not eligible:
                continue
            evidence=lambda f: (support[f,k]/max(1,support[f,1:].sum()),int(support[f,k]))
            f=max(eligible,key=evidence)
            purity,count=evidence(f)
            row=frames[f]
            if pn not in best or (purity,count)>best[pn]["sort"]:
                with np.load(public/"ultrasound.npz",allow_pickle=False) as a:
                    img=a["ultrasound"][f].copy()
                take=(r["frame"]==f)&(codes==k)
                best[pn]={"sort":(purity,count),"anatomy":sid,"frame":f,"lane":row["lane"],"time_s":row["time_s"],
                          "sha256":row["pose_image_sha256"],"img":img,"ray_cols":r["pixel_col"][take],
                          "ray_rows":r["pixel_row"][take]}
    fig,axes=plt.subplots(2,3,figsize=(9,7),layout="constrained")
    inventory={}
    for i,pn in enumerate(parts.values()):
        row=best[pn]
        header=f"{row['anatomy']} · frame {row['frame']} · lane {row['lane']}"
        bmode(axes[0,i],row["img"],header)
        bmode(axes[1,i],row["img"],f"Provisional {pn} source rays")
        axes[1,i].scatter(row["ray_cols"],row["ray_rows"],c="#ffba63",s=7)
        axes[1,i].set(xlim=[-.5,149.5],ylim=[199.5,-.5])
        inventory[pn]={k:v for k,v in row.items() if k not in ("img","ray_cols","ray_rows")}
    fig.savefig(folder/"isolated_echoes.png",dpi=140)
    plt.close(fig)
    receipt(folder/"isolated_echoes.json",inventory)


def publish(out, mode):
    folder=out/"review"
    folder.mkdir(exist_ok=True)
    cards=[sealed(p) for p in sorted((out/"observability").glob("*/inventory.json"))]
    if not cards:
        raise ValueError("No inventory to display")
    if mode=="isolated":
        isolated_echoes(out)
        return
    if mode=="figure":
        report_figure(out)
        return
    if mode=="sheet":
        for j in range(0,len(cards),12):
            fig, axes=plt.subplots(3,4,figsize=(11,11))
            for ax in axes.flat:
                ax.set_axis_off()
            for ax,card in zip(axes.flat,cards[j:j+12]):
                fid=card["examples"]["L5–S1 candidate or nearest view"]
                data=npz(out/"observability"/card["anatomy"]/"evaluator_review.npz")
                row=next(r for r in card["frames"] if r["frame"]==fid)
                bmode(ax,data[f"{fid}_bmode"],
                      f"{card['anatomy']}  frame {fid} · lane {row['lane']}\n"
                      f"Model A paired support {row['gaps']['27']['predicted_echo_hits']}")
            fig.tight_layout()
            fig.savefig(folder/f"contact_sheet_{j//12+1}.png",dpi=150)
            plt.close(fig)
        return
    disposition=read_json(out/"visual_review.json")["cases"]
    index=[]
    for card in cards:
        sid=card["anatomy"]
        data=npz(out/"observability"/sid/"evaluator_review.npz")
        frames={r["frame"]:r for r in card["frames"]}
        analyses=[]
        files={}
        for label,fid in card["examples"].items():
            if fid not in files:
                name=f"{sid}_{fid}.png"
                files[fid]=name if (folder/name).is_file() else details(folder,card,frames,data,label,fid)
            r=frames[fid]
            raw_name=f"{sid}_{fid}_raw.png"
            plt.imsave(folder/raw_name,data[f"{fid}_bmode"],cmap="gray")
            analyses.append(f'<li>{escape(label)} · <a href="{files[fid]}">four panels and sweep</a> · '
                            f'<a href="{raw_name}">B-mode only</a> · frame {fid} at {r["time_s"]:.3f}s · '
                            f'lane {r["lane"]} · probe {r["probe_mm"]}</li>')
        status=disposition.get(sid,{}).get("status","unreviewed")
        index.append(f'<h2>{sid} · {escape(status)}</h2><ul>{"".join(analyses)}</ul>')
    links='<a href="isolated_echoes.png">TP, SAP and SP echo comparators</a> '+ " ".join(f'<a href="{p.name}">{p.stem.replace("_"," ")}</a>' for p in sorted(folder.glob("contact_sheet_*.png")))
    (folder/"index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>V15.0 archived B-mode</title>'
        '<h1>V15.0 archived B-mode review</h1><p>Open the B-mode alone before inspecting overlays. '
        'Colored reference rays describe the simulator geometry. Orange dots on the Model A panel are measured '
        'echo predictions. The red segments in 3D mark a geometry-derived posterior transition region. '
        'Use the neighboring frames to check persistence along the sweep.</p>'+links+"".join(index))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("mode",choices=("sheet","details","figure","isolated"))
    args=parser.parse_args()
    publish(args.out,args.mode)
