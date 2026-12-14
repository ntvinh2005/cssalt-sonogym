"""Emit the exact actor fallback and summarize measured diagnostics."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v19_evaluate import boot,write_csv
from .stage1_landmark_v32_inventory import MODES,ORIGINAL
from .stage1_landmark_v32_oracle import BASELINES,map_rows,scene_summary
from .stage1_landmark_v81_data import receipt


def select_fallback(out, cases):
    trial=sealed(out/"nested"/"selector_gate.json")
    if trial["eligible"]:
        raise ValueError("This implementation has no separately validated learned selector")
    rows=[]
    for fold,sid in cases:
        map_path=out/"inventory"/fold/sid/"E0-S1.npz"
        actor=sealed(map_path.with_suffix(".json"))
        check(map_path,actor["sha256"])
        exact=actor["records"][0]
        if exact["id"]!="emitted":
            raise ValueError("Missing exact E0-S1 map")
        rows.append({"case":sid,"fold":fold,"source":str(map_path),"container_sha256":actor["sha256"],
                     "map":"emitted","map_point_sha256":exact["point_sha256"],
                     "reconstruction":actor["source"],"mode":"E0-S1"})
    receipt(out/"actor_final.json",{"selector":"exact whole-map fallback","cases":rows,
                                    "locked_gate":file_sha256(out/"nested"/"selector_gate.json")})


def summary(out,scenes,cfg):
    dest=out/"results"
    actor=sealed(out/"actor_final.json")
    actor_choice={a["case"]:a["mode"] for a in actor["cases"]}
    baseline_a=sealed(out/"round1"/"preservation_oracle.json")
    stage_modes=(("E0-S1",),MODES,MODES+ORIGINAL,MODES+ORIGINAL+("Local-E3",),
                 MODES+ORIGINAL+("Local-E3","B1"),MODES+ORIGINAL+("Local-E3","B1","B2"),
                 MODES+ORIGINAL+("Local-E3","B1","B2","B3"))
    progress=[]
    for index,(mode,desc) in enumerate(zip(stage_modes,("E0 archive","V31 scope","Official restored",
            "Fixed membership local repair","+ bounded semantic regrouping","+ readmission","+ connected repair"),strict=True)):
        rs=[scene_summary(x,mode,index==1) for x in scenes]
        progress.append({"step":desc,"perfect_level":sum(r["perfect_level"] for r in rs),
                         "fixed_cluster":sum(r["fixed_cluster"] for r in rs),"candidate":sum(r["candidate"] for r in rs),
                         "candidate_cases_above_90":sum(100*r["candidate"]>90*r["den"] for r in rs),
                         "whole_records":sum(r["count"] for r in rs)})
    tab=[]; cases=[]; preservation=[]; classes=[]; side_audit=[]
    scfg={"bootstrap_seed":cfg["seed"],"bootstrap_draws":10000}
    for s in scenes:
        for name,group in s["modes"].items():
            mode={"Local-E3":"C level-only"}.get(name,name)
            choices=[("emitted",group["map_rows"][0])]
            side_audit.append({"case":s["case"],"cohort":s["cohort"],"mode":mode,
                               "part_side":group["components"]["part_side"],
                               **group["components"]["side_errors"]})
            if name=="E3-S1" and any(r.get("is_S2") for r in group["map_rows"]):
                choices.append(("S2 diagnostic",next(r for r in group["map_rows"] if r["is_S2"])))
            if name==actor_choice[s["case"]]:
                choices.append(("V32 final",group["map_rows"][0]))
            for kind,x in choices:
                comp=group["components"]
                cases.append({"case":s["case"],"cohort":s["cohort"],"mode":mode if kind=="emitted" else kind,
                      "denominator":s["den"],"full_denominator":s["full_den"],
                      **{k:comp[k] for k in ("matched","part","side","part_side","perfect_level")},
                      "level":x["level"],"joint":x["lumbar"],"full":x["full"],"native":x["native"],
                      "native_denominator":x["native_den"],"fixed_cluster":group["cluster"],
                      "candidate":max(r["lumbar"] for r in group["map_rows"]),
                      "new_local_candidate":max((r["lumbar"] for r in group["map_rows"] if r["id"].startswith("local-")),default=None),
                      "instance_reference":(group["instance"] or {}).get("reference"),
                      "instance_50":(group["instance"] or {}).get("matched_50"),
                      "instance_75":(group["instance"] or {}).get("matched_75"),
                      "fragmented":(group["instance"] or {}).get("fragmented"),
                      "merged":(group["instance"] or {}).get("merged"),
                      "tiny":(group["instance"] or {}).get("tiny"),
                      "excluded":(group["semantic"] or {}).get("excluded_lumbar"),
                      "operations":len(group["diagnostics"] or []),
                      "anchor_error_mm":x["selected_anchor_error_mm"]})
                if kind=="emitted" and group["semantic"]:
                    m=group["semantic"]
                    classes.append({"case":s["case"],"cohort":s["cohort"],"mode":mode,
                         **{k:v for k,v in m.items() if k!="confusion"},
                         **{f"true_{i}_pred_{j}":v for i,r in enumerate(m["confusion"]) for j,v in enumerate(r)}})
                for b,d in x["preserve"].items():
                    for scope in ("full","lumbar"):
                        preservation.append({"case":s["case"],"mode":mode if kind=="emitted" else kind,
                              "cohort":s["cohort"],"baseline":b,"scope":scope,**d[scope],
                              "anchor_ok":d["anchor_ok"],
                              "new_catastrophe":100*d["old_lumbar"]>=cfg["catastrophe_percent"]*s["den"]>
                                      100*x["lumbar"]})
    for cohort in ("D28","calibration","retrospective","all"):
        by=defaultdict(list)
        for r in cases:
            if cohort=="all" or r["cohort"]==cohort:by[r["mode"]].append(r)
        for mode,rs in by.items():
            v=np.sort([r["joint"]/r["denominator"] for r in rs])
            tab.append({"cohort":cohort,"mode":mode,"anatomies":len(rs),
                        **{k:sum(r[k] for r in rs) for k in ("denominator","full_denominator","matched","part","side",
                      "part_side","level","joint","full","candidate","perfect_level","fixed_cluster","native","native_denominator")},
                        "macro":v.mean(),"worst":v.min(),"lower_quartile":v[:max(1,int(np.ceil(len(v)/4)))].mean(),
                        "above_90":int((v>.9).sum())})
    by_pres=defaultdict(list)
    for r in preservation:
        by_pres[r["cohort"],r["mode"],r["baseline"],r["scope"]].append(r)
        by_pres["all",r["mode"],r["baseline"],r["scope"]].append(r)
    aggregates=[]
    for (cohort,mode,b,scope),rs in sorted(by_pres.items()):
        metrics={k:sum(r[k] for r in rs) for k in ("prior_shared","lost_shared","lost_off_support",
                  "old_supported","new_supported","new","lost","new_catastrophe")}
        preserved=1-metrics["lost_shared"]/max(1,metrics["prior_shared"])
        paired=boot([(r["new"]-r["lost"],1) for r in rs],scfg)
        aggregates.append({"cohort":cohort,"mode":mode,"baseline":b,"scope":scope,
                               "shared_preservation":preserved,"paired_bin_mean_interval":paired,**metrics,
                               "anchor_guard_failures":sum(not r["anchor_ok"] for r in rs)})
    write_csv(dest/"progression.csv",progress)
    write_csv(dest/"per_anatomy.csv",cases)
    write_csv(dest/"per_cohort.csv",tab)
    write_csv(dest/"semantic.csv",classes)
    write_csv(dest/"side.csv",side_audit)
    write_csv(dest/"preservation_by_case.csv",preservation)
    write_csv(dest/"preservation.csv",aggregates)
    restraints=sealed(dest/"preservation_oracle.json")
    total=next(x for x in tab if x["mode"]=="V32 final" and x["cohort"]=="all")
    receipt(dest/"decision.json",{"candidate_target":progress[-1]["candidate"]>=cfg["targets"]["candidate"],
              "actual_target":total["joint"]>=cfg["targets"]["actual"],"advance":False,
              "actual":total,"progression":progress,
              "round1_constraints":{k:{"status":r["status"],"correct":r["correct"]} for k,r in baseline_a.items()},
              "expanded_constraints":{k:{"status":r["status"],"correct":r["correct"]} for k,r in restraints.items()},
              "absent_selector":"No clean nested candidates. Whole-map fallback retained."})
    print("V32 final",total["joint"],"capacity",progress[-1]["candidate"],flush=True)
