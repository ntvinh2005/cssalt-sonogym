"""Summarize frozen preservation and historical failure mechanisms."""

import argparse
from collections import Counter
from pathlib import Path

from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v13_data import reference_data
from workflows.multi_anatomy.stage1_landmark_v131_run import cluster_score
from workflows.multi_anatomy.stage1_landmark_v134a_evaluate import paired_targets, preservation
from workflows.multi_anatomy.stage1_landmark_v134b_data import historical as historical_cases


def historical_preservation(out, selection, results):
    folder=out/"locked/retrospective"
    freeze=sealed(folder/"actor_freeze.json")
    check(folder/"configuration.json",freeze["configuration_sha256"])
    configuration=sealed(folder/"configuration.json")
    arm, rule=selection["arm"],selection["method"]
    if arm!="R2":
        return
    source=Path(configuration["archive"])
    totals=Counter()
    cases={}
    for item in historical_cases(source.parent,source,"retrospective"):
        sid=item[0]
        path=folder/"actor"/f"{sid}.json"
        check(path,freeze["actors"][sid])
        models=sealed(path)[arm]["rules"]
        reference=reference_data(item[-1])
        cloud=item[3][arm]
        scores=results[sid][arm]["scores"]
        result=preservation(cloud,models["H0"],models[rule],reference,cluster_score(cloud,reference),
                            before_score=scores["H0"],after_score=scores[rule])
        cases[sid]=result
        totals.update({k:v for k,v in result.items() if isinstance(v,int)})
    receipt(out/"retrospective_h0_preservation.json",{"cases":cases,"totals":totals,
            "actor_sha256":file_sha256(folder/"actor_freeze.json")})


def diagnostic(out):
    study=sealed(out/"development.json")
    pick=study["selection"]
    historical=sealed(out/"historical.json")["retrospective"]["cases"]
    calibration=sealed(out/"historical.json")["calibration"]
    historical_preservation(out,pick,historical)
    case_rows={}
    for sid in ("s0344","s1372","s1233","s1395","s1404"):
        row=historical[sid][pick["arm"]]
        name=pick["method"]
        v=row["scores"][name]
        prior_key=name.split("-K",1)[1] if name.startswith(("S1-","S6-")) else "0"
        pool=row["domain_analysis"][prior_key]
        rank=pool["ranking"].get(name,pool["ranking"]["deterministic"])
        case_rows[sid]={"target":v["domains"]["target_semantic"],"L5_correct":v["L5_first_correct"],
                        "target_shift":v["target_shift"],"perfect":pool["perfect"],"pool_best":pool["pool_best"],
                        "ranking":rank,"clean_groups":pool["clean_groups"],"preservation":row["preservation"][name]}
    overview={}
    for arm,names in study["methods"].items():
        entries={}
        real={sid:d[arm] for sid,d in study["cases"].items()}
        control={sid:r["scores"]["S2"] for sid,r in real.items()}
        for name,data in names.items():
            if not name.startswith("S"):
                continue
            counts={}
            for r in real.values():
                p=r["preservation"][name]
                for k in ("previously_correct_preserved","previously_correct_damaged","newly_introduced_errors",
                          "previously_incorrect_corrected","previously_unknown_correct","new_correct","new_wrong"):
                    if k in p:
                        counts[k]=counts.get(k,0)+p[k]
                for start,finals in p["counts"].items():
                    for finish,amount in finals.items():
                        key=f"{start}_to_{finish}"
                        counts[key]=counts.get(key,0)+amount
            target=data["summary"]["domains"]["target_semantic"]
            rows={sid:r["scores"][name] for sid,r in real.items()}
            entries[name]={"transitions_vs_T1":counts,"target":target,
                           "guard":data["preservation_guard"],"engineering":data["summary"]["engineering"],
                           "relative_order":data["summary"]["order"],
                           "exact_observed_chain":data["summary"]["exact_observed_chain"],
                           "reliability":data["summary"]["reliability"],
                           "paired_vs_S2":paired_targets(rows,control,seed=6134,draws=10000)}
        overview[arm]=entries
    receipt(out/"diagnostics.json",{"selection":pick,"frontier":overview,"historical_cases":case_rows,
                                   "calibration_verdict":calibration["selected_summary"]["engineering"]})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    diagnostic(parser.parse_args().out)
