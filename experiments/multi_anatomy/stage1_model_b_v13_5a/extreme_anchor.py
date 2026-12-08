"""Score deliberately oversized held-parent anchor perturbations separately."""

import argparse
from pathlib import Path

from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v134b_priors import read_cache
from workflows.multi_anatomy.stage1_landmark_v135a_run import config, settings, stress


def run(source,out):
    cfg= settings() | {"stress":["anchor"], "seed":settings()["seed"]+811}
    old=config()
    cases={}
    for i in range(4):
        folder=out/f"fold-{i}"
        freeze=sealed(folder/"actor_freeze.json")
        check(folder/"configuration.json",freeze["configuration_sha256"])
        rules=sealed(folder/"configuration.json")
        for sid,(actor, ref) in read_cache(source,rules["validation"],with_reference=True).items():
            path=folder/"actor"/f"{sid}.json"
            check(path,freeze["actors"][sid])
            baseline=sealed(path)
            cases[sid]={}
            for arm in cfg["representations"]:
                bounds=sealed(folder/arm/"outer/train.json")["bounds"]
                changed=bounds | {"anchor": 2.5*bounds["anchor"]}
                cases[sid][arm]=stress(folder,sid,arm,actor[arm],ref,cfg,old,changed,
                    {int(k):v for k,v in rules["priors"][arm].items()}, rules["choices"][arm],
                    rules["heads"][arm],baseline[arm]["rules"])["anchor"]
    receipt(out/"extreme_anchor.json",{"scope":"Evaluation only", "scaling":2.5,"cases":cases,
                                      "configuration":[file_sha256(out/f"fold-{i}"/"configuration.json") for i in range(4)]})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.source,a.out)
