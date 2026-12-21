"""Check paired assignment, non-overlap, exposure accounting and held-scan coverage."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


ARMS={"scratch","pretrained","replay100"}
DOSES={1,2,4,7}


def load(path):
    return json.loads(path.read_text())


def check_main(data, root, permit_partial=False):
    expected={f["fold"]:f for f in data["folds"]}
    tests={i:{s["scan"] for s in data["scans"] if s["subject"]==fold["test"]} for i,fold in expected.items()}
    plan=load(root/"plan_common_private.json")
    exact={}
    subs=defaultdict(dict)
    for record in plan:
        i,n,o,a=key=(record["fold"],record["size"],record["repeat"],record["arm"])
        assert key not in exact
        exact[key]=record
        role=record["split"]
        base=expected[i]
        assert role["test"]==base["test"] and role["validation"]==base["validation"]
        train=frozenset(role["train"])
        assert len(train)==n and train <= set(base["train"]) and a in ARMS and n in DOSES
        assert role["test"] not in train and role["validation"] not in train
        subs[i,n,o][a]=train
    assert len(exact)==270 and set(expected)==set(range(9))
    for mapping in subs.values():
        assert set(mapping)==ARMS and len(set(mapping.values()))==1
    for i in expected:
        for o in range(3):
            one,two,four=(subs[i,n,o]["scratch"] for n in (1,2,4))
            assert one < two < four < subs[i,7,0]["scratch"]
        for n in (1,2,4):
            assert len({subs[i,n,o]["scratch"] for o in range(3)})==3
    files=list(root.glob("fits/common/wide/*/complete.json"))
    if not permit_partial:
        assert len(files)==270
    for path in files:
        fit=load(path)
        key=fit["fold"],fit["size"],fit["repeat"],fit["arm"]
        assert fit["split"]==exact[key]["split"]
        assert fit["real_exposures"]==6144 and fit["updates"]==384
        assert fit["simulation_exposures"]==(6144 if fit["arm"]=="replay100" else 0)
        assert {s["scan"] for s in fit["outer"]}==tests[fit["fold"]]
        assert hashlib.sha256((path.parent/"best.pt").read_bytes()).hexdigest()==fit["checkpoint_sha256"]
    return dict(outer_folds=len(expected),source_scans=len(data["scans"]),primary_planned=len(exact),
                primary_completed=len(files),exact_same_split_across_arms=True,
                three_distinct_nested_subsets_per_fold=True,nonoverlap_fit_validation_test=True,
                audited_real_exposures_per_fit=6144,audited_updates_per_fit=384)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("stage",type=Path)
    p.add_argument("--permit-partial",action="store_true")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    checks=check_main(load(args.manifest),args.stage,args.permit_partial)
    out=json.dumps(checks,indent=2)+"\n"
    if args.output:
        args.output.write_text(out)
    print(out,end="")


if __name__=="__main__":
    main()
