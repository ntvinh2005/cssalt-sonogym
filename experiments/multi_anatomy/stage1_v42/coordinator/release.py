"""Export anonymous measured summaries and the prespecified inference family."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import shutil

from .contracts import PROTOCOL,file_hash
from .statistics import holm


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def json_read(path):
    return json.loads(path.read_text())


def write_json(path,data):
    path.write_text(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n")


def identities_safe(path):
    import re

    if path.suffix in (".csv",".json",".md",".txt",".psv"):
        body=path.read_text()
        # The release uses aggregation. All native study and clinical archive keys stay internal.
        if re.search(r"\bURS[_-]?\d+\b|\bs\d{4}\b",body,re.IGNORECASE):
            raise ValueError(f"Native identifier in candidate release file {path.name}")


def first_seed_policy(path):
    """Summaries for the exact adaptation seed used in retrospective P2."""
    rows = json_read(path)
    accum = defaultdict(lambda: [0,0,0,0])
    scans = set()
    arms = {"dual_role","single_balanced","replay","replay_kl","v41_scratch_0003",
            "v41_scratch_001","v41_replay","frozen_v4_a"}
    for r in rows:
        arm = r["arm"]
        if arm not in arms or (r.get("seed")!=41017 and arm in {"dual_role","single_balanced","replay","replay_kl"}):
            continue
        if r.get("mismatches"):
            continue
        for scan in r["outer"]:
            person = r["split"]["test"]
            key = arm,scan["protocol"],person
            identity = key,scan["scan"]
            if identity in scans:
                raise ValueError("A retained-policy evaluation counted an acquisition twice")
            scans.add(identity)
            for j,count in enumerate(scan["counts"][r["threshold_index"]]):
                accum[key][j]+=int(count)
    grouped=defaultdict(list)
    for (arm,protocol,_),(pred,hit,found,ref) in accum.items():
        p,r=hit/max(1,pred),found/max(1,ref)
        grouped[arm,protocol].append((p,r,2*p*r/(p+r) if p+r else 0.))
    result=[]
    for (arm,protocol),values in sorted(grouped.items()):
        n=len(values)
        expect=PROTOCOL["real"]["subjects_by_protocol"].get(protocol,n)
        if expect!=n:
            continue
        p,r,f=(sum(a)/n for a in zip(*values,strict=True))
        result.append(dict(arm=arm,protocol=protocol,people=n,precision=p,recall=r,f1=f))
    return result

def run(private,package):
    public=package/"coordinator"/"evidence"
    public.mkdir(parents=True,exist_ok=True)
    stats={}
    real=package/"real"/"evidence"
    if (real/"paired.csv").exists():
        for r in rows(real/"paired.csv"):
            if (r["candidate"],r["control"])==("dual_role","single_balanced") and r["protocol"] in ("robot_perpendicular","handheld"):
                stats[r["protocol"]]=dict(delta=float(r["f1"]),ci95=[float(r["f1_lo"]),float(r["f1_hi"])],
                                           p_sign_flip=float(r["p_signflip"]),paired_participants=int(r["people"]))
    exact=private/"real"/"scored_private.json"
    if exact.is_file():
        write_json(public/"retrospective_seed_real.json",dict(seed=41017,
                   scope="same predeclared real seed as retrospective P2",
                   results=first_seed_policy(exact)))
    sources={}
    for name,path in (
        ("historical_anatomy",private/"anatomy/historical/result.json"),
        ("historical_reproduction",private/"anatomy/historical/reproduction.json"),
        ("inner_rejection",private/"anatomy/historical/inner_rejection_audit.json"),
        ("clean_anatomy",private/"anatomy/clean/result.json"),
        ("dual_anatomy",private/"anatomy/dual_clean/result.json"),
        ("retrospective_surface",private/"integration/surface_summary.json"),
        ("retrospective_p2",private/"integration/p2_summary.json"),
        ("retrospective_p2_operating",private/"integration/p2_operating_contrasts.json"),
        ("retrospective_archive_parity",private/"integration/archive_parity.json"),
        ("clean_factorial",private/"anatomy/factorial/factorial.json"),
    ):
        if not path.is_file():
            continue
        identities_safe(path)
        destination=public/(name+".json")
        shutil.copyfile(path,destination)
        sources[name]=file_hash(path)
        if name=="clean_anatomy":
            risk=json_read(path)["arms"]["risk"]
            if risk["den"] != PROTOCOL["anatomy"]["lumbar_bins"]:
                raise ValueError("The primary lumbar score changed its fixed support")
            stats["lumbar_joint"]=dict(delta=risk["macro_delta"],ci95=risk["ci"],
                                       p_sign_flip=risk["p_two_sided"],paired_anatomies=44,
                                       pooled_joint=risk["joint"],retention=risk["retention"],
                                       legacy_gate=risk["legacy_gate"])
    planned={k:stats.get(k) for k in PROTOCOL["inference"]["holm_endpoints"]}
    pvals={k:None if v is None else v["p_sign_flip"] for k,v in planned.items()}
    write_json(public/"primary_comparisons.json",dict(planned=planned,holm_p=holm(pvals),
               source_hashes=sources,protocol_sha256=file_hash(package/"coordinator/protocol.json")))
    print("Anonymous outcome sources:", sorted(sources))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--private",type=Path,required=True)
    p.add_argument("--package",type=Path,required=True)
    a=p.parse_args()
    run(a.private,a.package)


if __name__=="__main__":
    main()
