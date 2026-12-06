"""Score measured identities after the actor outputs have been sealed."""

from collections import Counter

import numpy as np

from .stage1_landmark_v6_evaluate import TARGETS
from .stage1_landmark_v7_study import reference
from .stage1_landmark_v71_study import relative_arrays
from .stage1_landmark_v72_study import metrics


def diagnose(record, decision, arr, result):
    level, part, side, lumbar, _, joint = reference(record)
    rel = relative_arrays(arr, decision)
    rows = result["owner_slots"]["rows"]
    owners = {r["relative"]:r["owner"] for r in rows if r["owner"]}
    owner_count = Counter(owners.values())
    categories = np.full(len(level),"",dtype="<U40")
    remaining = lumbar & joint
    eligible = np.zeros(len(level),dtype=bool)
    mixed = np.zeros(len(level),dtype=bool)
    merged = np.zeros(len(level),dtype=bool)
    for q in decision["regions"]:
        ids=np.asarray(q["vertices"],dtype=int)
        eligible[ids]=q.get("state") not in ("excluded","unresolved")
        count=Counter(level[ids][lumbar[ids]].tolist())
        total=sum(count.values())
        mixed[ids]=sum(n>=6 and n>=.18*total for n in count.values())>=2
        merged[ids]=len(q.get("sequence_fragment") or [])>1
    mapped=np.array([owners.get(r,0) for r in rel])
    relevant=np.isin(level,list(owner_count))
    duplicates=np.isin(level,[k for k,n in owner_count.items() if n>1])
    correct=(arr["level"]==level)&(arr["part"]==part)&(arr["side"]==side)
    rules=(
        ("correct",correct),
        ("missing anatomical observation",arr["region_id"]<0),
        ("incorrect semantic part",arr["part"]!=part),
        ("caudal evidence withheld",(rel==0)&~eligible),
        ("missing relative position",(rel==0)&~relevant),
        ("mixed consolidated observation",(mapped!=level)&mixed&merged),
        ("failed downstream region assignment",rel==0),
        ("incorrect cross-sequence association",(mapped!=level)&(mapped>0)&(arr["level"]!=level)),
        ("unverified relative position",(mapped==0)&(arr["level"]!=level)),
        ("unsupported sacral transition",(arr["level"]!=level)&~np.full(len(level),decision["transition_supported"])),
        ("unconfirmed absolute starting level",(arr["level"]!=level)&~np.full(len(level),result["starting_validated"])),
        ("duplicate relative position",(arr["level"]!=level)&duplicates),
        ("ambiguous or incorrect count",arr["level"]!=level),
        ("missing or incorrect laterality",arr["side"]!=side),
    )
    for label,mask in rules:
        take=remaining&mask
        categories[take]=label
        remaining&=~take
    assert not remaining.any()
    common=lumbar&joint
    out={"primary":dict(Counter(categories[common].tolist())),
         "secondary_overlapping":{"mixed_region":int(np.sum(common&mixed)),
                                  "duplicate_reference_owner":int(np.sum(common&duplicates)),
                                  "correct_part_and_level":int(np.sum(common&(arr["part"]==part)&(arr["level"]==level)))}}
    for name,n,k in TARGETS:
        mask=(record["owner_level"]==n)&(part==k)&(side==1)&lumbar
        result["target_decomposition"][name]["relative"]=int(np.sum(mask&(mapped==level)))
        result["target_decomposition"][name]["failures"]=dict(Counter(categories[mask].tolist()))
    return out


def score(record, decision, arr, v7, detail=True):
    result=metrics(record,decision,arr,v7,detail)
    result["failure_decomposition"]=diagnose(record,decision,arr,result)
    return result
