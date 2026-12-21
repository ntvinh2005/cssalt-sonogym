"""Cross-check the fresh detector fit against all historical CT and L5 fingerprints."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from experiments.multi_anatomy.stage1_v39.structure.archives import digest, sealed
from .reconstruct import write


def audit(historical,v4):
    dataset=historical/"stage1-model-a-v3-20261211/dataset.json"
    old=set(sealed(dataset)["cases"])
    if len(old)!=44:
        raise ValueError("Changed V34 anatomy universe")
    source=historical/"stage1-model-b-v10-1-20261207/dependency_audit.json"
    previous=sealed(source)
    raw,l5=defaultdict(set),defaultdict(set)
    for sig,case in previous["raw_ct_sha256"].items():
        if case in old:
            raw[case].add(sig)
    for sig,case in previous["canonical_l5_fingerprints"].items():
        if case in old:
            l5[case].add(sig)
    seen={}
    for path in (historical/"multi-anatomy-010738").glob("**/catalog.json"):
        rows=json.loads(path.read_text())
        matched=False
        if not isinstance(rows,list):
            continue
        for row in rows:
            case=row.get("case_id")
            if case not in old:
                continue
            if row.get("ct_sha256"):
                raw[case].add(row["ct_sha256"])
                matched=True
            if row.get("l5_fingerprint"):
                l5[case].add(row["l5_fingerprint"])
                matched=True
        if matched:
            seen[str(path.relative_to(historical))]=digest(path)
    if set(raw)!=old or set(l5)!=old:
        raise ValueError("A prior anatomy has no confirmed derivative lineage")
    cohort=v4/"cohort.json"
    fit=sealed(cohort)["new_training"]
    inventory=v4/"provenance/anatomy_inventory.json"
    checks={v["case_id"]:v for v in sealed(inventory)["accepted"]}
    original_ct=set.union(*(v for v in raw.values()))
    normalized_l5=set.union(*(v for v in l5.values()))
    cross_ct=[case for case in fit if checks[case]["ct_sha256"] in original_ct]
    cross_l5=[case for case in fit if checks[case]["l5_fingerprint"] in normalized_l5]
    if set(fit)&old or cross_ct or cross_l5:
        raise ValueError("Potential expansion fit / target anatomy alias detected")
    return dict(historical_case_count=len(old),verified_historical_CT_coverage=len(raw),
                verified_historical_L5_coverage=len(l5),unique_prior_ct_hashes=len(original_ct),
                unique_prior_l5_fingerprints=len(normalized_l5),expansion_count=len(fit),
                exact_case_overlap=0,CT_byte_fingerprint_overlap=0,L5_canonical_fingerprint_overlap=0,
                provider_patient_crosswalk=False,capability="No detectable duplicate of any measured case in examined fingerprints",
                source_sha256={"target_dataset":digest(dataset),"dependency_audit":digest(source),
                               "expansion_cohort":digest(cohort),"expansion_inventory":digest(inventory)},
                metadata_catalogs_sha256=seen)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("historical","v4","output"):
        p.add_argument("--"+arg,required=True,type=Path)
    args=p.parse_args()
    write(args.output,audit(args.historical,args.v4))


if __name__=="__main__":
    main()
