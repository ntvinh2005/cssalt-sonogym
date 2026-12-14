"""Rebuild auditable whole-map inventories from sealed actor artifacts."""

from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v138_run import archived_actor
from .stage1_landmark_v164_actor import point_labels, point_signature
from .stage1_landmark_v17_data import measured
from .stage1_landmark_v30 import original as original30
from .stage1_landmark_v30_evaluate import official_routes, verified
from .stage1_landmark_v31_side import old_official
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz

V30 = {"E0-S1": "E0", "Primary-S1": "Selected", "JLong-S1": "JLong"}
V31 = {"E3-S1": "B0-12", "B2-S1": "B2-12"}
MODES = ("E0-S1", "Official-S1", "Primary-S1", "JLong-S1", "E3-S1", "B2-S1")
ORIGINAL = ("E0-original", "Official-original")


def anchor_info(item):
    if not item:
        return None
    return {k: item.get(k) for k in ("s", "valid", "source", "anchor_xyz", "confidence")}


def candidate_anchor(c, anchors):
    choices = {p.get("anchor") for p in c.get("provenance", []) if isinstance(p, dict)}
    selected = [i for i in choices if isinstance(i, int) and 0 <= i < len(anchors)]
    if len(selected) == len(choices) == 1:
        return anchor_info(anchors[selected[0]])
    return None


def level_record(pred, labels, metadata):
    labels = {int(i): int(v) for i,v in labels.items() if v not in (None,0)}
    if set(labels)-set(np.unique(pred["membership"])) or not all(1 <= x <= 5 for x in labels.values()):
        raise ValueError("Map contains an unsupported anatomical membership or level")
    return point_labels(pred["membership"], labels).astype(np.int8), metadata


def repaired_pool_key(fold, sid, mode, out):
    return out/"repairs"/fold/sid/f"{mode}.npz"


def eligibility(card,pool,source,upstream):
    if source=="E0":
        reasons={"exact A1","fill-only support","absolute anchor and cross-source support"}
        allowed={int(k) for k,v in card["p2"].items() if v["reason"] in reasons}
        top=next(c["identity"] for c in pool if c.get("rank")==1)
    else:
        trace=sealed(Path(upstream["trace"]))
        allowed=set(trace["original_P2_eligible"])
        top=trace["S2"]
    return {c["identity"]:{"P2_eligible":c["identity"] in allowed,"is_S2":c["identity"]==top} for c in pool}


def archive_routes(root, out, v17, plan, fold, sid):
    last = out.parent/"sonogym-v30"
    for mode, source in V30.items():
        arc, src = verified(last,"held",source,fold,sid)
        p, card, pool, ref, upstream = original30(root,last,v17,plan,source,fold,sid,"held")
        raw,measured_cloud,member = measured(Path(card["reconstruction_dir"]))
        np.testing.assert_array_equal(p["xyz_mm"],measured_cloud["xyz_mm"])
        np.testing.assert_array_equal(p["raw_to_fused"],member)
        np.testing.assert_array_equal(arc["vertex_index"],p["vertex_index"])
        np.testing.assert_array_equal(arc["member"],p["membership"])
        np.testing.assert_array_equal(arc["original"][:,1],p["level"])
        prior=eligibility(card,pool,source,upstream)
        yield mode,p,arc["S1"],pool,prior,card,ref,upstream
        if source=="E0":
            yield "E0-original",p,arc["original"][:,2],[],{},card,ref,upstream
    old = out.parent/"sonogym-v31"
    for mode, source in V31.items():
        pth=old/"actors"/"held"/fold/sid/f"{source}.npz"
        s=sealed(pth.with_suffix(".json"))
        check(pth,s["arrays"])
        side=npz(pth)
        path=Path(s["actor_source"])
        check(path/"actor.json",s["actor_sha256"])
        card=sealed(path/"actor.json")
        check(path/"prediction.npz",card["sha256"])
        pred=npz(path/"prediction.npz")
        np.testing.assert_array_equal(pred["vertex_index"],side["vertex_index"])
        np.testing.assert_array_equal(pred["membership"],side["member"])
        p2 = card["p2"]
        eligible={"exact A1","fill-only support","absolute anchor and cross-source support"}
        receipts={c["identity"]:{"P2_eligible":p2.get(str(c["identity"]),{}).get("reason") in eligible,
                                 "is_S2":c["rank"]==1} for c in card["inventory"]}
        yield mode,pred,side["S1"],card["inventory"],receipts,card,"R2",{
            "source":str(path),"actor_hash":s["actor_sha256"],"checkpoint":card["model_b"]}
    p,_,_,anchors,frozen,_=old_official(root,v17,plan,fold,sid)
    arc=old/"controls"/f"{sid}.npz"
    src=sealed(arc.with_suffix(".json"))
    check(arc,src["arrays"])
    side=npz(arc)
    np.testing.assert_array_equal(side["xyz_mm"],p["xyz_mm"])
    np.testing.assert_array_equal(side["part"],p["semantic"])
    np.testing.assert_array_equal(side["member"],p["membership"])
    path,_=official_routes(root,plan["cases"][sid]["cohort"])[sid]
    d=archived_actor(path.parent.parent,sid)["R2"]
    data={**d,"numbering":frozen,"anchors":anchors}
    provenance={"source":str(path),"actor_hash":file_sha256(path),"authority":"V13.6 official freeze"}
    yield "Official-S1",p,side["S1"],[],{},data,"E0",provenance
    yield "Official-original",p,side["original"],[],{},data,"E0",provenance


def additions(pred, card):
    for family,rows in card["pool"].items():
        completed=card["propagated_candidates"][family]
        if len(completed)!=len(rows):
            raise ValueError("Missing matching propagated official map")
        for k,(row,z) in enumerate(zip(rows,completed,strict=True)):
            for version,labels in (("raw",row["labels"]),("propagated",z)):
                yield level_record(pred,labels,{"id":f"{family}-{k}-{version}","source":row["source"],
                    "anchor":None,"rank":None,"evidence":row.get("evidence"),"eligible":False})
    for method,r in card["rules"].items():
        z,_,_,_=maps(pred,r)
        yield z,{"id":f"official-{method}","source":method,"anchor":anchor_info(r["anchor"]),
                 "eligible":method=="E0","rank":None}


def inventory_case(root,out,v17,plan,fold,sid):
    for mode,p,side,pool,prior,c,ref,source in archive_routes(root,out,v17,plan,fold,sid):
        records=[]
        def add(level,meta):
            meta={**meta,"point_sha256":point_signature(p["vertex_index"],level)}
            records.append((np.asarray(level,dtype=np.int8),meta))
        add(p["level"],{"id":"emitted","eligible":True,"rank":None,
                         "anchor":anchor_info(c["numbering"]["anchor"]),"source":"sealed complete output"})
        for row in pool:
            uid=row["identity"]
            level,meta=level_record(p,row["completed"],{"id":str(uid),"rank":row.get("rank"),"score":row.get("score"),
                 "eligible":prior[uid]["P2_eligible"],"is_S2":prior[uid]["is_S2"],
                 "source":row.get("provenance"),"evidence":row.get("evidence"),
                 "anchor":candidate_anchor(row,c["anchors"])})
            if point_signature(p["vertex_index"],level)!=row["point_sha256"]:
                raise ValueError("Archived candidate fingerprint mismatch")
            add(level,meta)
        if mode=="Official-S1":
            for lev,meta in additions(p,c):
                add(lev,meta)
        loc=out/"inventory"/fold/sid/f"{mode}.npz"
        sig=emit(loc,xyz_mm=p["xyz_mm"],vertex=p["vertex_index"],part=p["semantic"],
                 membership=p["membership"],side=side,levels=np.stack([z for z,_ in records]))
        receipt(loc.with_suffix(".json"),{"sha256":sig,"reference_arm":ref,"mode":mode,
                "source":source,"fold":fold,"cohort":plan["cases"][sid]["cohort"],
                "available_anchors":[anchor_info(a) for a in c["anchors"]],
                "records":[z for _,z in records]})
    print("inventory",fold,sid,flush=True)
