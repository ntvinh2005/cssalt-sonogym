"""Evaluator-only component interventions and candidate-capacity diagnostics."""

import numpy as np

from .stage1_landmark_v131_run import qualified_anchor
from .stage1_landmark_v134a_rules import start_gap
from .stage1_landmark_v138_run import config
from .stage1_landmark_v160_graph import components
from .stage1_landmark_v162_decode import ordered
from .stage1_landmark_v164_actor import point_labels
from .stage1_landmark_v18 import absolute_options
from .stage1_landmark_v27_solver import admissible, precedence
from .stage1_landmark_v29_geometry import AXIS


def eligible_landmark(pred, card, reference, owners, nodes, prior, cfg):
    """Qualify one existing L5 node next to measured Sacrum on the evaluator."""
    surface=qualified_anchor(pred["xyz_mm"]*AXIS,{"sacrum":reference["part"]==3},config()[1])
    if not surface["valid"]:
        return None,"no reference-qualified measured Sacrum boundary"
    anchors=[a for a in card["anchors"] if a["valid"] and a.get("vertices")]
    nearby = [a for a in anchors if abs(a["s"]-surface["s"])<=cfg["valid_boundary_agreement_mm"] and
              (reference["part"][np.asarray(a["vertices"],int)]==3).mean()>=.5]
    if not nearby:
        return None,"measured anchor does not match supported Sacrum"
    gap,_=start_gap(5,prior["prior"],prior)
    qualified=[(abs(n["s_common"]-a["s"]-gap),-n["point_count"],i)
               for a in nearby for i,n in nodes.items() if owners.get(i)==5
               and abs(n["s_common"]-a["s"]-gap)<=cfg["observed_L5_band_mm"]]
    return (min(qualified)[2],"qualified observed L5 near measured Sacrum") if qualified else (
        None,"no qualified observed L5 close to an eligible measured anchor")


def legal_shift(labels, anchor, level, order):
    if anchor not in labels:
        return None
    d=level-labels[anchor]
    mapped={i:l+d for i,l in labels.items()}
    if all(1<=v<=5 for v in mapped.values()) and admissible(mapped,order):
        return mapped
    return None


def diagnose(pred,card,reference,owners,prior,cfg,solver_cfg,utility,anchor_limit):
    nodes={r["id"]:r for r in card["nodes"]}
    e=[tuple(v) for v in card["edges"]]
    order=precedence(nodes,prior["prior"]["spacing"],solver_cfg)
    anchor,status=eligible_landmark(pred,card,reference,owners,nodes,prior,cfg)
    old={r["id"]:r["level"] for r in card["numbering"]["clusters"] if r["id"] in owners and r["level"]}
    relative,absolute,both={},{},{}
    absolute.update(old)
    anchored_allowed=False
    for group in components(owners,e):
        q={i:owners[i] for i in group}
        levels=[(i,l-min(q.values())) for i,l in q.items()]
        if not ordered([levels],nodes,prior["prior"]["spacing"]) or not admissible(q,order):
            continue
        observed = [o["labels"] for o in absolute_options(q,nodes,card["anchors"],prior,anchor_limit)
                    if o["anchors"] and admissible(o["labels"],order)]
        best=max(observed,key=utility,default={})
        relative.update(best)
        both.update(q if anchor in group else best)
    if anchor is not None:
        connected=next(g for g in components(old,e) if anchor in g) if anchor in old else []
        subset={i:old[i] for i in connected}
        shifted=legal_shift(subset,anchor,5,order) if subset else None
        if shifted and admissible({**old,**shifted},order):
            absolute.update(shifted)
            anchored_allowed=True
    return {"observed":old,"relative_only":relative,"anchor_only":absolute if anchored_allowed else None,
            "both":both if anchor is not None else None,"witness":anchor,"witness_status":status,
            "anchor_only_eligible":anchored_allowed,
            "anchor_only_reason":"one observed L5 can anchor the emitted component" if anchored_allowed else (
                status if anchor is None else "L5 unresolved or no admissible translation of the measured component")}
