"""Generate fold-specific ordinal candidates and interpret their measured evidence."""

from functools import lru_cache
from itertools import combinations, product

import numpy as np
from scipy.special import expit

from .stage1_landmark_v13_rules import label as anchor_only
from .stage1_landmark_v93_binary import fit_logistic
from .stage1_landmark_v132_rules import correction, descriptors, solve
from .stage1_landmark_v133_priors import pair_evidence
from .stage1_landmark_v134a_ordinal import _gap_cost, _representative, _signature, _track_path, align_tracks, independent_tracks
from .stage1_landmark_v134a_rules import (
    absolute_hypotheses, archived_hypothesis, key_of, probability_free_maps, ranked_pool,
)

METHODS = ("F0","T0","T1","T2","T3","T4","T4 statistical","T5","T5 best")
FEATURES = ("ordinal","same_level","coverage","observations","spacing","absolute","unexplained_caudal",
            "internal_missing","absolute_start_alternatives")


def pool_features(pool):
    first_groups = []
    starts = {}
    for h in pool:
        first = max(h["labels"].values())
        members = [cid for cid, level in h["labels"].items() if level == first]
        first_groups.append(members)
        for cid in members:
            starts.setdefault(cid, set()).add(first)
    return [{**h, "features": features(h, (len(set().union(*(starts[i] for i in members))) - 1) / 4)}
            for h, members in zip(pool, first_groups, strict=True)]


def path_variants(groups, slots, span, band):
    """Enumerate bounded matches, omissions, fragment joins and local slot changes."""
    groups, slots = tuple(groups), tuple(slots)
    if len(slots) < 2:
        return
    for deltas in product((-1,0,1), repeat=len(slots)-1):
        if not 0 < sum(d!=0 for d in deltas) <= band:
            continue
        adjusted = (0, *(s+d for s,d in zip(slots[1:],deltas,strict=True)))
        if adjusted[-1] < span and all(a < b for a,b in zip(adjusted,adjusted[1:])):
            yield groups, adjusted
    for i in range(len(slots)):
        kept = slots[:i]+slots[i+1:]
        yield groups[:i]+groups[i+1:], tuple(s-kept[0] for s in kept)
    for i in range(len(slots)-1):
        yield (*groups[:i],(*groups[i],*groups[i+1]),*groups[i+2:]), slots[:i+1]+slots[i+2:]


def path_reward(groups, slots, observations, cadence, scale, penalty):
    reps = [_representative(group, observations) for group in groups]
    reward = sum(.56+.57*observations[c]["reliability"] for c in reps)
    for a,b,i,j in zip(reps,reps[1:],slots,slots[1:]):
        gap = abs(observations[b]["s_common"]-observations[a]["s_common"])
        reward -= _gap_cost(gap,j-i,cadence,scale,penalty)
    used = {cid for g in groups for cid in g}
    reward -= .16*sum(r["reliability"] for c,r in observations.items() if c not in used)
    for group, primary in zip(groups,reps,strict=True):
        for cid in group:
            if cid != primary:
                row=observations[cid]
                gap=abs(row["s_common"]-observations[primary]["s_common"])
                reward += .19*row["reliability"]-.70*np.log1p((gap/(.22*cadence))**2)
    return float(reward)


def repair_tracks(rows, independent, cfg, protocol):
    alternatives = {}
    for name, track in independent.items():
        known = {_signature(option["positions"]) for option in
                 (*track["hypotheses"],*track["reverse_hypotheses"])}
        observations = {r["id"]:r for r in rows if r["track"]==name and r["id"] not in track["rejected"]}
        repaired = {}
        cadence, scale = track["spacing_mm"], track["scale_mm"]
        penalty = cfg["ordinal_gap_cost"]
        for path in (*track["hypotheses"][:2], *track["reverse_hypotheses"][:2]):
            groups = [tuple(p["members"]) for p in path["positions"]]
            slots = [p["slot"] for p in path["positions"]]
            for altered, steps in path_variants(groups, slots, 5, protocol["local_alignment_band"]):
                key = tuple((s,tuple(sorted(g))) for g,s in zip(altered,steps,strict=True))
                if key in known or key in repaired:
                    continue
                reward = path_reward(altered,steps,observations,cadence,scale,penalty)
                repaired[key] = _track_path(altered,steps,reward-.08,observations,"forward",cadence,scale,penalty)
        keep = sorted(repaired.values(),key=lambda p:(-p["score"],_signature(p["positions"])))
        n = protocol["local_alignment_paths_per_track"]
        alternatives[name] = {**track,"hypotheses":track["hypotheses"][:4]+keep[:n],
                              "reverse_hypotheses":track["reverse_hypotheses"][:2]}
    return alternatives


def features(h, starts):
    evidence = h["evidence"]
    levels = set(h["labels"].values())
    missing = (max(levels)-min(levels)+1-len(levels))/4
    return [*[evidence[k] for k in FEATURES[:7]], missing, starts]


def deterministic(vector):
    order, same, coverage, observations, spacing, anchor, caudal, missing, _, *_ = vector
    return .26*order+.18*same+.15*(.5*coverage+.5*observations)+.13*spacing+.28*anchor-.10*caudal-.04*missing


def reorder(pool, head=None):
    if not pool:
        return []
    scores = ([deterministic(h["features"]) for h in pool] if head is None else
              expit(np.asarray([h["features"] for h in pool])@np.asarray(head["coefficients"])))
    return sorted([{**h,"legacy_score":h["score"],"score":float(s),
                    "labels":{int(k):v for k,v in h["labels"].items()},
                    "evidence":h.get("evidence",dict(zip(FEATURES,h["features"]))),
                    "sources":h.get("sources",[h["source"]])} for h,s in zip(pool,scores,strict=True)],
                  key=lambda h:(-h["score"],key_of(h)))


def fit_ranker(records, penalty):
    """Fit regularized pairwise logistic weights, giving each anatomy one vote."""
    rows, target, weights = [], [], []
    by_anatomy = {}
    for (sid,arm), examples in sorted(records.items()):
        pairs = []
        rank = sorted(examples,key=lambda e:e["utility"],reverse=True)
        for i, high in enumerate(rank):
            for low in rank[i+1:]:
                if high["utility"]-low["utility"]>=.015:
                    pairs.append((high,low))
        if not pairs:
            continue
        step=max(1,len(pairs)//96)
        pairs=pairs[::step][:96]
        by_anatomy.setdefault(sid,[]).extend(
            np.asarray(h["features"])-np.asarray(l["features"]) for h,l in pairs)
    if len(by_anatomy)<6:
        return None
    n=len(by_anatomy)
    for pairs in by_anatomy.values():
        for d in pairs:
            rows.extend((d,-d))
            target.extend((1,0))
            weights.extend([1/(2*n*len(pairs))]*2)
    x,y,w=map(np.asarray,(rows,target,weights))
    scale=np.maximum(np.sqrt(np.average(x*x,axis=0,weights=w)),.08)
    coef, trace = fit_logistic(x/scale,y,w,penalty=penalty)
    return {"features":FEATURES,"coefficients":(coef[:-1]/scale).tolist(),
            "penalty":penalty,"anatomies":n,"pairs":len(x)//2,"loss":trace[-1]}


class Numbering:
    """Keep hypothesis generation fixed when comparing ranking and propagation."""

    def __init__(self, measured, stats, old, original, cfg, protocol, *, measured_reliability=None):
        self.old,self.original,self.cfg,self.protocol=old,original,cfg,protocol
        self.prior=stats["prior"]
        self.priors={**stats["pairs"],"start":stats["start"]}
        self.raw=measured["rows"]
        self.anchor=correction(measured["anchor"],stats["bias"],old)
        self.anchors=[self.anchor,measured["anchor"]]
        self.rows=descriptors(self.raw,self.prior,old)
        if measured_reliability is not None:
            for row in self.rows:
                row["reliability"] = measured_reliability[row["id"]]
        self.by_id={r["id"]:r for r in self.rows}
        self.tracks=independent_tracks(self.rows,self.prior,old,cfg)

    @lru_cache(maxsize=16384)
    def pair(self,i,j,mode):
        return pair_evidence(self.by_id[i],self.by_id[j],self.priors,mode)

    def extent(self,a,b):
        return self.pair(min(a,b),max(a,b),"extent")

    @lru_cache(maxsize=32)
    def f0(self):
        return solve(self.rows,self.anchor,self.prior,self.old,"B4")

    @lru_cache(maxsize=32)
    def anchor_map(self):
        rows = [{**r, "quantiles": np.asarray(r["quantiles"])} for r in self.raw]
        return anchor_only(rows,self.anchor,self.prior,self.original,"C1",.3)

    @lru_cache(maxsize=128)
    def alignment(self, mode, pair_score=None):
        local=mode=="local"
        compatibility="3d" if mode=="3d" else "longitudinal"
        options=repair_tracks(self.rows,self.tracks,self.cfg,self.protocol) if local else self.tracks
        modified={**self.cfg,"ordinal_track_hypotheses":12} if local else self.cfg
        return align_tracks(self.rows,options,self.prior,modified,self.priors,
                            compatibility=compatibility,pair_score=pair_score)

    @lru_cache(maxsize=128)
    def candidates(self, mode):
        local=mode=="local"
        alignments=self.alignment(mode)
        raw=absolute_hypotheses(alignments,self.anchor,self.prior,self.priors,self.cfg)
        if local:
            baseline,_=self.candidates("longitudinal")
            raw=[{**h,"source":"local ordinal alignment"} for h in raw]+[
                {**h,"source":"independent ordinal alignment"} for h in baseline]
            alignments=alignments+self.candidates("longitudinal")[1]
        evidence=self.extent if mode=="3d" else lambda a,b:self.pair(min(a,b),max(a,b),"longitudinal")
        candidates=ranked_pool(raw,self.by_id,self.tracks,self.anchor,self.prior,self.cfg,self.priors,evidence)
        return candidates,alignments

    @lru_cache(maxsize=32)
    def verification_pool(self):
        raw, _ = self.candidates("local")
        raw=[*raw, *(archived_hypothesis(name,r) for name,r in
              (("fold-local consensus",self.f0()),("fold-local anchor",self.anchor_map())))]
        pool=ranked_pool(raw,self.by_id,self.tracks,self.anchor,self.prior,self.cfg,self.priors,self.extent)
        return pool_features(pool)

    def apply(self,pool,alignments,margin,policy,best=False,*,anchor=None,anchors=None):
        anchor=self.anchor if anchor is None else anchor
        anchors=self.anchors if anchors is None else anchors
        if policy=="selective":
            # Keep assignments on a supported sequence. Tighten only new propagated labels.
            base=probability_free_maps(self.rows,pool,self.tracks,alignments,anchor,anchors,
                self.prior,self.cfg,self.extent,margin=margin,propagation=None,best=best,details=False)
            tighter={**self.cfg,"propagation_min_group_support":.48,"propagation_max_gap_fraction":.31}
        else:
            base=None
            tighter=self.cfg
        output=probability_free_maps(self.rows,pool,self.tracks,alignments,anchor,anchors,
            self.prior,tighter,self.extent,margin=margin,propagation="cautious" if policy=="selective" else policy,
            best=best,details=False)
        if base is not None:
            prior_rows={r["id"]:r for r in base["clusters"]}
            conflict=any(len({h["labels"].get(i) for h in pool if pool[0]["score"]-h["score"]<=margin
                              and i in h["labels"]})>1 for i in self.by_id) if pool else False
            output["clusters"]=[prior_rows[r["id"]] if prior_rows[r["id"]]["level"] is not None
                                or (conflict and r["propagated"]) else r for r in output["clusters"]]
            first={r["level"] for r in output["clusters"] if r["relative"]==1 and r["level"] is not None}
            output["first_level"]=next(iter(first)) if len(first)==1 else None
        return output

    def infer(self,method,head=None,margin=None,policy=None,*,best=False):
        if method=="F0":
            return self.f0()
        base, alignments=self.candidates("3d" if method=="T2" else "local" if method in
                                        ("T3","T4","T4 statistical","T5") else "longitudinal")
        if method in ("T4","T4 statistical","T5"):
            base=reorder(self.verification_pool(),head if method!="T4" else None)
        return self.apply(base,alignments,self.cfg["comparison_margin"] if margin is None else margin,
                          (None if method=="T0" else "cautious") if policy is None else policy,best)

    def clear(self):
        for method in (self.pair,self.alignment,self.candidates,self.verification_pool,self.f0,self.anchor_map):
            method.cache_clear()
