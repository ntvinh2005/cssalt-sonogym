"""Number independently solved tracks and compare archived hypotheses on common evidence."""

from functools import lru_cache
from itertools import combinations
from statistics import median

import numpy as np

from .stage1_landmark_v132_rules import TRACKS, candidates, paths, position_view, tracks as legacy_tracks
from .stage1_landmark_v133_priors import pair_evidence
from .stage1_landmark_v134a_ordinal import align_tracks, independent_tracks


def key_of(hypothesis):
    return tuple(sorted((int(i),int(level)) for i,level in hypothesis["labels"].items() if level is not None))


def label_groups(labels):
    groups={}
    for cid,level in labels.items():
        groups.setdefault(level,[]).append(cid)
    return tuple((lev,tuple(sorted(members))) for lev,members in sorted(groups.items(),reverse=True))


def archived_hypothesis(name,result):
    labels={r["id"]:r["level"] for r in result["clusters"] if r["level"] is not None}
    return {"source":name,"labels":labels,"reason":"archived measured prediction"}


def start_gap(level,prior,priors):
    original=prior["gap"]+(5-level)*prior["spacing"]
    fit=priors.get("start",{}).get(str(level),{}).get("consensus",{})
    if fit.get("anatomies",0)<6:
        return original,prior["gap_sd"]
    return .6*original+.4*fit["median_mm"],max(fit["scale_mm"],prior["gap_sd"])


def anchor_error(first,level,anchor,prior,priors):
    gap,local_scale=start_gap(level,prior,priors)
    uncertainty=(anchor.get("uncertainty_mm") or 6.)/1.645
    return (first-anchor["s"]-gap)/np.hypot(local_scale,uncertainty)


def absolute_hypotheses(relative,anchor,prior,priors,cfg):
    if not anchor.get("valid"):
        return []
    hypotheses=[]
    for alignment in relative:
        positions=alignment["positions"]
        if len(positions)<2:
            continue
        low,high=positions[0]["slot"],positions[-1]["slot"]
        for level in range(5,high-low,-1):
            residual=anchor_error(positions[0]["center"],level,anchor,prior,priors)
            if abs(residual)>cfg["absolute_anchor_limit"]:
                continue
            labels={}
            for p in positions:
                given=level-p["slot"]+low
                labels.update({cid:given for cid in p["members"]})
                labels.update({d["id"]:given for d in p.get("suppression",())})
            hypotheses.append({"source":"track-first","labels":labels,"first_level":level,
                               "reason":"ordered measured tracks with an admissible Sacrum start"})
    return hypotheses[:cfg["pool_limit_per_generator"]]


def level_centers(groups,observations):
    return {lev:float(np.average([observations[i]["s_common"] for i in ids],
                                weights=[max(.1,observations[i]["reliability"]) for i in ids]))
            for lev,ids in groups}


def independence_agreement(labels,independent):
    scores=[]
    for track in independent.values():
        for direction in ("hypotheses","reverse_hypotheses"):
            alternatives=[]
            for h in track.get(direction,())[:5]:
                kept=[(p["slot"],labels[p["representative"]]) for p in h["positions"]
                      if p["representative"] in labels]
                if len(kept)<2:
                    continue
                checks=[(b[0]-a[0],a[1]-b[1]) for a,b in zip(kept,kept[1:])]
                alternatives.append((sum(a==b for a,b in checks),len(checks)))
            if alternatives:
                yes,total=max(alternatives,key=lambda q:(q[0]/q[1],q[1]))
                scores.append(yes/total)
    return float(np.mean(scores)) if scores else 0.


def common_score(hypothesis,observations,independent,anchor,prior,cfg,priors,evidence):
    """Score a candidate in the common measured frame, without generator objectives."""
    labels=hypothesis["labels"]
    groups=label_groups(labels)
    centers=level_centers(groups,observations)
    local=np.clip([1-.55*abs((centers[b]-centers[a])/(a-b)/prior["spacing"]-1)
                   for a,b in zip(centers,list(centers)[1:])],0,1)
    ordered=float(np.mean(local)) if len(local) else 0.
    votes=[]
    pair_values=[]
    for level,members in groups:
        slots={}
        for i in members:
            r=observations[i]
            if r["track"]:
                slots.setdefault(r["track"],[]).append(i)
        primary=[max(ids,key=lambda i:observations[i]["reliability"]) for ids in slots.values()]
        vote=sum(min(1.25,sum(observations[i]["reliability"] for i in primary if observations[i]["part"]==part))
                 for part in range(3))
        votes.append(vote)
        pair_values.extend(np.tanh(evidence(i,j)["score"]) for i,j in combinations(primary,2))
    target=sum(min(1.25,max((r["reliability"] for r in observations.values() if r["part"]==part),default=0)
                   * (1.4 if part<2 else 1.)) for part in range(3))
    coverage=sum(votes)/max(1.,target*min(5,len(centers)+1))
    vote_support=float(np.clip(np.mean(votes)/max(1.,target),0,1))
    coverage=float(np.clip(coverage,0,1))
    geometry=(1+float(np.mean(pair_values)))/2 if pair_values else .50
    order=independence_agreement(labels,independent)
    first=next(iter(centers))
    residual=anchor_error(centers[first],first,anchor,prior,priors) if anchor.get("valid") else 3.
    anchor_score=1/(1+.42*residual**2)
    probable_l5=anchor.get("s",0)+prior["gap"] if anchor.get("valid") else centers[first]
    absent=max((r["reliability"] for r in observations.values() if r["id"] not in labels
                and abs(r["s_common"]-probable_l5)<.24*prior["spacing"]
                and r["s_common"]<centers[first]-.40*prior["spacing"]),default=0.)
    labeled_weight=sum(r["reliability"] for r in observations.values() if r["id"] in labels)
    total_weight=sum(r["reliability"] for r in observations.values())
    measured_fraction=labeled_weight/max(1.,total_weight)
    weights={"coverage": .21,"voting": .17,"same_level": .08,"ordinal": .18,"spacing": .12,
             "observations":.10,"absolute":cfg["anchor_penalty_scale"]}
    scores={"coverage":coverage,"voting":vote_support,"same_level":geometry,"ordinal":order,
            "spacing":ordered,"observations":measured_fraction,"absolute":float(anchor_score)}
    objective=sum(weights[n]*scores[n] for n in weights)-.06*absent
    return float(objective),{**scores,"edge_standardized_residual":float(residual),
                              "unexplained_caudal":float(absent)}


def local_repairs(baseline,alternatives,limit):
    """Propose a short replacement only when at least two unaffected levels agree."""
    original=baseline["labels"]
    base=dict(label_groups(original))
    repairs=[]
    for h in alternatives:
        donor=h["labels"]
        alternate=dict(label_groups(donor))
        stable={l for l,ids in base.items() if alternate.get(l)==ids}
        if len(stable)<2:
            continue
        for start,stop in ((l,l+d) for l in range(1,6) for d in (0,1) if l+d<=5):
            allowed=set(range(start,stop+1))
            if stable&allowed:
                continue
            affected={cid for cid,lev in donor.items() if lev in allowed}
            if not affected:
                continue
            if any(cid in original and original[cid] not in allowed for cid in affected):
                continue
            merged={i:l for i,l in original.items() if l not in allowed}
            merged.update({i:l for i,l in donor.items() if l in allowed})
            if merged==original:
                continue
            repairs.append({"source":"local repair","labels":merged,"reason":
                            "two or more stable levels kept with a local alternate segment"})
            if len(repairs)>=limit:
                return repairs
    return repairs


def ranked_pool(raw,observations,independent,anchor,prior,cfg,priors,evidence):
    distinct={}
    for h in raw:
        key=key_of(h)
        if not key or any(i not in observations or level not in range(1,6) for i,level in key):
            continue
        if key in distinct:
            sources=distinct[key]["sources"]
            if h["source"] not in sources:
                sources.append(h["source"])
            continue
        score,components=common_score(h,observations,independent,anchor,prior,cfg,priors,evidence)
        distinct[key]={**h,"score":score,"evidence":components,"sources":[h["source"]]}
    ordered=sorted(distinct.values(),key=lambda h:(-h["score"],key_of(h)))
    return [{**h,"id":i} for i,h in enumerate(ordered)]


def typical_group(ids,observations):
    weights={n:max((observations[i]["reliability"] for i in ids if observations[i]["track"]==n),default=0)
             for n in TRACKS}
    return float(min(1.,sum(weights.values())/3.))


def propagate(h,observations,prior,cfg,evidence,cautious):
    labels=dict(h["labels"])
    groups=dict(label_groups(labels))
    centers=level_centers(groups.items(),observations)
    if len(centers)<2:
        return labels
    for i,row in observations.items():
        if i in labels or row["point_count"]<4 or row["reliability"]<.12:
            continue
        near=sorted((abs(row["s_common"]-pos),level) for level,pos in centers.items())
        gap,lev=near[0]
        if gap>cfg["propagation_max_gap_fraction"]*prior["spacing"] or (
                near[1][0]-gap<cfg["propagation_neighbor_margin_fraction"]*prior["spacing"]):
            continue
        if row["spread_mm"]>prior["spacing"]:
            continue
        partners=[j for j in groups[lev] if observations[j]["track"]!=row["track"]]
        if cautious:
            strength=typical_group(groups[lev],observations)
            if strength<cfg["propagation_min_group_support"] or not partners:
                continue
            agreement=[evidence(i,j)["score"] for j in partners]
            if float(median(agreement))<-.35:
                continue
        labels[i]=lev
    return labels


def h_display(h,observations):
    groups=label_groups(h["labels"])
    first=groups[0][0]
    return {"id":h["id"],"first_level":first,"score":h["score"],"source":" / ".join(h["sources"]),
            "labels":h["labels"],"observed_levels":[l for l,_ in groups],"evidence":h["evidence"]}


def display_positions(h,observations):
    groups=label_groups(h["labels"])
    centers=level_centers(groups,observations)
    first=groups[0][0]
    result=[]
    for l,ids in groups:
        names=sorted({observations[i]["track"] for i in ids if observations[i]["track"]})
        parts=sorted({observations[i]["part"] for i in ids})
        counts={n:sum(observations[i]["track"]==n for i in ids) for n in names}
        result.append({"slot":first-l,"center":centers[l],"members":list(ids),"tracks":names,
                       "families":parts,"quality":max(observations[i]["reliability"] for i in ids),
                       "support":typical_group(ids,observations),"level":l,
                       "bilateral":len(names)>len(parts),"duplicate_ids":[i for i in ids if counts.get(
                            observations[i]["track"],0)>1],
                       "missing_tracks":[n for n in TRACKS if n not in names]})
    return result


def probability_free_maps(rows,ranked,independent,alignments,anchor,anchors,prior,cfg,evidence,
                          *,margin,propagation,best,details):
    observations={r["id"]:r for r in rows}
    top=ranked[0] if ranked else None
    near=[h for h in ranked if top["score"]-h["score"]<=margin]
    mapped=[h["completed"] if propagation=="cautious" and "completed" in h else
            propagate(h,observations,prior,cfg,evidence,propagation=="cautious") if propagation else h["labels"]
            for h in near]
    positions=display_positions(top,observations) if top else (alignments[0]["positions"] if alignments else [])
    relative={i:p["slot"]+1 for p in positions for i in p["members"]}
    b0=top["labels"] if top else {}
    stable=[]
    for row in rows:
        cid=row["id"]
        choices=[h.get(cid) for h in mapped]
        proposed=choices[0] if choices else None
        different={c for c in choices if c is not None}
        same=proposed is not None and len(different)==1 and choices.count(proposed)>=max(1,.66*len(choices))
        if cid not in b0 and proposed is not None:
            same=same and choices.count(proposed)==len(choices)
        emitted=proposed if same or best else None
        alternative=sorted(different)
        rel=relative.get(cid)
        if top and rel is None and proposed is not None:
            rel=max(top["labels"].values())-proposed+1
        group=next((p for p in positions if p["slot"]+1==rel),None)
        first=min((h["score"] for h in near if cid in h["labels"]),default=None)
        ratio=choices.count(proposed)/len(choices) if choices and proposed else 0.
        reason=("propagated" if cid not in b0 else "consensus") if emitted is not None else (
                "competing_shift" if len(alternative)>1 else "ambiguous_boundary" if proposed else
                "rejected_propagation" if top else "no_absolute_start")
        stable.append({"id":cid,"part":row["part"],"side":row["side"],"track":row["track"],
                       "level":emitted,"relative":rel,"reason_code":reason,"reason":reason.replace("_"," "),
                       "families":group["families"] if group else [],"evidence":ratio,
                       "confidence":ratio*row["reliability"],"cluster_confidence":row["reliability"],
                       "relative_confidence":group["support"] if group else 0.,
                       "absolute_confidence":ratio if len(alternative)<=1 else 0.,
                       "alternative_levels":alternative,"propagated":cid not in b0 and emitted is not None,
                       "uncertain":not same,"outlier":rel is None,"outside_scope":False,
                       "duplicate":bool(group and cid in group.get("duplicate_ids",()))})
    first={r["level"] for r in stable if r["relative"]==1 and r["level"] is not None}
    latent=[{"slot":i,"level":None,"members":[],"latent":True}
            for i in range(len(positions) and positions[-1]["slot"])
            if i not in {p["slot"] for p in positions}]
    result={"anchor":anchor,"anchor_candidates":anchors,"tracks":independent,
            "chains":{family:{"positions":[p for n,t in independent.items() if n.startswith(family)
                                         for p in t["positions"]]} for family in ("TP","SAP","SP")},
            "primary":None,"positions":positions,"forward":positions,"backward":[],
            "first_level":next(iter(first)) if len(first)==1 else None,
            "hypotheses":[h_display(h,observations) for h in ranked[:12]],"plausible_count":len(near),
            "latent_positions":latent,"cross_chain_pairs":[p["members"] for p in positions if 0 in p["families"] and 1 in p["families"]],
            "clusters":stable,"reason":"common measured numbering hypotheses" if top else "no supported absolute start"}
    if details:
        result["group_hypotheses"]=[p for proposal in alignments for p in proposal["positions"]]
        result["retained_path_nodes"]=list(range(len(result["group_hypotheses"])))
        result["candidate_hypotheses"]=[{"id":h["id"],"source":h["source"],"labels":h["labels"],
                                      "score":h["score"],"evidence":h["evidence"]} for h in ranked]
        result["edges"]=[]
        selected=set()
        for p in positions:
            for a,b in combinations(p["members"],2):
                selected.add(tuple(sorted((a,b))))
        pool=set(selected)
        for p in result["group_hypotheses"]:
            pool.update(tuple(sorted((a,b))) for a,b in combinations(p["members"],2))
        for a,b in sorted(pool,key=lambda k:(k not in selected,k))[:120]:
            e=evidence(a,b)
            result["edges"].append({"ids":e.get("ordered_ids",[a,b]),"delta_mm":e["displacement_mm"],
                                   "expected_same_mm":e["expected_mm"],"expected_adjacent_mm":e.get("expected_adjacent_mm"),
                                   "same_cost":e["same_cost"],"adjacent_cost":e["adjacent_cost"],"score":e["score"],
                                   "relation":e["relation"],"accepted":(a,b) in selected,
                                   "reason":"selected ordinal correspondence" if (a,b) in selected else "competing ordinal alignment"})
    return result


class Numbering:
    def __init__(self,rows,anchor,anchors,prior,old,cfg,priors,archive):
        self.rows=rows
        self.observations={r["id"]:r for r in rows}
        self.anchor,self.anchors=anchor,anchors
        self.prior,self.old,self.cfg,self.priors=prior,old,cfg,priors
        self.archive=archive
        self.independent=independent_tracks(rows,prior,old,cfg)

    @lru_cache(maxsize=128)
    def alignment(self,compatibility,vote,families,single,ordinal):
        if ordinal:
            return align_tracks(self.rows,self.independent,self.prior,self.cfg,self.priors,
                                compatibility=compatibility,vote=vote,families=families,single=single)
        old_tracks=legacy_tracks(self.rows,self.prior,self.old)
        nodes=candidates(self.rows,old_tracks,self.prior,self.old,families,vote)
        top=paths(nodes,self.prior,self.old,self.old["lumbar_levels"])
        return [{"positions":position_view(nodes,p)} for p in top[:self.cfg["ordinal_alignment_hypotheses"]]]

    @lru_cache(maxsize=4096)
    def pair(self,a,b,mode):
        return pair_evidence(self.observations[a],self.observations[b],self.priors,mode)

    @lru_cache(maxsize=128)
    def rank(self,single,compatibility,vote,families,ordinal,mixed):
        alignments=self.alignment(compatibility,vote,families,single,ordinal)
        raw=absolute_hypotheses(alignments,self.anchor,self.prior,self.priors,self.cfg)
        evidence=lambda a,b:self.pair(min(a,b),max(a,b),"extent" if compatibility=="3d" else "longitudinal")
        if mixed and self.anchor.get("valid"):
            baseline=archived_hypothesis("V13.2",self.archive["B0"])
            pre=ranked_pool(raw,self.observations,self.independent,self.anchor,self.prior,self.cfg,self.priors,evidence)
            raw+=local_repairs(baseline,pre,self.cfg["max_hybrids"])
            raw+=[archived_hypothesis(source,self.archive[name]) for name,source in (
                ("B0","V13.2"),("Anchor","V13.1"),("C4","V13.3"),("C4/best","V13.3 best-estimate"))]
        return alignments,ranked_pool(raw,self.observations,self.independent,self.anchor,self.prior,self.cfg,
                                      self.priors,evidence),evidence

    def infer(self,method,margin=None,details=True):
        if method in self.archive:
            return self.archive[method]
        base,_,variant=method.partition("/")
        comp="longitudinal" if base in ("B1","B2") or variant=="longitudinal" else "3d"
        vote="ordinary" if variant=="ordinary" else "weighted"
        family={"TP":(0,),"SAP":(1,),"SP":(2,),"TP-SAP":(0,1)}.get(variant,(0,1,2))
        alignment,rank,evidence=self.rank(base=="B1",comp,vote,family,variant!="no-ordinal",base in ("B4","B5"))
        if base=="B5":
            propagation="ordinary" if variant=="ordinary-propagation" else "cautious"
        else:
            propagation=None
        value=self.cfg["comparison_margin"] if margin is None else margin
        return probability_free_maps(self.rows,rank,self.independent,alignment,self.anchor,self.anchors,self.prior,
                                     self.cfg,evidence,margin=value,propagation=propagation,best=variant=="best",
                                     details=details)

    def clear(self):
        # Cached methods are shared across one case only.
        self.rank.cache_clear()
        self.alignment.cache_clear()
        self.pair.cache_clear()
