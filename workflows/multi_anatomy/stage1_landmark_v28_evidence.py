"""Common-support comparisons on frozen signed edges and structured observations."""

from collections import defaultdict

import numpy as np


def level_map(candidate):
    return {int(i):int(v) for i,v in candidate["completed"].items()}


class Evidence:
    def __init__(self, nodes, edges, probabilities, landmark, spacing, cfg):
        self.nodes = {r["id"]:r for r in nodes}
        self.edges = {tuple(e):np.asarray(p) for e,p in zip(edges,probabilities,strict=True)}
        self.cfg = cfg
        self.spacing = spacing
        self.hypotheses = [] if landmark.get("ambiguous",False) else landmark.get("hypotheses",[])
        self.lane = {i:r["lanes"][0] for i,r in self.nodes.items() if len(r["lanes"])==1}
        self.support = {i:r["point_count"] for i,r in self.nodes.items()}
        self.track = {i:r["track"] for i,r in self.nodes.items()}
        self.cycles = self.contradictory_triangles()

    def contradictory_triangles(self):
        adjacent=defaultdict(set)
        for i,j in self.edges:
            adjacent[i].add(j)
        offset={e:int(p.argmax())-4 for e,p in self.edges.items()}
        return [(i,j,k) for i,j in self.edges for k in adjacent[j]&adjacent[i]
                if offset[i,j]+offset[j,k]!=offset[i,k]]

    def compare(self, proposal, base):
        common = proposal.keys()&base.keys()
        weight = lambda ids:sum(self.support[i] for i in ids)
        common_mass = weight(common)
        union = weight(proposal.keys()|base.keys())
        support = common_mass/max(1,union)
        changed = {i for i in common if proposal[i]!=base[i]}
        touched = [e for e in self.edges if e[0] in common and e[1] in common and set(e)&changed]
        witnesses = touched or [e for e in self.edges if set(e)<=common]
        changes = {e:float(self.edges[e][proposal[e[1]]-proposal[e[0]]+4]-
                           self.edges[e][base[e[1]]-base[e[0]]+4]) for e in witnesses}
        critical = sorted(changes,key=lambda e:(-changes[e],e))
        mean = lambda x:float(np.mean(x)) if len(x) else None
        tracks = defaultdict(list)
        for (i,j),v in changes.items():
            if self.track[i] and self.track[i]==self.track[j]:
                tracks[self.track[i]].append(v)
        lane_stress = {}
        for lane in sorted({self.lane[i] for e in witnesses for i in e if i in self.lane}):
            kept = [v for e,v in changes.items() if all(self.lane.get(i)!=lane for i in e)]
            lane_stress[lane]=mean(kept) if len(kept)>=self.cfg["min_edge_witnesses"] else None
        usable_cycles = [r for r in self.cycles if set(r)<=common and set(r)&changed]
        def cycle_mismatch(z):
            return sum(int(self.edges[a,b].argmax())!=z[b]-z[a]+4 for i,j,k in usable_cycles
                       for a,b in ((i,j),(j,k),(i,k)))
        improvements = []
        for h in self.hypotheses:
            margins = {int(i):w for i,w in h["family_weights"].items()}
            improvements.append(sum(w*(int(proposal.get(i)==5)-int(base.get(i)==5)) for i,w in margins.items()))
        strongest = mean([changes[e] for e in critical[1:]]) if len(critical)>self.cfg["min_edge_witnesses"] else None
        return {"jaccard":support,"common_points":common_mass,"added_points":weight(proposal.keys()-base.keys()),
                "removed_points":weight(base.keys()-proposal.keys()),"changed_common_points":weight(changed),
                "changed_nodes":len(changed),"witnesses":len(witnesses),"relative":mean(list(changes.values())),
                "track":mean([mean(v) for v in tracks.values()]),"without_strongest":strongest,
                "lane_stress":lane_stress,"sole_lane_changed":sum(i in self.lane for i in changed),
                "tiny_changed":sum(self.support[i]<self.cfg["small_cluster_vertices"] for i in changed),
                "median_axial_IQR_fraction":median_axial_extent(self.nodes,changed,self.spacing),
                "contradictory_triangles":len(usable_cycles),
                "cycle":cycle_mismatch(base)-cycle_mismatch(proposal) if usable_cycles else None,
                "landmark":float(np.average(improvements,weights=[h["weight"] for h in self.hypotheses]))
                     if improvements else None,"minimum_landmark_margin":min(improvements,default=None)}


def median_axial_extent(nodes, ids, spacing):
    extents = [abs(nodes[i]["quantiles"][3][0]-nodes[i]["quantiles"][1][0])/spacing for i in ids]
    return float(np.median(extents)) if extents else None


def replacement(proposal, baseline, evidence, cfg):
    score = proposal.get("score")
    base_score = baseline.get("score")
    robust = [evidence["relative"],evidence["without_strongest"],*evidence["lane_stress"].values()]
    landmark = evidence["minimum_landmark_margin"]
    reasons = {
        "different_candidate":proposal["identity"]!=baseline["identity"],
        "positive_S2":score is not None and base_score is not None and score-base_score>1e-10,
        "matched_support":evidence["jaccard"]>=cfg["support_jaccard"],
        "retain_assignments":evidence["removed_points"]==0,
        "affirmative_landmark":landmark is not None and landmark>=cfg["landmark_min_margin"],
        "robust_relationships":all(v is not None and v>=-1e-12 for v in robust),
        "enough_witnesses":evidence["witnesses"]>=cfg["min_edge_witnesses"]}
    return {"accepted":all(reasons.values()),"conditions":reasons,
            "failed":[k for k,v in reasons.items() if not v]}
