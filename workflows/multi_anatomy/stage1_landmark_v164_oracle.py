"""Exact evaluator-only preservation frontier for sealed candidate maps."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Choice:
    identity: int
    gained: int
    damaged: int

    @property
    def net(self):
        return self.gained-self.damaged


def transitions(labels, before, reference, mask):
    original = mask & (before>0) & (before==reference)
    good = mask & (labels>0) & (labels==reference)
    return {"gained":int((good&~original).sum()),"damaged":int((original&~good).sum()),
            "preserved":int((original&good).sum()),"correct":int(good.sum()),
            "assigned":int((mask&(labels>0)).sum())}


def budget(correct,basis_points):
    return correct*basis_points//10000


def catastrophe(before, after, qualified, percent=20):
    return 100*after < percent*qualified <= 100*before


def frontier(cases, maximum=None, min_improved=2):
    """Keep nondominated states at exact damage and capped improved-case count.

    The second coordinate preserves solutions satisfying the independent
    minimum-improved requirement even if a one-case solution has higher utility.
    """
    states = {(0,0):(0,0,0,())}
    for options in cases:
        if not any(v.identity==0 and v.net==v.damaged==0 for v in options):
            raise ValueError("Exact A1 fallback is required for every anatomy")
        # No negative-net choice can help under an upper damage bound.
        local = {}
        for v in options:
            if v.net < 0:
                continue
            if v.damaged not in local or (v.net,-v.identity)>(local[v.damaged].net,-local[v.damaged].identity):
                local[v.damaged] = v
        active = []
        best = -1
        for d,v in sorted(local.items()):
            if v.net>best:
                active.append(v)
                best = v.net
        next_states = {}
        for (damaged, _),(net,imp,gain,history) in states.items():
            for v in active:
                d = damaged+v.damaged
                if maximum is not None and d>maximum:
                    continue
                i = imp+int(v.net>0)
                key = d,min(min_improved,i)
                alt = net+v.net,i,gain+v.gained,(*history,v.identity)
                old = next_states.get(key)
                if old is None or alt[:2]>old[:2]:
                    next_states[key] = alt
        strongest = {}
        states = {}
        for (d,i),value in sorted(next_states.items()):
            if value[0]>strongest.get(i,-1):
                strongest[i] = value[0]
                states[d,i] = value
    return [{"damaged":d,"net":v[0],"improved":v[1],"gained":v[2],"ids":v[3]}
            for (d,_),v in sorted(states.items())]


def optimum(states, cap=None, min_improved=0):
    return max((v for v in states if (cap is None or v["damaged"]<=cap) and v["improved"]>=min_improved),
               key=lambda v:(v["net"],-v["damaged"],v["improved"]),default=None)
