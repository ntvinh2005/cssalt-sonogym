"""Exact path-conditioned anatomical ordering with bounded constraint generation."""

from math import isfinite
from time import perf_counter
import warnings

from .stage1_landmark_v160_graph import alternatives, canonical, costs, optimize
from .stage1_landmark_v162_decode import ordered
from .stage1_landmark_v163_reproduce import inversion_pairs, neighbors, shortest_path


def branch_paths(labels, active, pairs):
    graph = neighbors(labels, active)
    return {path for i,j in pairs if i in labels and j in labels and labels[j]>labels[i]
            if (path := shortest_path(graph,i,j))}


def partitions(labels, active):
    # Preserve the historical omission of singleton clusters from absolute numbering.
    return tuple(c for c in canonical(labels, active) if len(c)>1)


def constrained(rows, edges, p, spacing, plan, fallback, fallback_edges=(), *, deactivate=None, solve=optimize):
    weights = {}
    penalties, matrices = costs(rows,edges,p,spacing,plan,weights=weights)
    removal = ({e:deactivate*weights[e]*(.5+.5*float(q.max())) for e,q in zip(edges,p,strict=True)}
               if deactivate is not None else None)
    pairs = inversion_pairs(rows,spacing)
    graph = neighbors(rows,edges)
    # Seed one deterministic witness per same-track pair. If this path is
    # broken, a subsequent incumbent can expose a different connecting path.
    paths = {path for i,j in pairs if (path := shortest_path(graph,i,j))}
    seeded = len(paths)
    started = perf_counter()
    last = {}
    best_bound = None
    stats = []
    accepted = None
    budget = plan["solve_seconds_per_arm"]
    while (remaining := budget-(perf_counter()-started)) > .01:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",message="Unrecognized options detected.*",category=RuntimeWarning)
            labels, last = solve(penalties, matrices, remaining, paths=sorted(paths), removal=removal)
        bound = last["bound"]
        if bound is not None and isfinite(bound):
            best_bound = bound if best_bound is None else max(best_bound,bound)
        stats.append({k:last.get(k) for k in ("status","value","bound","gap","seconds","incumbent")})
        if not last["incumbent"]:
            break
        removed = set(last.get("removed", ()))
        active = [e for e in edges if e not in removed and set(e)<=labels.keys()]
        invalid = branch_paths(labels,active,pairs)
        if not invalid:
            if not ordered(canonical(labels,active),rows,spacing):
                raise ValueError("The independent anatomical validator rejected a constrained incumbent")
            accepted = labels, active, last["value"]
            break
        if invalid & paths:
            raise ValueError("The MILP violated an installed path constraint")
        paths.update(invalid)
        stats[-1]["invalid_pairs"] = len(invalid)

    groups = [fallback] if fallback else []
    active = []
    value = gap = None
    if accepted is not None:
        labels, active, value = accepted
        main = partitions(labels,active)
        # Use the archived one-node alternatives for H2, and the same bounded
        # neighbor search with explicitly removed edges for H3.
        removed_costs = {e:removal[e] for e in last.get("removed",())}
        remaining_matrices = {e:m for e,m in matrices.items() if e not in removed_costs}
        raw = alternatives(labels,penalties,remaining_matrices,plan["cap_relative"],removed=removed_costs)
        groups = [main]
        for trial in raw:
            trial = tuple(c for c in trial if len(c)>1)
            if trial and trial not in groups and ordered(trial,rows,spacing):
                groups.append(trial)
        if best_bound is not None:
            if best_bound-value>1e-5:
                raise ValueError("A relaxed lower bound exceeds the feasible incumbent")
            gap = max(0.,value-best_bound)/max(abs(value),1e-9)
    else:
        active = list(fallback_edges)
    return groups, {"status":last.get("status"),"decoder":"constrained MILP" if accepted is not None
                    else "confidence forest" if fallback else "abstained",
                    "incumbent":accepted is not None,"incumbent_admissible":accepted is not None,
                    "certified":gap is not None and gap<=1e-7,
                    "value":value,"bound":best_bound,"gap":gap,
                    "seconds":perf_counter()-started,"iterations":stats,"seeded_paths":seeded,
                    "added_paths":len(paths)-seeded,"admissible_relative":len(groups),
                    "active_edges":active,"removed_edges":last.get("removed",[]) if accepted is not None else [],
                    "principal_slots":accepted[0] if accepted is not None else {}}
