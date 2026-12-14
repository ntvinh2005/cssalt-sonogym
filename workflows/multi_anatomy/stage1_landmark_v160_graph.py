"""Signed relationships on frozen measured anatomical clusters."""

from collections import defaultdict, deque
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from .stage1_landmark_v134a_rules import anchor_error, label_groups, level_centers
from .stage1_landmark_v150_oracle import MAX_COST, MIN_FAMILIES, l5_costs

OFFSETS = np.arange(-4, 5)
UNRESOLVED = 5


def edges(rows, spacing, plan):
    nearest = set()
    for i, row in sorted(rows.items()):
        distances = sorted((abs(row["s_common"]-r["s_common"]), j)
                           for j, r in rows.items() if i != j)
        nearest.update(tuple(sorted((i, j))) for d, j in distances[:plan["nearest_neighbors"]]
                       if d <= spacing*plan["edge_radius_spacing"])
    return sorted(nearest)


def components(nodes, connections):
    adj = {i: [] for i in nodes}
    for i, j in connections:
        if i in adj and j in adj:
            adj[i].append(j)
            adj[j].append(i)
    seen = set()
    for node in sorted(adj):
        if node in seen:
            continue
        seen.add(node)
        frontier = deque([node])
        group = []
        while frontier:
            i = frontier.popleft()
            group.append(i)
            for j in adj[i]:
                if j not in seen:
                    seen.add(j)
                    frontier.append(j)
        yield sorted(group)


def canonical(labels, connections):
    return tuple(tuple((i, labels[i]-min(labels[j] for j in group)) for i in group)
                 for group in components(labels, connections))


def oracle_relations(connections, ownership):
    return {(i, j): ownership[j]-ownership[i] for i, j in connections
            if i in ownership and j in ownership}


def integrate_offsets(relations):
    adj = defaultdict(list)
    for (i, j), delta in relations.items():
        adj[i].append((j, delta))
        adj[j].append((i, -delta))
    output = []
    for group in components(adj, relations):
        labels = {group[0]: 0}
        frontier = deque(labels)
        while frontier:
            i = frontier.popleft()
            for j, delta in adj[i]:
                value = labels[i]+delta
                if j in labels:
                    if labels[j] != value:
                        raise ValueError("Inconsistent relative oracle cycle")
                else:
                    labels[j] = value
                    frontier.append(j)
        output.extend(canonical(labels, relations))
    return tuple(output)


def translations(component, numberer, anchors, plan, landmark=None, offsets=None):
    item = dict(component)
    hi = max(item.values())
    choices = []
    for start in range(1, 6-hi):
        labels = {i: slot+start for i, slot in item.items()}
        caudal = hi+start
        center = level_centers(label_groups(labels), numberer.by_id)[caudal]
        residuals = [abs(float(anchor_error(center, caudal, a, numberer.prior, numberer.priors)))
                     if a.get("valid") else None for a in anchors]
        passed = [k for k, v in enumerate(residuals) if v is not None
                  and v <= numberer.cfg["absolute_anchor_limit"]]
        landmark_cost = None
        if landmark is not None:
            origin, extent = landmark
            costs = []
            for shift in (-plan["c1_radius_mm"], 0., plan["c1_radius_mm"]):
                fits, _ = l5_costs({"labels": labels}, numberer.by_id, origin+[shift, 0., 0.], extent, offsets)
                if len(fits) >= MIN_FAMILIES:
                    costs.append(float(np.mean(list(fits.values()))))
            if len(costs) == 3:
                landmark_cost = max(costs)
        choices.append({"start": start, "labels": labels, "residuals": residuals, "passed": passed,
                        "landmark_cost": landmark_cost})

    preferred = []
    for k in range(len(anchors)):
        valid = sorted((c["residuals"][k], c["start"]) for c in choices if k in c["passed"])
        if valid and (len(valid) == 1 or valid[1][0]-valid[0][0] >= plan["anchor_margin"]):
            preferred.append(valid[0][1])
    options = set(preferred)
    plausible = [c for c in choices if c["landmark_cost"] is not None and c["landmark_cost"] <= MAX_COST]
    landmark_pick = plausible[0]["start"] if len(plausible) == 1 else None
    pick = next(iter(options)) if len(options) == 1 else None
    if landmark_pick is not None:
        pick = landmark_pick if not options or landmark_pick in options else None
    return choices, pick


def costs(rows, connections, probabilities, spacing, plan, *, weights=None):
    degree = defaultdict(int)
    for i, j in connections:
        degree[i] += 1
        degree[j] += 1
    fragment_count = {i: 1 for i in rows}
    for i, j in connections:
        a, b = rows[i], rows[j]
        if a["track"] and a["track"] == b["track"] and abs(a["s_common"]-b["s_common"]) <= .25*spacing:
            fragment_count[i] += 1
            fragment_count[j] += 1
    reliability = {i: max(.1, r["reliability"])/fragment_count[i] for i, r in rows.items()}
    matrices = {}
    for (i, j), p in zip(connections, probabilities, strict=True):
        a, b = rows[i], rows[j]
        weight = min(reliability[i], reliability[j])*(1/degree[i]+1/degree[j])/2
        if weights is not None:
            weights[i,j] = weight
        logp = np.log(np.maximum(p, plan["probability_floor"]))
        logp -= logp.max()
        displacement = b["s_common"]-a["s_common"]
        if (a["track"] and a["track"] == b["track"] and abs(displacement) >= .65*spacing):
            logp[OFFSETS*displacement > 0] -= plan["ordering_cost"]
        matrix = np.zeros((6, 6))
        matrix[:5, :5] = -weight*logp[np.arange(5)[None, :]-np.arange(5)[:, None]+4]
        matrices[i, j] = matrix
    return {i: plan["unresolved_cost"]*r for i, r in reliability.items()}, matrices


def energy(labels, penalties, matrices):
    return (sum(cost for i, cost in penalties.items() if i not in labels)
            + sum(m[labels.get(i, UNRESOLVED), labels.get(j, UNRESOLVED)]
                  for (i, j), m in matrices.items()))


def optimize(penalties, matrices, seconds, *, paths=(), removal=None, unary=None,
             precedence=(), excluded=(), minimum_assigned=0):
    """Use integral node labels and continuous edge marginals with exact local coupling."""
    started = perf_counter()
    if not penalties:
        return {}, {"status": 0, "certified": True, "value": 0., "bound": 0., "gap": 0., "seconds": 0., "incumbent": True}
    ids = sorted(penalties)
    at = {i: 6*k for k, i in enumerate(ids)}
    width = 6*len(ids)
    edge_end = width+36*len(matrices)
    switch = {e: edge_end+26*k for k,e in enumerate(matrices)} if removal is not None else {}
    value = np.zeros(edge_end+26*len(switch))
    upper_bound = np.ones(len(value))
    signs = {}
    constraint_rows, constraint_cols, lower, upper = [], [], [], []

    def constrain(indices, lo, hi, negative=()):
        signs.update((len(constraint_cols)+k, -1.) for k in negative)
        constraint_rows.extend([len(lower)]*len(indices))
        constraint_cols.extend(indices)
        lower.append(lo)
        upper.append(hi)

    for i in ids:
        constrain(list(range(at[i], at[i]+6)), 1., 1.)
        value[at[i]+UNRESOLVED] = penalties[i]
    if unary is None:
        # The original relative solver fixes a translation gauge per component.
        for group in components(ids, matrices):
            constrain([at[i] for i in group]+[at[i]+UNRESOLVED for i in group], 1., np.inf)
    else:
        for i in ids:
            value[at[i]:at[i]+5] = unary[i]
    if minimum_assigned:
        constrain([at[i]+UNRESOLVED for i in ids], 0., len(ids)-minimum_assigned)
    for i, j in precedence:
        for slot in range(4):
            constrain([*range(at[i],at[i]+slot+1),*range(at[j]+slot+1,at[j]+5)], 0., 1.)
    edge_block = {e:width+36*k for k,e in enumerate(matrices)}
    for old in excluded:
        # Each matching support state or resolved edge offset contributes one.
        # A uniform translation matches every feature of the previous solution.
        matched = []
        size = len(ids)
        for i in ids:
            if i in old:
                matched.extend(range(at[i],at[i]+5))
            else:
                matched.append(at[i]+UNRESOLVED)
        for (i,j), block in edge_block.items():
            if i in old and j in old:
                delta = old[j]-old[i]
                matched.extend(block+6*a+a+delta for a in range(5) if 0<=a+delta<5)
                size += 1
        constrain(matched, 0., size-1)
    # Edge marginal equations have the six edge entries at +1 and the node entry at -1.
    direct = {(p[0],p[-1]) for p in paths if len(p)==2}
    for path in paths:
        if len(path)==2:
            continue
        i, j = path[0], path[-1]
        breaks = [at[k]+UNRESOLVED for k in path[1:-1]]
        if switch:
            breaks.extend(switch[tuple(sorted((a,b)))] for a,b in zip(path,path[1:]))
        for level in range(4):
            ends = [*range(at[i],at[i]+level+1), *range(at[j]+level+1,at[j]+5)]
            constrain([*ends,*breaks], -np.inf, 1., range(len(ends),len(ends)+len(breaks)))
    for k, ((i, j), matrix) in enumerate(matrices.items()):
        block = np.arange(width+36*k, width+36*(k+1)).reshape(6, 6)
        value[block.ravel()] = matrix.ravel()
        for axis, node in ((block, i), (block.T, j)):
            for slot, indices in enumerate(axis):
                constrain([at[node]+slot, *indices], 0., 0., (0,))
        invalid = np.zeros((5,5), dtype=bool)
        if (i,j) in direct:
            invalid |= np.triu(np.ones((5,5),bool), 1)
        if (j,i) in direct:
            invalid |= np.tril(np.ones((5,5),bool), -1)
        if not switch:
            upper_bound[block[:5,:5][invalid]] = 0.
            continue
        z = switch[i,j]
        removed = np.arange(z+1,z+26)
        constrain([z,*removed], 0., 0., (0,))
        value[removed] = removal[i,j]-matrix[:5,:5].ravel()
        for kept, dropped, forbidden in zip(block[:5,:5].ravel(), removed, invalid.ravel(), strict=True):
            constrain([dropped,kept], 0. if forbidden else -np.inf, 0., (1,))
    data = np.ones(len(constraint_cols))
    for pos, sign in signs.items():
        data[pos] = sign
    constraints = coo_array((data, (constraint_rows, constraint_cols)),
                            shape=(len(lower), len(value))).tocsc()
    # SciPy's HiGHS interface requires 32-bit sparse index buffers.
    constraints.indices = constraints.indices.astype(np.int32)
    constraints.indptr = constraints.indptr.astype(np.int32)
    integer = np.zeros(len(value), dtype=np.uint8)
    integer[:width] = 1
    if switch:
        integer[list(switch.values())] = 1
    result = milp(value, integrality=integer, bounds=Bounds(0., upper_bound),
                  constraints=LinearConstraint(constraints, lower, upper),
                  options={"time_limit": seconds, "mip_rel_gap": 0., "threads": 1})
    if result.x is None:
        bound = getattr(result, "mip_dual_bound", None)
        return {}, {"status": int(result.status), "certified": False, "value": None,
                    "bound": bound, "gap": None, "seconds": perf_counter()-started, "incumbent": False}
    solution = {
        i: int(np.argmax(result.x[at[i]:at[i]+6])) for i in ids}
    labels = {i: slot for i, slot in solution.items() if slot != UNRESOLVED}
    removed = [e for e, k in switch.items() if result.x[k]>.5]
    cost = float(energy(labels, penalties, matrices)
                 + sum(removal[e]-matrices[e][labels[e[0]],labels[e[1]]] for e in removed))
    if unary is not None:
        cost += sum(unary[i][slot] for i, slot in labels.items())
    if result.x is not None and not np.isclose(cost, result.fun, atol=1e-5):
        raise ValueError("Decoded assignment differs from the MILP objective")
    certified = bool(result.status == 0 and result.x is not None)
    bound = getattr(result, "mip_dual_bound", None)
    return labels, {"status": int(result.status), "certified": certified, "value": cost,
                    "bound": bound, "gap": None if bound is None else (cost-bound)/max(abs(cost), 1e-9),
                    "seconds": perf_counter()-started, "incumbent": result.x is not None,
                    **({"removed": removed} if removal is not None else {})}


def alternatives(labels, penalties, matrices, cap, *, removed=None):
    def value(assignment):
        return energy(assignment,penalties,matrices)+sum(
            weight for (i,j),weight in (removed or {}).items() if i in assignment and j in assignment)

    best = canonical(labels, matrices)
    distinct = {best: value(labels)}
    for i in penalties:
        for slot in range(6):
            if slot == labels.get(i, UNRESOLVED):
                continue
            other = dict(labels)
            if slot == UNRESOLVED:
                other.pop(i, None)
            else:
                other[i] = slot
            key = canonical(other, matrices)
            distinct[key] = min(distinct.get(key, np.inf), value(other))
    return [best, *sorted((key for key in distinct if key != best),
                          key=lambda key: (distinct[key], key))[:cap-1]]
