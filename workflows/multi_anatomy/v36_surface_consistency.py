"""Share valid path witnesses upward along the three nested edge sets."""

from pathlib import Path

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt


def shared_paths(source, destination):
    inputs=sealed(source/"actor_seal.json")
    digests={}
    counts={"E0":dict(B0=0,B1_ablation=0),"A2":dict(B0=0,B1_ablation=0)}
    for case,digest in sorted(inputs.items()):
        path=source/"actor"/f"{case}.json"
        check(path,digest)
        z=sealed(path)
        for route,pairs in z["pairs"].items():
            for r in pairs:
                graph=r["arms"]
                if not graph:
                    continue
                for child,parent in (("B1","B1_ablation"),("B1_ablation","B0")):
                    found,expected=graph[child],graph[parent]
                    if found["path"] and (not expected["path"] or found["path_mm"]<expected["path_mm"]):
                        # The narrower graph is an edge subset of the wider graph.
                        # A witness satisfies the same path limit and needs no extra interpolation.
                        graph[parent]={**found,"witness_source":child}
                        counts[route][parent]+=1
                if graph["B1"]["path"] and not all(graph[k]["path"] for k in ("B0","B1_ablation")):
                    raise ValueError("A qualified path must exist in each wider edge set")
        loc=destination/"actor"/f"{case}.json"
        receipt(loc,{**z,"sealed_original":digest})
        digests[case]=file_sha256(loc)
    receipt(destination/"actor_seal.json",digests)
    receipt(destination/"nested_witness_receipt.json",dict(input=file_sha256(source/"actor_seal.json"),
        method="Copy a physically identical, shorter qualified path into an edge superset when needed.",
        reused_paths=counts))
