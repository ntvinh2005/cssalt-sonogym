"""Expose the sealed held V37 pilot in the existing offline Pipeline Replay."""

import argparse
from pathlib import Path
from shutil import copy2, copytree

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v20_review import package
from .stage1_landmark_v24_review import clusters, feature_plot
from .stage1_landmark_v25_review import link_or_copy
from .stage1_landmark_v29_evaluate import reference
from .stage1_landmark_v29_metrics import compare_fixed, diagnostics, fields
from .stage1_landmark_v29_review import overlay
from .stage1_landmark_v31_evaluate import fixed_index
from .stage1_landmark_v34_review import decoded
from .stage1_landmark_v37_audit import SPEC
from .stage1_landmark_v81_data import json_value, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_a_v3_review import UI, js, packed, read_js


VARIANT = "V37-Hierarchy"
RELEASE = "MODEL_B_V37_HIERARCHICAL_VERTEBRAL_INSTANCE_REVIEW.zip"
LABELS = {"Parts": "E3 anatomical part instances", "B0": "B0 · E2 vertebral groups",
          "B1": "B1 · Fixed-offset vertebral groups", "B2": "B2 · Whole-vertebra embedding",
          "B3": "B3 · Learned longitudinal center voting", "B4": "B4 · Learned 3D center voting",
          "B3_geometry": "Longitudinal geometry control", "B4_geometry": "3D geometry control"}


def export_case(folder, case, root, pilot, stamp):
    base = read_js(folder / "V31-A2.js", "SONO_CASE")
    file = pilot / "predictions" / f"held-{case}.npz"
    check(file, stamp["prediction"])
    data = npz(file)
    xyz = data["xyz_mm"]
    np.testing.assert_array_equal(xyz, decoded(base["xyz"], "<f4").reshape(-1, 3))
    np.testing.assert_array_equal(data["vertex"], decoded(base["vertex"], "<u4"))
    np.testing.assert_array_equal(data["part"], decoded(base["representations"]["J-Long"]["semantic"], "u1"))
    side, part = data["side"], data["part"]
    index_info, _ = reference(root / read_json(SPEC)["v17"], case)
    ix = fixed_index(xyz, index_info)
    given = {"fixed_index": ix, "fixed_part": index_info["part"], "vertex_index": data["vertex"]}
    grade, arms, methods, representations, features, confidence = {}, {}, {}, {}, {}, {}
    votes = {}
    use = np.flatnonzero((data["membership"] >= 0) & (part < 3))[::12]
    for name in LABELS:
        label = "V37-" + name
        key = name if name != "Parts" else "B0"
        member = data[f"{key}_groups"] if name != "Parts" else data["membership"]
        level = data[f"{key}_level"]
        value = data[f"{key}_vector"]
        methods[label] = {**base["methods"]["V31Fill"], "representation": label, "side": packed(side, "i1"),
                          "values": packed(level, "u1"), "measuredAssigned": int((level > 0).sum())}
        representations[label] = {"membership": packed(member, "<i4"), "semantic": packed(part, "u1")}
        arms[label] = {**base["representationAudit"]["arms"]["V31Fill"], "embedding": label,
                       "clusters": clusters(xyz, member), "candidateCount": 0,
                       "selectedSource": "Inherited E3 level map" if not np.any(level != data["B0_level"]) else
                                         "Measured Sacrum translation"}
        confidence[label] = base["representationAudit"]["confidence"]["J-Long"]
        if name == "B2":
            features[label] = packed(feature_plot(value), "<f4")
        if name in ("B3", "B4", "B3_geometry", "B4_geometry"):
            coordinate = xyz[use].copy()
            coordinate[:, 0] *= -1
            virtual = coordinate.copy()
            virtual[:, :value.shape[1]] = value[use]
            votes[label] = {"origin": coordinate.tolist(), "virtual": virtual.tolist(), "group": member[use].tolist()}
        pred = fields(part, level, side)
        d, _, _ = diagnostics(ix, pred, member, index_info)
        components = compare_fixed(ix, pred, index_info)[3]
        grade[label] = {"joint": d["lumbar"], "denominator": d["lumbar_den"], "part": d["part"],
                        "side": d["side"], "level": d["level"], "jointOracle": d["partition_oracle"],
                        "error": packed(overlay({**given, f"{label}_matched_components": components}, label), "u1")}
    # Every method retains its own measured labels. Evaluator ownership is loaded by Replay on demand.
    j = {**base["jointIdentity"], "sideRecovery": None}
    public = {**base, "variant": VARIANT, "methods": methods, "representations": representations,
              "defaultMethod": "V37-Parts", "jointIdentity": j,
              "representationAudit": {**base["representationAudit"], "arms": arms,
                                      "features": features, "confidence": confidence}, "v37Votes": votes}
    evaluator = {"id": case, "variant": VARIANT, "owner": packed(index_info["E3_reference_level"], "u1"),
                 "jointIdentity": grade}
    a, e = folder / f"{VARIANT}.js", folder / f"{VARIANT}-evaluation.js"
    js(a, "SONO_CASE", json_value(public))
    js(e, "SONO_EVALUATION", json_value(evaluator))
    return {"actor": file_sha256(a), "evaluator": file_sha256(e), "prediction": stamp["prediction"]}


def viewer(root, out):
    previous = out.parent / "sonogym-v35" / "review" / "viewer"
    dest = out / "review" / "viewer"
    dest.mkdir(parents=True, exist_ok=True)
    for p in previous.iterdir():
        if p.is_dir():
            if not (dest / p.name).exists():
                copytree(p, dest / p.name, copy_function=link_or_copy)
        else:
            copy2(p, dest / p.name)
    cfg = read_js(previous / "configurations.js", "SONO_CONFIGS")
    cfg["labels"][VARIANT] = "V37 · Vertebral hierarchy pilot"
    cfg["methods"].update({f"V37-{name}": [label, "V37"] for name, label in LABELS.items()})
    pilot = out / "pilot"
    lock = sealed(pilot / "selection_lock.json")
    seals = sealed(pilot / "predictions_replay_lock.json")
    manifest = {}
    for sid in lock["split"]["held"]:
        manifest[sid] = export_case(dest / "cases" / sid, sid, root, pilot, seals[sid])
        cfg["routes"][sid][VARIANT] = VARIANT
        cfg["cases"][sid].append(VARIANT)
    js(dest / "configurations.js", "SONO_CONFIGS", cfg)
    hook = '<select id="method"></select>'
    html = (previous / "index.html").read_text()
    if hook not in html:
        raise RuntimeError("Replay method selector is unavailable")
    html = html.replace(hook, hook + '<button type="button" id="v37-vote-open" hidden>Center-vote vectors</button>', 1)
    html = html.replace("</body>", (UI / "v37-votes.html").read_text() + "</body>", 1)
    (dest / "index.html").write_text(html)
    copy2(UI / "v37-votes.js", dest / "v37-votes.js")
    text = ("# V37 offline review\n\nOpen **viewer/index.html#s0015** and choose **V37 · Vertebral hierarchy pilot**. "
            "Use the representation inspector to color measured vertices by group or anatomical part. "
            "Select B2 to see the embedding projection. Choose a voting method to open its vector view. "
            "Line endpoints in the vector view are virtual votes. The Replay reference toggle loads the fixed-domain evaluator separately. "
            "The V34 repair route shows the retained incumbent.\n")
    (out / "review" / "START_HERE.md").write_text(text)
    (dest / "START_HERE.md").write_text(text)
    receipt(out / "review" / "manifest.json", {"cases": manifest, "configuration": file_sha256(dest / "configurations.js")})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("action", choices=("viewer", "package"))
    a = p.parse_args()
    if a.action == "viewer":
        viewer(a.root, a.out)
    else:
        package(a.out, RELEASE, SPEC, "PHASE1_MODEL_B_V37*", extra=("audit", "pilot", "logs"))


if __name__ == "__main__":
    main()
