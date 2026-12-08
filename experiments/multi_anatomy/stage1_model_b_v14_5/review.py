"""Export measured replay maps using the existing viewer and stable raw return identities."""

import argparse
import base64
import html
import json
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256
from experiments.multi_anatomy.stage1_model_b_v14_3_v14_4.replay_review import layer
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v92_evaluate import npz
from workflows.multi_anatomy.stage1_landmark_v145 import CASES, PILOT
from workflows.multi_anatomy.stage1_multilane_review import cameras


def publish(out):
    template = Path("workflows/multi_anatomy/stage1_multilane_viewer.html").read_text().replace(
        "Float32Array.from(decode(l.xyz,Int16Array),v=>v/10)",
        "Float32Array.from(decode(l.xyz,Float32Array),(v,i)=>v-l.origin[i%3])").replace(
        "Rendering uses quantized points; inspect the PLY files for the original coordinates.",
        "The archived NPZ files preserve the original measured coordinates and raw observation IDs.").replace(
        "Anatomy · evaluator only", "Vertebral level")
    review = out/"review"
    review.mkdir(exist_ok=True)
    manifest = {}
    archived = {s for ids in PILOT.values() for s in ids}
    for sid in (s for ids in CASES.values() for s in ids):
        folder = out/"cases"/sid
        freeze = sealed(folder/"actor/freeze.json")
        evaluated = sealed(folder/"evaluation.json")
        check(folder/"actor/freeze.json", evaluated["actor_freeze_sha256"])
        modes = {"actor": {}, "evaluator": {}}
        pairs = (("D0", "D2"), ("D0", "D3")) if sid in archived else ()
        if "lane_removed" in evaluated["scores"]:
            pairs += (("D3", "lane_removed"),)
        if sid == "s1123":
            pairs += (("lane_removed", "lane_half"), ("segment_removed", "segment_half"))
        for before, after in pairs:
            key = f"{before}_to_{after}"
            transition = folder/"actor"/f"{key}.npz"
            check(transition, freeze["transitions"][key]["correspondence_sha256"])
            match = npz(transition)
            arrays, cuts = [], []
            for arm in (before,after):
                card_path = folder/"actor"/f"{arm}.json"
                check(card_path, freeze["snapshot_hashes"][arm])
                stamp = sealed(card_path)
                path = folder/"actor"/f"{arm}.npz"
                check(path, stamp["sha256"])
                data = npz(path)
                arrays.append(data)
                path = folder/"evaluator"/f"{arm}.npz"
                check(path, evaluated["scores"][arm]["reference_arrays_sha256"])
                cuts.append(npz(path))
            origin = arrays[0]["xyz_mm"].mean(0).tolist()
            a, b = match["before_vertex"], match["after_vertex"]
            changed = match["before_level"] != match["after_level"]
            for i, data in enumerate(arrays):
                key_vertex = a if i == 0 else b
                assert np.array_equal(data["archive_voxel"][key_vertex],
                                      arrays[0]["archive_voxel"][a])
            layers = {
                "A_fused": layer(arrays[0]["xyz_mm"],origin,f"{before} numbered map",[.41,.65,1.],arrays[0]["level"]),
                "after": layer(arrays[1]["xyz_mm"],origin,f"{after} numbered map",[.30,.82,.64],arrays[1]["level"]),
            }
            for side, arr, index, color in (
                    ("before", arrays[0], a, [1.,.49,.14]), ("after", arrays[1], b, [.95,.38,.55])):
                moved = np.unique(index[changed])
                layers[f"{side}_changed"] = layer(arr["xyz_mm"][moved],origin,
                    f"Changed level on shared returns, {side}",color,arr["level"][moved],size=4)
            extras = {}
            for i, name in enumerate((before,after)):
                ref = cuts[i]["reference_level"]
                valid = ref>0
                extras[f"{name}_reference"] = layer(arrays[i]["xyz_mm"][valid],origin,
                                                   f"{name} evaluator level",[.70,.70,.72],ref[valid])
            for name, decoded in layers.items():
                xyz = np.frombuffer(base64.b64decode(decoded["xyz"]),dtype="<f4").reshape(-1,3)
                expect = arrays[0]["xyz_mm"] if name=="A_fused" else arrays[1]["xyz_mm"] if name=="after" else (
                    arrays[0]["xyz_mm"][np.unique(a[changed])] if name=="before_changed" else
                    arrays[1]["xyz_mm"][np.unique(b[changed])])
                np.testing.assert_array_equal(xyz,expect)
            camera = {k: v.tolist() for k,v in cameras(np.array([[0,0,-1],[1,0,0],[0,-1,0]])).items()}
            title = f"{sid} {before} to {after}"
            for mode, payload in modes.items():
                payload[title] = {"layers": {**layers, **(extras if mode=="evaluator" else {})}, "cameras":camera}
        manifest[sid] = {}
        for mode,data in modes.items():
            path = review/f"{sid}_{mode}.html"
            note = ("Select a comparison and switch layers to compare the original measured maps. "
                    "The changed-level layers use only observations present in both reconstructions. "
                    "The actor correspondence NPZ files contain the original raw IDs and vertex indices.")
            page = template.replace("<title>",f"<title>{sid} {mode} · ",1).replace("</body>",
                    f"<p>{html.escape(note)}</p></body>")
            path.write_text(page.replace("__DATA__",json.dumps(data,separators=(",",":"))))
            manifest[sid][mode] = file_sha256(path)
    for mode in ("actor","evaluator"):
        links = "".join(f'<li><a href="{s}_{mode}.html">{s}</a></li>' for s in manifest)
        (review/f"index_{mode}.html").write_text(
            f'<!doctype html><meta charset="utf-8"><title>V14.5 {mode}</title>'
            f'<h1>V14.5 {mode} measured map comparisons</h1><ul>{links}</ul>')
    receipt(review/"manifest.json",manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    publish(parser.parse_args().out)
