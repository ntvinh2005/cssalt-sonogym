"""Verify and package measured review pages, checkpoints and the frozen evidence."""

import json
import re
import sys
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def digest(path):
    stamp = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            stamp.update(block)
    return stamp.hexdigest()


def sealed(path):
    stamp, name = path.with_suffix(".sha256").read_text().split()
    if name != path.name or digest(path) != stamp:
        raise ValueError(f"Invalid receipt {path}")
    return json.loads(path.read_text())


def package(out):
    files = {}

    def add(path):
        files[str(path.relative_to(out))] = path

    def receipt(path):
        add(path)
        add(path.with_suffix(".sha256"))
        return sealed(path)

    roles=receipt(out/"roles.json")
    selection=receipt(out/"selection.json")
    lock=receipt(out/"retrospective_predictions.json")
    if lock["selection_sha256"]!=digest(out/"selection.json"):
        raise ValueError("Retrospective prediction receipt precedes selection")
    for name in ("D16-Hard","Graph-Hard","calibration","calibration_oracles","retrospective","target_examples",
                 "target_resource_constraint","acquisition_inventory","archived_fitting_oracles","target_panel_review"):
        path=out/f"{name}.json"
        if path.is_file():
            receipt(path)
    for folder in sorted((out/"joint").iterdir()):
        model=folder/"checkpoints/J1/checkpoint.pt"
        if model.is_file():
            head=receipt(model.with_name("training.json"))
            assert digest(model)==head["checkpoint_sha256"]
            add(model)
            receipt(folder/"split.json")
            receipt(folder/"training_inputs.json")
        manifest=folder/"prediction.json"
        if manifest.is_file():
            fold=receipt(manifest)
            if set(fold["fit"])&set(fold["excluded"]):
                raise ValueError("An excluded case entered upstream training")
            for sid,value in fold["predictions"].items():
                p=folder/"predictions"/f"{sid}.npz"
                assert digest(p)==value["prediction_sha256"]
                add(p)
    for path in (out/"heads").glob("*.json"):
        card=receipt(path)
        head=path.with_suffix(".npz")
        assert digest(head)==card["checkpoint_sha256"]
        add(head)
    for folder in sorted((out/"graph_data").iterdir()):
        if not (folder/"manifest.json").exists():
            continue
        ledger=receipt(folder/"manifest.json")
        for sid,v in ledger["cases"].items():
            p=folder/f"{sid}.json"
            assert digest(p)==v["audit_sha256"]
            receipt(p)
    for role,stamps in (("calibration",selection["calibration_actor"]),("retrospective",lock["actors"])):
        for sid, arms in stamps.items():
            dest=out/"eval"/role/sid
            for arm, value in arms.items():
                assert digest(dest/f"{arm}.npz")==value
            for key in ("operations","proposals"):
                receipt(dest/f"{key}.json")
    for p in (out/"target/cases").glob("*/target_plan.json"):
        receipt(p)
        receipt(p.with_name("raster.json"))
        for name in ("capture","reconstruction","actor_release"):
            path=p.with_name(name+".json")
            if path.exists():
                receipt(path)
    for directory in ("studies","quality"):
        for p in (out/"target/privileged/fitting"/directory).glob("*.json"):
            receipt(p)
    if (out/"target_panel_review.json").is_file():
        panels=sealed(out/"target_panel_review.json")
        for sid,row in panels["cases"].items():
            path=out/"target/privileged/fitting/quality"/f"{sid}.json"
            assert digest(path)==row["quality_manifest_sha256"]
            panel=path.with_suffix(".png")
            assert digest(panel)==row["panel_sha256"]
            add(panel)
    extension=out/"extension_receipt.json"
    if extension.is_file():
        supplement=receipt(extension)
        for name,row in supplement["files"].items():
            path=Path(row["path"])
            assert digest(path)==row["sha256"]
            files["extension/"+name]=path
    review=receipt(out/"review/review_manifest.json")
    primary=set(roles["roles"]["calibration"]+roles["roles"]["retrospective"])
    assert primary.issubset(review["sessions"])
    browser_roles=set()
    regex=re.compile(r'<script id="dataset" type="application/json">(.*?)</script>',re.S)
    for sid,row in review["sessions"].items():
        root=out/"review"/sid
        assert row["exact_index_exports_verified"] and len(row["numerical_sha256"])==3*len(row["arms"])
        for name,stamp in row["numerical_sha256"].items():
            assert digest(root/name)==stamp
        for name,stamp in row["viewer_sha256"].items():
            path=root/name
            assert digest(path)==stamp
            if name.startswith("comparison"):
                continue
            v=json.loads(regex.search(path.read_text())[1])[sid]["v7"]
            assert set(v["views"])==set(row["arms"])
            if name.endswith("_actor.html"):
                assert "offline" not in v and all("offline" not in q for q in v["views"].values())
            else:
                assert "identity" in v["offline"] and all("offline" in q for q in v["views"].values())
        if (root/"viewer_test.json").is_file():
            chromium=json.loads((root/"viewer_test.json").read_text())
            assert chromium["native_browser_webgl"] and chromium["loaded_through_index"] and chromium["side_by_side_loaded"]
            assert chromium["actor"]["glError"]==0 and chromium["evaluator"]
            assert all(row["viewer_sha256"][k]==v for k,v in chromium["html_sha256"].items())
            browser_roles.add(row["role"])
    assert browser_roles=={q["role"] for q in review["sessions"].values()}
    for scope,name in (("actor","index_actor.html"),("evaluator","index.html")):
        assert digest(out/"review"/name)==review[f"{scope}_index_sha256"]
    for p in (out/"review").rglob("*"):
        if p.is_file():
            add(p)
    for glob in ("*.log","*.tsv","regression.txt","slurm_accounting.psv"):
        for p in out.glob(glob):
            add(p)
    for name in ("test_stage1_landmark_v12.py","test_stage1_landmark_v112.py","stage1_model_b_v7_browser.mjs"):
        files["tests/"+name]=Path("tests")/name
    files["REPORT.md"]=Path("docs/research/PHASE1_MODEL_B_V12_REPORT.md")
    config=Path(__file__).resolve().parent
    for name in ("protocol.json","REPRODUCE.md","package_review.py"):
        files[name]=config/name
    hashes={name:digest(path) for name,path in files.items()}
    target=out/"MODEL_B_V12_REVIEW.zip"
    with ZipFile(target,"w",ZIP_DEFLATED,compresslevel=3) as z:
        for name,path in sorted(files.items()):
            z.write(path,name)
        z.writestr("SHA256SUMS","".join(f"{h}  {n}\n" for n,h in sorted(hashes.items())))
    with ZipFile(target) as z:
        assert z.testzip() is None
        for name,h in hashes.items():
            value=sha256()
            with z.open(name) as stream:
                for block in iter(lambda:stream.read(4 << 20),b""):
                    value.update(block)
            assert h==value.hexdigest()
    stamp=digest(target)
    target.with_suffix(".zip.sha256").write_text(f"{stamp}  {target.name}\n")
    outcome={"archive":str(target),"bytes":target.stat().st_size,"sha256":stamp,"selected":selection["selected"],
             "used_target_views":selection["target_views_used"],"viewer_anatomies":len(review["sessions"]),
             "vertices":sum(v["vertices"] for v in review["sessions"].values()),
             "browser_roles":sorted(browser_roles),"clinical_validation":"NOT_ESTABLISHED"}
    (config/"outcome.json").write_text(json.dumps(outcome,indent=2)+"\n")
    print(json.dumps(outcome,indent=2))


if __name__=="__main__":
    package(Path(sys.argv[1]))
