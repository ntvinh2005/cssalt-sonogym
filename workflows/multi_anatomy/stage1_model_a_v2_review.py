"""Export matched-domain results and extend the archived viewer's data loader."""

import csv
import json
from collections import Counter
from pathlib import Path
from shutil import copytree
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v131_evaluate import paired_interval
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_a_v2_data import BASE, SPEC
from .stage1_multilane_clouds import read_cloud


RECONSTRUCTIONS = ("MA0", "MA1", "MA2", "MA3", "MA4")
PIPELINES = ("E0", "E1", "E2")


def table(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, columns)
        writer.writeheader()
        writer.writerows(rows)


def aggregates(cases, cfg):
    for cohort in ("D28", "calibration", "retrospective"):
        cohort_rows = [row for row in cases.values() if row["cohort"].lower() == cohort.lower()]
        for arm in PIPELINES:
            rows = [row["e2e"][arm] for row in cohort_rows]
            fixed = dict(sum((Counter(row["fixed"]) for row in rows), Counter()))
            number = dict(sum((Counter({k: row["native"]["numbering"][k]
                                       for k in ("qualified", "correct", "assigned")}) for row in rows), Counter()))
            result = {"cohort": cohort, "arm": arm, "anatomies": len(rows), **number, **fixed}
            result.update({key: sum(row["native"][key] for row in rows) for key in ("perfect", "candidate")})
            result.update({key: sum(row["native"]["structures"][key] for row in rows)
                           for key in ("eligible_instances", "numbered_50", "numbered_75")})
            result["newly_catastrophic_lumbar_fixed"] = sum(
                r["e2e"]["E0"]["fixed"]["lumbar_correct"] * 5 >= r["e2e"]["E0"]["fixed"]["lumbar_support"]
                and r["e2e"][arm]["fixed"]["lumbar_correct"] * 5 < r["e2e"][arm]["fixed"]["lumbar_support"]
                for r in cohort_rows
            )
            result["assigned_accuracy"] = number["correct"]/max(1, number["assigned"])
            result["assignment_coverage"] = number["assigned"]/number["qualified"]
            rate = [r["native"]["numbering"]["correct"]/max(1,r["native"]["numbering"]["qualified"]) for r in rows]
            result["anatomy_macro_accuracy"] = float(np.mean(rate))
            result["anatomy_median_accuracy"] = float(np.median(rate))
            result["worst_anatomy_accuracy"] = min(rate)
            result["qualified_relations"] = sum(r["relations"]["qualified"] for r in rows)
            result["correct_relations"] = sum(r["relations"]["correct"] for r in rows)
            result["newly_catastrophic_fixed"] = sum(
                r["e2e"]["E0"]["fixed"]["full_identity"] * 5 >= r["e2e"]["E0"]["fixed"]["support"]
                and r["e2e"][arm]["fixed"]["full_identity"] * 5 < r["e2e"][arm]["fixed"]["support"]
                for r in cohort_rows
            )
            for key in ("accuracy", "official_fixed_correct"):
                if key == "accuracy":
                    result[key] = number["correct"] / number["qualified"]
                elif arm != "E0":
                    result[key] = sum(row[key] for row in rows)
            results = {str(i): row["fixed"] for i, row in enumerate(rows)}
            baseline = {str(i): row["e2e"]["E0"]["fixed"] for i, row in enumerate(cohort_rows)}
            ci = paired_interval(results, baseline, "full_identity", "support",
                                 draws=cfg["bootstrap_replicates"], seed=cfg["bootstrap_seed"])
            yield {**result, **ci}


def export_tables(out, review, dataset):
    cases = {sid: sealed(out/"evaluation"/f"{sid}.json") for sid in dataset["cases"]}
    e2e, reconstruction = [], []
    with Path("docs/research/PHASE1_MODEL_B_V16_4_PER_ANATOMY.csv").open() as file:
        archived = {r["anatomy"]:r for r in csv.DictReader(file) if r["arm"]=="V164-P2"}
    for sid, record in cases.items():
        reference_path = out/"evaluation"/f"{sid}.npz"
        check(reference_path,record["reference_sha256"])
        data = npz(reference_path)
        lumbar = data["part"] < 3
        base = data["E0_fixed_correct"]
        np.testing.assert_equal(record["archived_E0"]["correct"],int(archived[sid]["correct"]))
        for arm, row in record["e2e"].items():
            shared = (data["E0_fixed_index"]>=0) & (data[f"{arm}_fixed_index"]>=0)
            correct = data[f"{arm}_fixed_correct"]
            row["fixed"].update(lumbar_support=int(lumbar.sum()), lumbar_correct=int((lumbar&correct).sum()),
                                lumbar_shared_gained=int((lumbar&shared&correct&~base).sum()),
                                lumbar_shared_damaged=int((lumbar&shared&base&~correct).sum()))
            actor = sealed(out/"pipeline"/arm/sid/"actor.json")
            starts = [component for graph in actor["graph_arms"].values()
                      for option in graph["absolute_candidates"][:1] for component in option]
            graph_info = {"graph_components":len(starts),
                          "components_with_anchor_options":sum(any(x["passed"] for x in c["translations"]) for c in starts),
                          "graph_candidates":sum(len(graph["pool"]) for graph in actor["graph_arms"].values())}
            e2e.append({"anatomy":sid, "cohort":record["cohort"], "arm":arm,
                        "detector":row["reconstruction"], **row["fixed"], **row["native"]["numbering"], **graph_info,
                        **row["native"]["structures"],
                        **{k:row["native"][k] for k in ("candidate", "perfect", "fragmented", "merged",
                                                        "cluster_center_error_mm", "part_level_side", "shift")},
                        "qualified_relations":row["relations"]["qualified"],
                        "correct_relations":row["relations"]["correct"],
                        "archived_P2_correct":record["archived_E0"]["correct"],
                        "archived_P2_qualified":archived[sid]["qualified"],
                        "original_R2_G0_correct":int(archived[sid]["correct"])-int(archived[sid]["R2_gained"])+int(archived[sid]["R2_damaged"]),
                        "official_native_correct":row.get("official_native", {}).get("correct"),
                        "official_native_qualified":row.get("official_native", {}).get("qualified")})
        for arm, row in record["reconstruction"].items():
            measures = row["2d"]
            geometry = row["3d"]
            reconstruction.append({"anatomy":sid, "cohort":record["cohort"], "arm":arm,
                                   **measures["emitted"], **measures["loss"], "ignore_rate":measures["ignore_rate"],
                                   "none_specificity":measures["operating"]["none_specificity"],
                                   **{f"{domain}_{metric}":value for domain in ("echo", "first_hit", "full")
                                      for metric,value in geometry[domain].items()},
                                   **{k:geometry[k] for k in ("points", "outliers_5", "point_distance_median_mm")}})
    table(review/"end_to_end_per_anatomy.csv", e2e)
    table(review/"end_to_end_by_cohort.csv", list(aggregates(cases, read_json(SPEC))))
    table(review/"reconstruction_per_anatomy.csv", reconstruction)
    rows = []
    for cohort in ("D28", "calibration", "retrospective"):
        for arm in RECONSTRUCTIONS:
            v = [r for r in reconstruction if r["cohort"].lower() == cohort.lower() and r["arm"] == arm]
            keys = ("verified_echo", "accepted_known", "matched", "echo_count", "echo_within_2", "first_hit_count",
                    "first_hit_within_2", "full_count", "full_within_2", "outliers_5", "points")
            sums = {key:sum(r[key] for r in v) for key in keys}
            rows.append({"cohort":cohort, "arm":arm, **sums,
                         "pooled_f1":2*sums["matched"]/(sums["verified_echo"]+sums["accepted_known"]),
                         "anatomy_macro_f1":float(np.mean([r["f1"] for r in v])),
                         "anatomy_macro_echo_2mm":float(np.mean([r["echo_within_2"]/r["echo_count"] for r in v])),
                         "anatomy_median_of_depth_medians_mm":float(np.median([r["depth_median"] for r in v]))})
    table(review/"reconstruction_by_cohort.csv", rows)
    return cases


def javascript(path, name, data):
    path.write_text("window."+name+"="+json.dumps(data, separators=(",", ":"), allow_nan=False)+";\n")


def payload(case, prediction, raw, evaluator):
    membership = prediction["membership"]
    xyz = prediction["xyz_mm"]
    edges = case["edges"]
    degree = Counter(x for edge in edges for x in edge)
    labels = {n["id"]:n for n in case["numbering"]["clusters"]}
    base = maps(prediction, case["baseline_numbering"])[0]
    results = {key:maps(prediction, value["numbering"])[0].tolist()
               for key,value in case["graph_arms"].items()}
    results.update({"P2":prediction["level"].tolist(), "A1":base.tolist(), "R2":prediction["R2_level"].tolist()})
    clusters = []
    membership_ids = np.unique(membership[membership >= 0])
    for i in membership_ids:
        select = membership == i
        item = labels[i]
        clusters.append({"id":int(i), "part":int(prediction["semantic"][select][0]),
                         "level":int(item["level"] or 0), "side":item.get("side"),
                         "point_count":int(select.sum()), "world":np.median(xyz[select], axis=0).tolist(),
                         "degree":[None,None,degree[i]]})
    if not all(i in labels and j in labels for i,j in edges):
        raise ValueError("Review graph references an unavailable cluster")
    full_level, part = evaluator["reference_level"], evaluator["reference_part"]
    known = (full_level > 0) & (part >= 0) & (part < 3)
    correct = (prediction["level"]==full_level) & (prediction["semantic"]==part)
    # Display only the recorded detections, at uniform stride for interactive rendering.
    raw_stride = max(1, int(np.ceil(len(raw)/45000)))
    anchor = sorted({int(i) for row in case["anchors"] if row["valid"] for i in row["vertices"]})
    array = {"id":case["anatomy"], "dataset":case["reconstruction"], "cohort":case["cohort"],
             "xyz":xyz.ravel().tolist(), "raw":raw[::raw_stride].ravel().tolist(), "raw_stride":raw_stride,
             "vertex":prediction["vertex_index"].tolist(), "membership":membership.tolist(),
             "semantic":prediction["semantic"].tolist(), "level":prediction["level"].tolist(),
             "center":np.median(xyz,axis=0).tolist(), "span":float(np.ptp(xyz,axis=0).max()),
             "edges":{"E0":[], "E1":[], "E2":edges}, "clusters":clusters, "anchor":anchor, "levels":results}
    reference = {"id":case["anatomy"], "dataset":case["reconstruction"], "clusters":{},
                 "agreement":np.where(known,correct,-1).tolist(),
                 "truth":np.where(known,full_level*4+part,-1).tolist(),
                 "maps":{"reference":np.where(known,full_level,0).tolist()}}
    return array, reference


def update_loader(viewer):
    page = viewer/"index.html"
    page.write_text(page.read_text().replace('<label>Case', '''<label>Reconstruction <select id="dataset">
    <option value="E0">Archived Model A</option><option value="E1">Selected Model A V2</option>
    <option value="E2">Model A V2 with multi-view fusion</option></select></label><label>Case'''))
    script = viewer/"viewer.js"
    source = script.read_text()
    source = source.replace("function loadFile", """const folder = () => $("dataset").value === "E0" ? "cases" : $("dataset").value+"/cases";
const historicalPanels = window.SONO_GRAPH;
const baselineColors = $("colors").innerHTML;
const baselineOracle = $("oracle").innerHTML;
const baselineGraphs = $("graph").innerHTML;

function loadFile""")
    source = source.replace("`cases/${id}", "`${folder()}/${id}")
    source = source.replace('    actor = data;', '''    actor = data;
    const archived = $("dataset").value === "E0";
    window.SONO_GRAPH = archived ? historicalPanels : undefined;
    for (const id of ["v162-map","v163-map","v164-map","v162-oracle","v163-oracle","v164-evaluator"]) {
      if ($(id)) $(id).closest("fieldset").hidden = !archived;
    }
    $("colors").innerHTML = baselineColors;
    $("oracle").innerHTML = baselineOracle;
    $("graph").innerHTML = baselineGraphs;
    if (!archived) {
      for (const [id,label] of Object.entries({"P2":"Final P2 numbering","A1":"A1 numbering",
             "V163-H2":"H2 numbering","V163-H3":"H3 numbering","R2":"Official R2/G0 numbering"})) {
        if (data.levels[id] && id !== "A1") $("colors").append(new Option(label,id));
      }
      $("colors").append(new Option("Raw Model A detections","raw-a"),new Option("Sacrum evidence","anchor"));
      $("colors").value = "P2";
      $("oracle").replaceChildren(new Option("Off",""),new Option("Numbering agreement","correctness"),
                                  new Option("Measured reference levels","reference"));
      $("graph").replaceChildren(new Option("Off",""),new Option("E2","E2"));
    }''')
    # The archive's extensions are installed by later deferred scripts.
    source = source.replace("const historicalPanels = window.SONO_GRAPH;", "let historicalPanels;")
    source = source.replace('    window.SONO_GRAPH = archived', '    historicalPanels ||= window.SONO_GRAPH;\n    window.SONO_GRAPH = archived')
    source = source.replace('  const id = actor.id;', '  const id = actor.id, request = ticket;')
    source = source.replace('if (!$("open-evaluator").checked || actor.id', 'if (request !== ticket || !$("open-evaluator").checked || actor.id')
    source = source.replace('if (ref && $("full").checked)', 'if (ref?.full && $("full").checked)')
    source = source.replace('if (ref && $("visible").checked)', 'if (ref?.visible && $("visible").checked)')
    source = source.replace('  if ($("cloud-on").checked) dots(actor.xyz, i => {', '''  const support = new Set(actor.anchor || []);
  if ($("cloud-on").checked && mode === "raw-a") dots(actor.raw, () => "#8db7c5", 1.3);
  if ($("cloud-on").checked && mode !== "raw-a") dots(actor.xyz, i => {''')
    source = source.replace('    if (mode === "A1")', '''    if (actor.levels?.[mode]) return palette[actor.levels[mode][i]];
    if (mode === "anchor") return support.has(i) ? "#ffca69" : "#374a55";
    if (mode === "A1")''')
    source = source.replace('["A1 level", row.level', '["Displayed level", row.level')
    source = source.replace('$(\'case\').addEventListener', '$("dataset").addEventListener("change", () => selectCase($("case").value));\n$(\'case\').addEventListener')
    script.write_text(source)


def export_viewer(root, out, review, cases):
    viewer = review/"viewer"
    copytree(root/BASE/"review"/"viewer",viewer,dirs_exist_ok=True)
    update_loader(viewer)
    for sid,record in cases.items():
        p=out/"evaluation"/f"{sid}.npz"
        check(p,record["reference_sha256"])
        evaluator=npz(p)
        archived_path=viewer/"cases"/f"{sid}-evaluator.js"
        archive_text=archived_path.read_text()
        archive=json.loads(archive_text[archive_text.index("=")+1:].strip().rstrip(";"))
        for arm in ("E1","E2"):
            dir_=out/"pipeline"/arm/sid
            data=sealed(dir_/"actor.json")
            check(dir_/"prediction.npz",data["sha256"])
            prediction=npz(dir_/"prediction.npz")
            np.testing.assert_array_equal(prediction["vertex_index"],evaluator[f"{arm}_vertex_index"])
            raw=read_cloud(Path(data["reconstruction_dir"])/"A_raw.npz")["xyz_mm"]
            actor,evaluation=payload(data,prediction,raw,
                                     {k:evaluator[f"{arm}_{k}"] for k in ("reference_level","reference_part")})
            # Registered physical surfaces are anatomy-level, independent of measured vertex order.
            evaluation.update(full=archive["full"],visible=archive["visible"])
            files=viewer/arm/"cases"
            files.mkdir(parents=True,exist_ok=True)
            javascript(files/f"{sid}-actor.js","SONO_ACTOR",actor)
            javascript(files/f"{sid}-evaluator.js","SONO_EVALUATOR",evaluation)


def run(root, out):
    dataset=sealed(out/"dataset.json")
    review=out/"review"
    review.mkdir(exist_ok=True)
    cases=export_tables(out,review,dataset)
    export_viewer(root,out,review,cases)


def package(out):
    """Package the measured payloads and receipts without embedding training images."""
    repo=Path.cwd()
    report=repo/"docs"/"research"/"PHASE1_MODEL_A_V2_REPORT.md"
    index={}
    review=out/"review"
    for directory in ("review","evaluation","fits","pipeline"):
        for path in (out/directory).rglob("*"):
            if path.is_file():
                index[str(path.relative_to(out))]=path
    for sid,row in sealed(out/"dataset.json")["cases"].items():
        for name in ("seal.json","seal.sha256"):
            index[f"supervision/{sid}/{name}"]=out/"supervision"/sid/name
        for arm in PIPELINES:
            actor=sealed(out/"pipeline"/arm/sid/"actor.json")
            raw=Path(actor["reconstruction_dir"])
            for name in ("A_raw.npz","A_fused.npz","actor.json","actor.sha256"):
                index[f"clouds/{arm}/{sid}/{name}"]=raw/name
    for path in out.glob("*"):
        if path.is_file() and path.suffix in {".log",".psv",".json",".sha256"} and not path.name.startswith("MODEL_A_V2"):
            index[path.name]=path
    for path in (report,SPEC,Path("tests/test_stage1_model_a_v2.py")):
        index[str(path.relative_to(repo) if path.is_absolute() else path)]=path
    for path in Path("workflows/multi_anatomy").glob("stage1_model_a_v2*.py"):
        index[str(path)]=path
    for path in Path("hpg/jobs").glob("stage1_model_a_v2*.sbatch"):
        index[str(path)]=path
    index["START_HERE.md"]=review/"START_HERE.md"
    manifest="".join(f"{file_sha256(path)}  {name}\n" for name,path in sorted(index.items()))
    archive=out/"MODEL_A_V2_END_TO_END_REVIEW.zip"
    temporary=archive.with_suffix(".writing")
    with ZipFile(temporary,"w",compression=ZIP_DEFLATED,compresslevel=3) as file:
        for name,path in sorted(index.items()):
            file.write(path,name,compress_type=ZIP_STORED if path.suffix in {".npz",".png",".pt"} else None)
        file.writestr("SHA256SUMS",manifest)
    with ZipFile(temporary) as file:
        if file.testzip() is not None or len(file.namelist())!=len(index)+1:
            raise ValueError("Review ZIP integrity check failed")
    temporary.replace(archive)
    digest=file_sha256(archive)
    archive.with_suffix(".zip.sha256").write_text(f"{digest}  {archive.name}\n")
    print(digest, archive, flush=True)


if __name__=="__main__":
    import sys
    if sys.argv[1]=="package":
        package(Path(sys.argv[2]))
    else:
        run(*(Path(a) for a in sys.argv[1:]))
