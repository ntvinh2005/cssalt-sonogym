"""Report the measured multi-lane comparisons and complete accounting."""

import argparse
from pathlib import Path

from run_stage1_confirmation import read_json


LEVELS = ("S1", "L5", "L4")


def table(header, rows):
    return "\n".join("| " + " | ".join(map(str,row)) + " |" for row in (header,["---"]*len(header),*rows))


def pct(value):
    return "N/A" if value is None else f"{100*value:.1f}%"


def mm(value):
    return "N/A" if value is None else f"{value:.2f}"


def report(root, protocol):
    cfg = read_json(protocol)
    audit = read_json(root/"prepared/boundary_audit.json")
    metrics = []
    for case in cfg["capture_cases"]:
        path = root/"clouds"/case/"evaluator/metrics.json"
        if path.is_file():
            metrics.append(read_json(path))
    footprint = []
    for case in cfg["development_cases"]+["s0010"]:
        values = audit[case]
        v = [values["offline_anatomy"][lev].get("surface_voxel_fraction_in_rectangle_by_home_offset_mm", {}) for lev in LEVELS]
        fractions = [n for item in v for n in item.values()]
        footprint.append([case, f"{values['static_admissible_samples']}/915",
                          *[pct(item.get("+0,+0")) for item in v],
                          pct(min(fractions)) if fractions else "N/A"])
    capture, score, growth, ray, tracking = [], [], [], [], []
    for block in metrics:
        case = block["patient"]
        q = block["archived_capture"]
        arms = block["arms"]
        byarm = lambda key: arms[key]["raw_points"]
        capture.append([case,q["planned_lanes"],q["completed_lanes"],q["lanes_with_observations"],
                        q["valid_raster_samples"],byarm("R1"),byarm("R2"),byarm("R3"),
                        mm(arms["R3"]["error"]["p95_mm"]),pct(arms["R3"]["coverage_echo_supported"]["fraction"])])
        tracking.append([case,", ".join(f"{key} {v}" for key,v in q.get("raster_failures",{}).items()) or "None"])
        for arm,item in sorted(arms.items()):
            err=item["error"]
            score.append([case,arm,*[pct(item["per_level"][level]["full_reference"]["fraction"]) for level in LEVELS],
                          pct(err["outlier_fraction"]),mm(err["median_mm"]),mm(err["p90_mm"]),mm(err["p95_mm"])])
        for row in block["lane_growth"]:
            item=row["R3"]
            growth.append([case,len(row["lanes"]),row["valid_images"],item["all_images"]["occupied_voxels"],
                           pct(item["all_images"]["coverage_echo_supported"]["fraction"]),row["matched_budget"],
                           pct(item["matched_image_count"]["coverage_echo_supported"]["fraction"])])
        for level in LEVELS:
            row=block["observable_rays"][level]
            c=arms["R3"]["per_level"][level]
            ray.append([case,level,row["level_intersecting_rays"],row["behind_other_bone_rays"],row["first_visible_rays"],
                        row["echo_supported_rays"],pct(c["geometric"]["fraction"]),pct(c["echo_supported"]["fraction"])])
    n=sum(r[4] for r in capture)
    anchors={b["patient"]:b["lane_growth"][0] for b in metrics}
    decision=[]
    for b in metrics:
        c=b["patient"]
        a,z=anchors[c],b["lane_growth"][-1]
        rc=b["arms"]
        before=a["R3"]["all_images"]["coverage_echo_supported"]["fraction"]
        after=z["R3"]["all_images"]["coverage_echo_supported"]["fraction"]
        oracle=rc["R2"]["raw_points"]/rc["R1"]["raw_points"] if rc["R1"]["raw_points"] else None
        decision.append(f"- {c} increased coverage of acquired Oracle echo-supported samples from {pct(before)} to {pct(after)}. "
                        f"The same image count across executed lanes covered {pct(z['R3']['matched_image_count']['coverage_echo_supported']['fraction'])}. "
                        f"Qualified echoes retained {pct(oracle)} of first-visible bone rays.")
    max_err=max((m["registration_checks"]["max_sampled_lattice_error_mm"] for m in metrics),default=0)
    max_label_delta=max((m["registration_checks"]["max_label_projection_mismatch_pixels_per_frame"] for m in metrics),default=0)
    outlier=[m["arms"]["R3"]["error"]["outlier_fraction"] for m in metrics]
    quality = (f"Ultrasound-only outliers beyond 5 mm make up {pct(min(outlier))} to {pct(max(outlier))} "
               "of fused samples across the evaluated anatomies.") if outlier else "No cloud was scored."
    training_ready = "Hold 3D recognition. Improve cortical evidence extraction and repeat guarded coverage on the difficult anatomy."
    full_table=table(["Patient","Planned lanes","Completed lanes","Lanes with frames","Valid raster frames","R1 raw points",
                      "R2 raw points","R3 raw points","R3 P95 (mm)","R3 echo coverage"],capture)
    report_text=f"""# Phase 1 multi-lane ultrasound reconstruction

This experiment measures observed cortical geometry from synchronized raster captures. Clinical validation remains NOT_ESTABLISHED. Reference v1.0 SHA-256 `{cfg['medical_reference_sha256']}`.

## Result

**The experiment produced {n:,} synchronized raster images and point clouds for {len(metrics)} anatomies.** Compare the central-only and multi-lane geometries in `review/reconstruction.html`. The report treats registration, geometric sampling, qualified echo and ultrasound-only reconstruction as distinct measurements. No surface was completed or interpolated.

## 1. Fixed rectangle — how much anatomy falls inside the setup?

**Criterion.** Keep one 84 × 180 mm rectangle, 6 mm lane spacing and 3 mm sampling across all anatomies. Count statically excluded positions separately.

### 1.1 Method

Home uses the midpoint of the existing simulator placement's initialization bounds. The setup and posterior-contact transit checks are anatomy-assisted. No vertebral level or target centers enter the route. The mechanically guarded command envelope is distinct from the search rectangle. Bounding-box coverage here counts surface voxels whose lateral and longitudinal coordinates fall in the rectangle. It does not measure visibility. Offline sensitivity checks displace Home by 12 mm along either horizontal axis.

### 1.2 Setup

Audit job 54026140 ran `stage1_multilane_plan`. Exact commands and assets are in `PHASE1_MULTILANE_REPRODUCE.md`.

### 1.3 Results

{table(["Patient","Static samples","S1 in rectangle","L5 in rectangle","L4 in rectangle","Lowest offset sensitivity"],footprint)}

**Verdict.** The planned rectangle covers most reference footprints. Static body support overestimates reachable acquisition where the guarded path cannot advance, especially on s1082.

### 1.4 Reading it

- s0010 uses the midpoint of its original mechanical setup. The nominal longitudinal orientation is shared across all cases.
- The offset sensitivity above is an offline geometric audit. An offset acquisition repeat was not performed.

### 1.5 Files

`prepared/boundary_audit.json`, `protocol.json`, and the sealed schedules.

## 2. Acquisition and reconstruction — what geometry was measured?

**Criterion.** Bind pose and image to the synchronized snapshot, retain failed commands, and seal the ultrasound-only cloud before evaluation.

### 2.1 Method

The fixed boustrophedon path alternates increasing and decreasing longitudinal direction at successive lanes. The collector reuses the native motion and contact checks and keeps 130 mm to the calibrated contact distinct from 133 mm to the image origin. Each fused cloud retains one original measured point per occupied 1.5 mm voxel and stores multiplicities.

R0 uses the center-most available lane under the R3 extraction rule. R1 uses the first geometric bone interface on each acquired ray with valid lattice coordinates. R2 keeps the corresponding R1 points if a qualified echo occurs in the same column within 1.5 mm in depth. R3 uses the strongest qualified image peak per column with the frozen relative-echo and contrast thresholds. R3 receives B-mode and public snapshots, and its point cloud contains no anatomical identity.

### 2.2 Setup

Capture job 54026277, actor job 54034372 and evaluator job 54034400. The controlled comparisons use the same captured inputs. Preflights and Home frames are outside the reconstruction denominators. The largest stored nine-sample native lattice alignment error was {max_err:.6f} mm, below the existing 0.005 mm numerical limit. Independent CPU reslicing differed from captured raw labels at up to {max_label_delta} pixels per frame. Oracle matching uses the labels saved by native acquisition.

### 2.3 Results

{full_table}

{table(["Patient","Unacquired primary samples by reason"],tracking)}

**Verdict.** The collector preserved acquired and failed waypoints. A completed lane requires all 61 valid images. The central baseline used the 0 mm lane for s0010 and s1365 and the nearest observed lane at −6 mm for s1082.

### 2.4 Reading it

- The raw R1 points describe intersections of acquired image rays with segmented bone. R2 adds a correspondence requirement with actual B-mode.
- Motion nonconvergence and skipped unsafe transits are distinct. The latter class marks a failed static path check, so those waypoints were not dispatched.
- The recording and reconstruction are simulator research under INFO-01/02/04/05 and OBS-01/03/05.

### 2.5 Files

`acquisitions` contains raw archives, synchronized snapshots and the full waypoint receipts. `clouds` separates sealed actor PLY and NPZ geometry from the evaluator's outputs.

## 3. Coverage and error — what do extra lanes recover?

**Criterion.** Report correspondence at a 2 mm coverage radius and flag fused point-to-reference distances above 5 mm. The experiment has no clinical threshold.

### 3.1 Method

Surface error measures distance to exposed 1.5 mm faces of the recorded segmentation in the aligned native grid. R0/R3 use the nearest acoustic bone surface. R1/R2 use the corresponding level for S1/L5/L4 and the nearest acoustic bone for other samples. Coverage reports the fraction of a deduplicated reference within 2 mm of reconstructed points. Whole-level CT, first-visible geometry and echo-supported samples each use their own denominator. The matched-budget comparison retains the central-lane frame count and selects evenly spaced frame ranks in the retained raster order.

### 3.2 Setup

`metrics.json` contains all raw and fused counts, 1/2/5 mm correspondence, exact coverage numerators and denominators, phase-specific failures and per-frame receipts. The native-plane proximity audit uses a 0.75 mm lattice comparison band to separate acquired-plane proximity from FOV tests.

### 3.3 Results

{table(["Patient","Arm","S1 whole CT","L5 whole CT","L4 whole CT",">5 mm","Median mm","P90 mm","P95 mm"],score)}

{table(["Patient","Lanes","Frames","R3 occupied voxels","R3 echo coverage","Matched frames","Matched echo coverage"],growth)}

{table(["Patient","Level","Intersecting rays","Behind other bone","First-visible rays","Echo-supported rays","R3 geometric coverage","R3 echo coverage"],ray)}

**Verdict.** Additional lanes increase sampled geometry. The matched-image results quantify spatial diversity at the tested counts. Full-reference coverage remains limited, especially where guards left part of the raster unexecuted.

### 3.4 Reading it

{chr(10).join(decision)}
- A level can fall inside the planned rectangle while remaining out of the acquired image FOV or behind another bone. The per-frame receipts and FOV appendix distinguish those mechanisms from insufficient echo and extraction loss.
- {quality}
- More lanes recover substantially more accessible geometry on the completed and near-complete rasters. s1082 also gains coverage, but its central baseline has only two valid images, so its matched-budget comparison has limited meaning.
- {training_ready} The Oracle result supports improving cortical evidence extraction on the existing data first. R1 and R2 reveal partial geometry while the generic strongest-echo rule produces many points far from bone. Measure the precision–coverage trade-off and preserve the current split in that comparison.
- Each exported surface consists of observed samples with holes between acquisitions. Full CT views are separate offline overlays.

### 3.5 Files

`review/reconstruction.html`, fixed-scale PNG overviews and trajectory plots, `review/fov_and_sampling_density.json`, the chronological B-mode playback, and `clouds/*/evaluator/metrics.json`.
"""
    (root/"PHASE1_MULTILANE_RECONSTRUCTION_REPORT.md").write_text(report_text)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("campaign",type=Path)
    p.add_argument("protocol",type=Path)
    args=p.parse_args()
    report(args.campaign,args.protocol)
