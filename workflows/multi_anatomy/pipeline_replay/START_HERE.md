# SonoGym · Pipeline replay for 44 anatomy cases

## Web viewer

1. Extract the full ZIP and open `index.html` in Chrome or Edge. The HiPerGator viewer can also be opened through the provided Open OnDemand link.
2. Select a case on the left and click **Play full replay**. The sequence runs through **Scan → Reconstruct → Cluster → Number**. Drag the timeline to inspect an individual frame. B-mode and probe pose share the recorded frame, station, and scan-lane IDs.
3. Drag the 3D view to rotate and scroll to zoom. The B-mode panel opens in trapezoid preview with the detection markers off. Clear **Trapezoid preview** to see the unchanged recorded grayscale raster. Turn **Depth scale** or **Model A points** on and off independently. The 150 × 200 raster has 0.5 mm sample spacing in both directions. The ruler is measured from the calibrated probe contact and starts at the first sample center, 0.30 cm. The last sample center is 10.25 cm. **Trapezoid preview** spreads each recorded row horizontally for display. The depth coordinate and synchronized 3D view stay on the original calibration. **Cluster labels** displays each cluster’s anatomical structure and predicted lumbar level, such as **SAP · L4**, in **Number**. Hover over a label for the full structure name and cluster ID. Select a label or a row in **Cluster assignments** to highlight its measured points. The list includes unassigned clusters. **Reference** colors eligible points by evaluation status.
4. All 44 cases offer **J-Long + V14.1 A1** (archived baseline and P2 fallback), **R2/G0** (official retained method), and **R2/H0** (scientific reference). **C1/U3** is available on the seven held-out V15.2 cases. For s1391, switch from A1 to C1/U3 to see the result change from 0/885 to 884/885 correct points. For s1233, **M0 + S2** shows the archived experimental result of 844/1,443 correct points. The retained V16.4 P2 and experimental Model A V2 reviews are separate archives.

## Isaac Sim

Open `isaac-sim/s1391.usd` or another scene through **File → Open**. Select the **Scan_and_3D** camera. The left half shows the recorded probe, scan path, image plane, and current Model A points. The right half shows cumulative reconstruction, clusters, and the final numbering. Press **Play**, or seek to the stage boundaries in `isaac-sim/SCENES.csv`.

Select `/World/Reconstruction` in the Stage panel and change **Numbering** under **Property → Variants** to switch methods. The default is V14.1 A1. The web viewer provides synchronized B-mode images and in-view cluster labels.

## Data

- The archive includes 37,405 valid B-mode frames from 44 recorded scans. The viewer retains the 150 × 200 display resolution and converts the images to 8-bit grayscale. Timestamps are simulation time.
- The browser selects one representative measured point per 1.5 mm voxel from the frames played so far. USD records probe poses and Model A points at every frame and up to 18 fusion checkpoints. The final step uses the exact archived fused coordinates and point order.
- Clusters and numbering are archived outputs from the complete scan. The reference overlay is kept in a separate payload that loads on demand. Every case has prior development exposure. Clinical validation is not established.
- `audit.json` includes source checksums and cohort totals. Use `SHA256SUMS` to verify the extracted archive.

## Reproduction on HiPerGator

```bash
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
out="$root/artifacts/stage1-pipeline-replay-reproduction"
repo="$(git rev-parse --show-toplevel)"
source_dir="$repo/workflows/multi_anatomy/pipeline_replay"
cd "$repo"
mkdir -p "$out"
sbatch --output="$out/export-%j.log" "$source_dir/export.sbatch" "$repo" "$root-runtime" "$root/artifacts" "$out"
# After export
sbatch --output="$out/usd-%j.log" "$source_dir/usd.sbatch" "$root-runtime" "$out"
# After USD export, run in a CPU allocation.
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$root-runtime" "$source_dir/export.py" "$root/artifacts" "$out" assemble
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$root-runtime" "$source_dir/export.py" "$root/artifacts" "$out" package
```
