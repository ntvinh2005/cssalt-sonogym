# SonoGym Model A V3 A2 acoustic domain randomization

This simulation-only campaign tests which independent acoustic perturbations improve robustness in unseen simulated anatomies and profiles. Cavalcanti images and annotations are excluded from campaign execution and selection. A future comparison on the previously inspected Cavalcanti cohort is exploratory.

## Frozen baseline

- SonoGym source revision `1ef1df2e486066d0fbf23551c363484d539d4706`, with campaign code isolated to this directory.
- Historical Cavalcanti detector `stage1-model-a-v3-20261211/fits/final/A2/checkpoint.pt` (SHA-256 `0bc0c3bd8f95e2e6ca1bec69a06e8bf690e09ca17537c5d81313fb4f6761cdee`). Historical A2 is a supplemental comparison. The new matched control uses the same mix of archived and replayed inputs as the intervention arms.
- The archived robot-guidance configurations use the convolutional renderer, CT-derived reflectivity from the original simulation anatomy, two-dimensional 150 × 200 raster at 0.5 mm/pixel, CT clipped to [-300, 3000] HU and converted to int32 in [0, 255], and large-scale speckle. Renderer constants include frequency 20, element size 0.0005, an 11 × 11 fixed PSF kernel, and a 0.133 m sensor image-origin offset. The project capture stores clean float32 B-mode frames. The replay invokes the original `simulate_US_image_given_rand_map` method without additive renderer noise. The archived random fields were not serialized. New seeded fields are shared across the replay control and interventions for a given anatomy.
- The original A2 split is reused. The 28 fitting anatomies contribute 23,942 poses, with the first four sorted fitting IDs selected for the integrity pilot. All 16 remaining anatomies are held out. Existing anatomy assets, original pose and label slices, baseline images, reference geometry, and the original 5th–95th percentile normalization are reused. Visible cortical echo supervision is recomputed from each generated image using the original geometry, echo rules, and three-pixel match band. NONE requires a fully in-volume, label-consistent ray with no bone intersection. Other ambiguous rays are ignored.
- The earlier [single-anatomy speckle replay](../../../workflows/two_stage_navigation/render_robust_speckle.py) varied spatial speckle seeds. This campaign varies acoustic coefficients under fixed fields.

## Independent interventions

| Arm | Active changes |
| --- | --- |
| CONTROL | Frozen renderer coefficients on replayed original poses |
| E1 | Reflection-to-backscatter ratio LogUniform(8, 32) |
| E2 | Per soft tissue, mu0 × Uniform(0.8, 1.2), mu1 + Uniform(-0.1, 0.1), s0 = Uniform(0, 0.1) for zero-baseline tissues, Al = Uniform(0.04, 0.16) |
| E3a | TGC beta Uniform(0.10, 0.30), TGC edge Uniform(0.0, 0.15) |
| E3b | Per soft tissue, alpha × Uniform(0.75, 1.25). Bone alpha Uniform(5.85, 9.75) |

Background acoustic label 0 stays fixed. E2 keeps all bone scattering coefficients and every fl fixed. All arms keep scan poses, geometry, raster dimensions, attenuation outside E3b, frequency, impedance, PSF, and Model B fixed. Profiles are drawn once per anatomy and variant using deterministic keys. Held robustness profiles use separately keyed draws at the frozen range endpoints.

The pilot uses 64 evenly spaced archived poses for each of four fitting anatomies. It compares original, replayed control and four intervention images at identical poses, checks raw and percentile-normalized response with nine single-parameter perturbations, checks original targets and fixed geometric interfaces, and records new target counts and pixel lattice error. The large-scale generation and training scripts require the sealed pilot receipt.

## Matched training

Training calls the original A2 fit with the Wide U-Net (46,382 trainable parameters), original masked categorical loss, AdamW at 0.001 and weight decay 0.01, batch size 16 and 18 epochs. The learning rate halves after epoch 12. Same seed 164025, frame shuffle and anatomy weighting are applied to every arm. At each epoch exactly 11,971 archived and 11,971 generated images are read. Different intervention variants are sampled across epochs. The control's two logical variant slots refer to the same replayed image because its coefficients and random fields are identical. Each arm is scheduled for 430,956 frame exposures and 26,946 optimizer-step attempts. Actual FP16 overflow skips and effective updates are recorded per fit. The upstream fit seal reports counts from the archived dataset. Use the accompanying `realized_exposures.json` for actual mixed supervision counts.

## Reproduction on HiPerGator

Run from this worktree. Submit pilot first. The batch file freezes source hashes automatically before the pilot and gates generation on the sealed pilot. Use `afterok` from generation to training and serialize resource requests so the `anest-dept` allocation stays at or below four CPU cores and two GPUs.

```bash
runtime=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime
source_data=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts
out="$PWD/artifacts/model-a-domain-randomization"
campaign=experiments/multi_anatomy/stage1_model_a_domain_randomization/campaign.sbatch
mkdir -p "$out"
sbatch --parsable --job-name=sg-a2dr-pilot --time=00:25:00 --output="$out/pilot-%j.log" \
    "$campaign" "$runtime" "$source_data" "$out" pilot
```

Generation mode is `generate ARM`. Its required success receipt is `data/ARM/generate_pass.json`. Training mode is `train ARM`. Each model fit is saved at `training/ARM/fits/final/A2`. A separate exposure report records realized target distributions and the archived/generated balance by epoch.

To prepare the held simulation comparisons, run batch mode `robust ARM` for every arm. After those complete, `evaluate ARM` scores a trained model across the same held anatomies and fixed profiles. `evaluate HISTORICAL` loads the original Cavalcanti-era A2 checkpoint. Neither evaluation mode reads Cavalcanti data. See [the execution record](EXECUTION.md) for the verified pilot and submitted jobs and [the audit](review/AUDIT.md) for the subsequent read-only verification.

The evaluation computes frame-local, directional nearest-surface precision, recall and F1 at 0.5, 1, 2, 3 and 5 mm, directional median/P95 among finite distances, and NONE false-positive rate. IGNORE columns are excluded from 2D scoring. Distances with a missing partner surface count as misses at every tolerance. The 3D evaluation uses the original reconstruction and 1.5 mm voxel fusion, with predicted-to-reference precision and visible-echo coverage on independently relabeled simulation images. Fused coverage describes the acquired echo reference. Per-anatomy CSV and anatomy-macro summaries are written alongside the point clouds.
