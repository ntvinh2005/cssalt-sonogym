# Execution record

Scheduler snapshot at 2026-12-19 05:01:26 UTC.

Pilot job 55974462 completed successfully on one L4. The first attempt, 55974404, stopped during freezing because the LR check included the historical milestone at epoch 24. The corrected check uses the milestones reached in the actual 18-epoch fit.

The pilot used 256 poses across four fitting anatomies. It generated 3,584 images including baseline replay, the four intervention arms and nine individual parameter interventions per pose. Sealed case artifacts total 217,528,882 bytes. The maximum independent image-lattice disagreement was 0.00012341 mm. All pilot images were finite, nonconstant and 200 × 150. All 256 original targets and interfaces were reproduced before relabeling. The NONE mask was invariant across profiles. All case file hashes and frozen source hashes were independently verified. All 16 sampled arm profiles matched their parameter contracts and left their other coefficients fixed.

| Profile | Positive | NONE | IGNORE |
| --- | ---: | ---: | ---: |
| CONTROL | 20,715 | 13,636 | 4,049 |
| E1 | 20,771 | 13,636 | 3,993 |
| E2 | 20,723 | 13,636 | 4,041 |
| E3a | 20,637 | 13,636 | 4,127 |
| E3b | 20,595 | 13,636 | 4,169 |

| Intervention | Mean absolute raw difference | Mean absolute normalized difference | Poses with normalized effect |
| --- | ---: | ---: | ---: |
| Al | 0.097002 | 0.015507 | 256 / 256 |
| E1 | 0.267211 | 0.021448 | 256 / 256 |
| E2 | 0.186132 | 0.019285 | 256 / 256 |
| E3a | 0.073356 | 0.007971 | 256 / 256 |
| E3b | 0.347040 | 0.027362 | 256 / 256 |
| E_S_ratio | 0.628508 | 0.035735 | 256 / 256 |
| TGC_beta | 0.123067 | 0.010750 | 256 / 256 |
| TGC_edge | 0.110044 | 0.011578 | 256 / 256 |
| bone_alpha | 0.057845 | 0.009956 | 239 / 256 |
| mu0 | 0.324161 | 0.015499 | 256 / 256 |
| mu1 | 0.079620 | 0.011133 | 256 / 256 |
| s0 | 0.062665 | 0.009847 | 256 / 256 |
| soft_alpha | 0.427943 | 0.034917 | 256 / 256 |

A smoke check used a sealed generated CONTROL sample to exercise the original 16-frame batch interface. The check verified the 46,382-parameter architecture, epoch pairing, NONE/IGNORE accounting, and 0.5/1 mm tolerance behavior. Full scoring awaits checkpoints and held profile generation.

The fitting archive has 23,942 original frames from 28 anatomies and the held archive contains 13,463 frames from 16 anatomies. Fitting generation is scheduled for 215,478 new images, excluding pilot and later held renders.

| Arm | Generation job | Training job | Training dependency | Generation state | Training state | Planned generated frames |
| --- | ---: | ---: | --- | --- | --- | ---: |
| CONTROL | 55974921 | 55974922 | afterok:55974921 | RUNNING | PENDING | 23,942 |
| E1 | 55974925 | 55974930 | afterok:55974925 | PENDING | PENDING | 47,884 |
| E2 | 55974931 | 55974932 | afterok:55974931 | PENDING | PENDING | 47,884 |
| E3a | 55974933 | 55974934 | afterok:55974933 | PENDING | PENDING | 47,884 |
| E3b | 55974935 | 55974936 | afterok:55974935 | PENDING | PENDING | 47,884 |

Each subsequent generation job waits for its predecessor training job to terminate. Each training job requires successful generation and a valid sealed dataset. The chain uses at most four CPUs and one L4 at a time. Every requested arm was submitted.

At this snapshot, sealed partial fitting outputs cover 17 anatomy-arm pairs and 14,554 newly rendered images.

The worktree stores artifacts under `artifacts/model-a-domain-randomization`. The `pilot` directory contains the matched-pose PNGs. The `data` directory contains generated fitting banks. Future checkpoints are written to `training/ARM/fits/final/A2/checkpoint.pt`. The launch ledger is `slurm_training.tsv` with scheduler snapshots alongside it.
Follow-up. CONTROL generation completed and sealed all 23,942 replay images from 28 fitting anatomies (1,443,789,848 bytes). CONTROL training state at the follow-up was `PENDING`.
