# Read-only campaign audit

Dataset and training evidence captured at 2026-12-19T05:19:05Z. Slurm state captured at 2026-12-19T05:18:08Z. The audit issued no scheduler mutations.

## Composition and provenance

The frozen source has 23,942 fitting poses from 28 anatomies and 13,463 held poses from 16 disjoint anatomies. The 256-pose pilot uses four fitting anatomies. CONTROL contains one replay per fitting pose using the baseline profile. Each experimental bank has two replays per fitting pose, drawn once per anatomy and variant. The planned 47,884 replays per experimental arm share 56 independent acoustic draws.

Each epoch samples 11,971 archived and 11,971 replayed images. All arms share the source-pose order, anatomy weights, and original/replay selection. The deterministic 18-epoch schedule exposes 23,665 poses to both experimental variants and 277 poses to a single variant. It exposes every pose to at least one replay.

CONTROL and all intervention arms use the same frozen archive, replay implementation, pose/lattice, simulator assets, anatomy-keyed speckle fields and echo-label contract. All 256 pilot baseline replays matched the corresponding fitting CONTROL images pixel for pixel. The historical raw spatial fields were unavailable to replay. Historical originals and baseline replays differed by 0.0487 mean absolute normalized intensity over the pilot. Both image sources are paired across arms. Scientific inference should use anatomy as the independent unit and account for the shared acoustic profiles within each anatomy.

## Supervision

Counts are columns. The original archive is shared. Fitting replay counts use all sealed case receipts available to the audit. Each available replay target array was checked against its hash and the archived NONE mask. Pilot counts cover all 256 poses and include one replay per arm and pose.

| Dataset or profile | Images | POSITIVE | NONE | IGNORE | Fitting coverage |
| --- | ---: | ---: | ---: | ---: | --- |
| Archived originals | 23,942 | 2,198,608 | 992,181 | 400,511 | 28/28 anatomies |
| CONTROL fitting replays | 23,942 | 2,199,196 | 992,181 | 399,923 | 28/28 anatomies |
| E1 fitting replays | 47,884 | 4,413,785 | 1,984,362 | 784,453 | 28/28 anatomies |
| E2 fitting replays | 0 | — | — | — | 0/28 anatomies |
| E3a fitting replays | 0 | — | — | — | 0/28 anatomies |
| E3b fitting replays | 0 | — | — | — | 0/28 anatomies |
| CONTROL pilot | 256 | 20,715 | 13,636 | 4,049 | Pilot |
| E1 pilot | 256 | 20,771 | 13,636 | 3,993 | Pilot |
| E2 pilot | 256 | 20,723 | 13,636 | 4,041 | Pilot |
| E3a pilot | 256 | 20,637 | 13,636 | 4,127 | Pilot |
| E3b pilot | 256 | 20,595 | 13,636 | 4,169 | Pilot |

## Optimization, checkpoint and exposure boundary

A2 starts from seed 164025 and uses the original Wide U-Net, masked loss and AdamW. Each arm schedules 1,497 batches per epoch for 26,946 step attempts. The learning rate is 0.001 at epochs 1–12 and 0.0005 at epochs 13–18. Dynamic FP16 loss scaling can skip a different number of steps depending on the bank. Equal step-attempt budgets therefore do not guarantee equal effective optimizer updates.

CONTROL completed epoch 18 and recorded 26,933 successful updates and 13 AMP skips. The audit checked all 18 learning rates, recomputed the epoch exposures from the sealed targets, and verified the final checkpoint hash. The consumed columns total 39,580,729 POSITIVE, 17,859,258 NONE and 7,203,413 IGNORE.

Training selects epoch 18 by schedule with empty selection and calibration sets and a fixed 0.45 inference threshold. Source paths and receipts only resolve to the historical SonoGym fitting archive and its simulator assets. This campaign supplies no Cavalcanti images, labels, or metrics to fitting, evaluation-profile generation, or checkpoint selection. Robustness on held simulation profiles and transfer to real ultrasound remain unmeasured here. Later comparisons on the previously inspected Cavalcanti set are exploratory.

## Scheduler

Each fit uses an afterok dependency on its own dataset generation. Each subsequent generation waits for termination of its predecessor training job. Requested and started allocations match four CPUs and one L4, and all observed campaign execution intervals were nonoverlapping. Account-wide occupancy was checked separately at the snapshot. The dependency chain governs this campaign.

| Arm | Generation | State | Training | State |
| --- | ---: | --- | ---: | --- |
| CONTROL | 55974921 | COMPLETED | 55974922 | COMPLETED |
| E1 | 55974925 | COMPLETED | 55974930 | PENDING |
| E2 | 55974931 | PENDING | 55974932 | PENDING |
| E3a | 55974933 | PENDING | 55974934 | PENDING |
| E3b | 55974935 | PENDING | 55974936 | PENDING |

Publication includes the unchanged executed source and its configuration, the [pilot report](../EXECUTION.md), an [aggregate reproducibility manifest](reproducibility_manifest.json), and [Slurm dependencies](slurm_jobs.tsv). Pose-level patient identifiers, volume and image data, weight files, and private storage receipts are excluded. Source hashes identify the artifacts required for exact reproduction.
