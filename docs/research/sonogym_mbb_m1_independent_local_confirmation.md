# M1 independent local confirmation

This development experiment evaluates A4 on the provisional right L5 bone reference in the s0010 simulator. Both live sessions reuse the historical actor-visible Stage 1 context `cf7_00`.

## Result

**A4 achieved autonomous Stage 2 localization in 1/2 fresh development sessions.**

| Step | Criterion | Measured | Verdict |
|---|---|---|---|
| Historical replay | Exact A0–A3 decision parity, passing tests, public actor inputs, zero incorrect A4 releases | 252/252 images replayed, 70 tests passed, 1 independently supported A4 release, 0 unsupported | Pass |
| Fresh Stage 2 | Online local confirmation with unchanged offline echo and 2 mm core requirements | Job 53685469 confirmed with three fresh local views. Job 53685468 abstained after two attempts. | Feasible in one session |

Original readiness remains `NOT_READY`. Clinical target validation is unestablished.

## 1. Historical replay — can the frozen M1 confirm using local images alone?

`workflows.mbb_target_verification.independent_replay` seals each chronological decision before scoring with the historical anatomical evaluator.

**Criterion.** Require regression and parity passes, public actor inputs, and zero unsupported releases. The frozen A4 configuration allows zero replay releases.

### 1.1 Method

- Classify every eligible scan discovery as `DISCOVERY_PROPOSAL_ONLY`. Keep it as the source association anchor.
- A3 eligibility stays frozen at the M1 operating threshold and image-only echo rule. The echo rule requires three matched columns, at most two pixels of same-column depth offset, and a matched echo within 2 mm of the prediction center. Pixel spacing is 0.5 mm.
- Require two local views dispatched for the same attempt and frozen L5 command band, with distinct image hashes. An achieved pose pair is distinct when translation is at least 2 mm or full rigid rotation is at least 1°. This applies between each local view and the source, and between all confirming views.
- Apply the 2 mm bidirectional P95 test against the anchor and every existing confirming member. The combined confirming vertices must have diameter at most 6 mm. Retain ambiguity and veto a source release when unresolved competing support exists. Evaluate at attempt end.
- Compute final confirmation confidence from local views only. The returned region uses the concatenated local-only vertices and the coordinate-wise median for point-to-core scoring.
- A2 counts the source as confirmation if eligible under its original non-echo rules. A3 adds the image-only echo check and can count an echo-eligible source. A4 always excludes the discovery source.

### 1.2 Setup

| Item | Value |
|---|---|
| Frozen actor revision | `b763d6c178b0063337fea66ae8ab12caa5acd102` |
| Frozen config | `experiments/unity_two_stage_transfer/mbb_m1_independent_local_confirmation_v1.json` |
| Config SHA-256 | `92d05e816729e80c87b34e2fd6cb64d4b9e1d9f8f24355de49e7b0eced106c05` |
| M1 SHA-256 | `b7070702569154ec76d2e0cbbed6a65d246c330738fab5fd8413666cde5d41ff` |
| Confidence threshold | `0.6232048869132996` |
| Replay inputs | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/mbb-autonomous-feasibility-151427` |
| A0–A3 parity receipts | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/mbb-m1-evidence-confirmation-174909/historical` and `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/mbb-m1-evidence-confirmation-174909/replay` |
| Offline geometry | Frozen reference in the archived active study and original first-visible L5 echo labeler |

```bash
bash /blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/mbb-m1-independent-local-confirmation-182144/REPRODUCE_A4.sh /absolute/project/path/for/new/a4-replay
```

The script records the exact module arguments, historical seals, and test entry points. All 252 recordings are retained. Decisions from historical commands after A4 would have stopped are marked diagnostic.

### 1.3 Results

| Job | Discovery | Confirming local images | End-of-attempt frame | A4 disposition |
|---|---:|---|---:|---|
| 53660199 | 1 | 6, 8 | 17 | Independently supported release |
| 53660199 | 18 | None | 26 | Insufficient distinct confirmation, recorded after the virtual A4 stop |
| 53660335 | 1 | None | 17 | Insufficient distinct confirmation |
| 53660335 | 18 | 24 | 26 | Insufficient distinct confirmation |

**Verdict: pass.** One release passed all independent checks, and zero releases failed. Historical re-inference reproduced all A0–A3 decisions.

### 1.4 Reading it

- Frames 6 and 8 meet the achieved pose and image hash rules. Their P95 disagreement is 1.320 mm and the union diameter is 4.950 mm.
- The local-only replay median position is 0.480 mm from the frozen core. The median region-to-core distance is 0.417 mm.
- A4 abstains on the earlier source-18/local-24 release because it has a single source-compatible confirmation.

### 1.5 Files

| File | Contents |
|---|---|
| `replay/A4_DECISIONS.json` and checksum | Full 252-image chronology, associations, rejected attempts, and released vertices |
| `replay/A4_EVALUATION.json` | Independent scores and replay gate |
| `HISTORICAL_PARITY.json` | Archived prediction and decision comparisons |
| `replay-final-figures/` | B-mode and geometry panels for all four attempts |

## 2. Fresh simulator execution — do independently acquired local views support release?

`hpg/jobs/s0010_mbb_direct_target_robot.sbatch` runs the actor in `m1-independent` mode. `workflows.mbb_target_verification.independent_review` verifies the public decision seal, replays the recorded attempts in order, and calls the unchanged anatomical scoring and labeler. The scorer entry point accepts an A4 actor-contract checker while retaining the original default for historical modes.

**Criterion.** A sealed online release needs at least two source-associated local views that pass the independent echo labeler. The final median point and median region distances to the reference core must both be at most 2 mm, with full acquisition integrity and public actor inputs.

### 2.1 Method

- Reuse historical actor-visible Stage 1 `cf7_00` and the 102-command Stage 2 scan. The planned waypoints match the earlier public shadow scan exactly.
- Use up to 24 local acquisitions per run. A4 stops after its first accepted completed attempt.
- Check that each public frame matches the reported hash, source and dispatched local command. Recompute every completed A4 outcome from raw B-mode and public metadata before opening geometry.
- Use only confirming local observations for the independent acceptance test. The frozen evaluator checks positive target visibility, qualifying target echo distance at most 2 mm, point and region core distances, and uncertainty-envelope distances.
- Compare raw image hashes against both historical active sessions, the earlier shadow session, both earlier prospective cohorts and the training pool. Distinguish identical-image novelty from previously sampled poses.

### 2.2 Setup

| Item | Value |
|---|---|
| Development seeds | `2026122508`, `2026122509`, verified unused in prior capture ledgers |
| Jobs | `53685468`, `53685469` |
| Allocation | `anest-dept`, sequential jobs, 4 CPUs and one NVIDIA L4 each |
| Requested memory and wall time | 12 GiB, 9 minutes per job |
| Used wall time and peak host RSS | 4:11 / 6.50 GiB, 2:37 / 6.13 GiB |
| Cutoff | Capture cutoff 2026-12-01 18:57:44 UTC, campaign deadline 19:06:44 UTC |
| Actor revision and config | Section 1.2 |
| Inputs and acquisition command | `FROZEN_INPUTS.sha256` and `SUBMIT_A4.sh` |

```bash
bash /blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/mbb-m1-independent-local-confirmation-182144/REVIEW_FRESH_A4.sh 53685468 /absolute/project/path/for/new/a4-fresh-1
bash /blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/mbb-m1-independent-local-confirmation-182144/REVIEW_FRESH_A4.sh 53685469 /absolute/project/path/for/new/a4-fresh-2
```

All 145 acquired images were valid. Both sessions completed under the original movement budgets. The successful run acquired three scan images and 16 local images.

### 2.3 Results

| Metric | A2 replay | A3 replay | A4 replay | A4 fresh 1 | A4 fresh 2 |
|---|---:|---:|---:|---:|---:|
| Valid images | 252 | 252 | 252 | 126 | 19 |
| Scan proposals that triggered local attempts | 4 | 4 | 4 | 2 | 1 |
| Local acquisitions | 48 | 48 | 48 | 24 | 16 |
| Eligible local detections before association | 8 | 8 | 8 | 6 | 4 |
| Online or virtual releases | 2 | 2 | 1 | 0 | 1 |
| Independently supported releases | 1 | 1 | 1 | 0 | 1 |
| Unsupported releases | 1 | 1 | 0 | 0 | 0 |
| Region disagreement P95 (mm) | 1.919, 1.634 | 1.919, 1.634 | 1.320 | — | 0.911 |
| Final region diameter (mm) | 5.052, 4.950 | 5.052, 4.950 | 4.950 | — | 3.551 |
| Final median point-to-core (mm) | 0.299, 0.262 | 0.299, 0.262 | 0.480 | — | 0.191 |
| Verdict | One unsupported release | One unsupported release | Pass | Abstained | Independently supported |

**Verdict: feasible in one session.** Job 53685469 confirmed frames 8, 9 and 17 using exact order and provenance. The median region to core is 0.423 mm. The final point and median region are 0.197 mm and 0.286 mm from the uncertainty envelope, respectively.

### 2.4 Reading it

- Fresh 1 retained one source-compatible confirmation in each of two attempts and resumed the original scan. In the second attempt, local frames 19 and 25 were anatomically supported and agreed within 0.721 mm, but their distances to discovery frame 18 were 2.676 and 2.155 mm. A4 kept these views in the separate hypothesis.
- Fresh 2 excluded discovery frame 2 even though the offline labeler supported it. Local frames 8, 9 and 17 had target echoes 0.338, 0.360 and 0.203 mm from their prediction centers, respectively. They supplied one partial and two direct target observations.
- The three local confirmation pairs differ by 5.226–21.033 mm translation, 5.305–8.564° full rotation and 4.543–8.015° in plane orientation.
- All 145 fresh images have new exact hashes relative to the audited archives, with zero overlap between the two runs. Among the three confirming views, frames 8 and 9 also lie outside the 2 mm / 1° neighborhood of the earlier training, prospective and shadow poses. Frame 17 lies inside that neighborhood.
- Four confirmation seeds stayed untouched. The two development runs establish feasibility on s0010 in one session. Reproducible confirmation across sessions remains unestablished.

### 2.5 Files

| File | Contents |
|---|---|
| `robot-*/session/direct_target_actor.json` | Sealed decisions and chronological local association logs |
| `review-*/session_results.json` | Fresh score, viewpoint distances, image novelty and boundary audit |
| `review-*/frame_results.json` | Complete image-level decisions and offline labels |
| `review-*/*-evidence.png`, `*-viewpoints.png` | Each attempt, including excluded discovery and competing regions |
| `review-*/s0010-m1-active-executed-acquisition.mp4` | Actual simulator camera, executed path and ultrasound, with separate evaluator overlays |
| `SLURM_ACCOUNTING.psv` | Slurm request, runtime and memory accounting |
