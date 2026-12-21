# V39 Model C observation and acquisition audit

The V35 actor did not change any archived anatomical map. A new paired audit tested whether executed complementary sweeps supplied the qualified gaps or anchored observations missing from the direct routes.

## Result

**V35 produced zero exact counts on three qualified complete validation routes and zero fixed-domain repairs. The four archived complementary sweeps offered no new qualified ordinal, so new simulator acquisition did not meet the advancement criterion.**

| Step | What was measured | Criterion | Measured | Verdict |
|---|---|---|---|---|
| 1 | Frozen counting and map propagation | Verify sealed archive and replay route denominators | 19 maps checked, 0 changed vertex arrays | Reproduced |
| 2 | Additional evidence in paired direct and sweep archives | New independent gap or anchored evidence that changes a linked instance decision | 0 / 4 pairs added a qualified ordinal, 0 changed map | Acquisition gate not met |

## 1. Frozen V35 outcomes — what failed after training?

`audit.py` verifies the sealed dataset and actual actor map files, then tabulates qualified routes, anchored observations, counts and fixed-map changes.

**Criterion.** Historical reproduction requires agreement with the sealed result tables and exact equality between the actor's unchanged maps and their archived V34 incumbent.

### 1.0 Quantities

| Quantity | Definition | Source |
|---|---|---|
| Qualified complete route | Evaluator-qualified observations for ordinals 1 through 5 and at least two qualified Sacrum observations | V35 `stage1_model_c_v35_data.py` |
| Exact route | Actor has correctly counted all observations on a qualified complete route | V35 frozen counter receipts |
| Fixed lumbar joint bin | Measured correspondence within 2 mm plus correct part, level and side on frozen benchmark | V34 scorer |
| O2, O3, O4 | Evaluator-only anonymous grouping, observed relative transitions, and instance correspondence interventions | V35 surface oracle audit |

### 1.1 Method

- Verify the V35 dataset and actor-seal SHA-256 receipts. Verify each actor manifest and its map array, then check unrestricted and safeguarded level arrays against the incumbent.
- Use the C4-Relative own-prediction support for counting. Preserve the missing assigned direct route in attempted denominators.
- Recompute endpoint gains and damage from the archived V34 evaluation tables. Independently tally qualified ordinal outcomes by oracle arm and first diagnosed failure of each gap.
- O4 paired measured surfaces rely on evaluator-provided event classes, groups and relative edges. Their gain measures capacity conditional on known event evidence.

### 1.2 Setup

| What | Value | Receipt |
|---|---|---|
| V39 replay | Slurm 56183358, 1 CPU, 4 GB requested, 17 CPU-seconds, zero GPU-hours | `artifacts/stage1-v39/sg-v39-bd-replay-56183358.log`, Slurm accounting |
| V35 training and map scoring | 55788706 and 55789870 | Original V35 release report |
| V35 C4-Relative checkpoint SHA-256 | `9cada10c3449edb5328d273a3cabc24f1fa0b4055a338572a099813ca20ffcd0` | Original V35 report and release lineage |
| V35 release source SHA-256 | `229f9cd4d13ee08b76bdc0193d22267331dba32673fe9577d16bb873ba40df06` | `release-source.tar.gz` |
| Dataset manifest SHA-256 | `8a90b6478eafdd8f6e8f3984a6790a5389f7ee4d6c8f58ed91998af8f7c5f166` | `dataset/dataset.json` |
| Actor seal SHA-256 | `28504ca886bc63b820453e1e69b1d2977e1be6f0f581ca2dd1187b79e8ee87bb` | `results/actor_seal.json` |
| Counting ledger SHA-256 | `c43b5a80c48b0d903ad7b61249bca3b5fec798309197c87ac5eae750bffae4ca` | `results/counting.csv` |
| O4 ledger SHA-256 | `b019ccd1e5b92f92f19fcc260b3e2fd39cd20a8c8fef4c25a0fa70c2d1c2b216` | `audit_surfaces/O4_instances.csv` |

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime/envs/sonogym/bin/python \
  experiments/multi_anatomy/stage1_v39/acquisition/audit.py \
  /orange/lampotan/shared/vinhnguyen1/sonogym-v35 artifacts/stage1-v39/acquisition
```

| Route accounting | Validation | Held |
|---|---:|---:|
| Assigned route attempts | 10 | 10 |
| Missing prepared direct route | 0 | 1 |
| Measured routes with sealed actor maps | 10 | 9 |
| Qualified complete routes | 3 | 0 |

### 1.3 Results

| C4-Relative acquisition | Exact / qualified complete | Ordinal frames correct / assigned / qualified | V34 = V35 fixed lumbar joint | Gain / damage |
|---|---:|---:|---:|---:|
| Validation direct | 0 / 2 | 2 / 6 / 150 | 4,386 / 4,776 | 0 / 0 |
| Validation sweep | 0 / 1 | 0 / 0 / 26 | 1,406 / 1,461 | 0 / 0 |
| Held direct | 0 / 0 | 0 / 0 / 68 | 2,852 / 4,121 | 0 / 0 |
| Held sweep | 0 / 0 | 0 / 0 / 9 | 785 / 1,318 | 0 / 0 |

**Verdict: historical failure reproduced.** Both repaired arrays exactly equal the baseline on each measured route. The two acquisition protocols overlap four anatomies and must not be combined as independent cases.

### 1.4 Reading it

- C4 marked 46 true and 191 contradicted held direct GAP frames at the frozen operating point. The evaluator left 40 further GAP detections unadjudicated.
- The prior spatial counter assigned 16 / 89 correct qualified ordinal frames on eight executed sequences. O2 raised the total to 65 / 89 and O3 to 69 / 89 under oracle evidence.
- The O4 paired measured-surface intervention yielded 38 supported links, 97 gained and zero damaged lumbar bins from 521 matched frames. Stricter evaluator owner agreement gave 21 links and 89 gained bins. Neither condition was produced by the deployable actor.
- Of 40 diagnosed event slots, 16 failed at instance association, nine had unadjudicated echo visibility, six failed classification, four were split gaps, two failed ownership qualification, two lacked a Sacrum anchor and one was outside acquisition range. The nine unadjudicated events leave visibility unresolved.

### 1.5 Files

| File | Contents |
|---|---|
| `results/counting_and_repair.csv` | Attempt, coverage, counts and map outcome by role and route |
| `results/per_route.csv` | Archive completeness and actor results for each assigned route |
| `results/oracle_summary.csv` | Event capacity by O1, O2 and O3 intervention |
| `results/event_failure_counts.csv` | Disjoint first diagnosed barriers |
| Original `audit_surfaces/O4_instances.csv` | Per-anatomy evaluator-only capacity using paired measured surfaces |

## 2. Complementary views — did they add missing anatomical evidence?

`audit.py` compares all four archived direct and sweep pairs with both complete acquired support and equal frame counts.

**Criterion.** Before new acquisition, require an archived independent observation that changes an actor-linked downstream decision. Route coverage and qualified evaluator evidence can diagnose the bottleneck.

### 2.1 Method

- Select all anatomies with an archived executed sweep and its matched direct route before consulting scores. Keep historical validation and held roles.
- Verify observation and supervision hashes, and confirm that supervision and the sealed actor refer to the same measurement arrays.
- Count pose duplication using all measured position and rotation coordinates with absolute tolerance `1e-6` in native archived units. Distinct poses do not imply statistically independent frames.
- Test full-route access to missed ordinals and check matched valid frame counts by taking the floor of each route length times an equally spaced sequence of normalized indices. The subsampling uses no anatomical labels and tests evaluator evidence availability. Actor claims are evaluated on their full, frozen routes.
- Distinguish additional observable frames, additional distinct qualified gap ordinals, a measured actor anchor, a linked instance claim, and changed fixed-domain correctness.

### 2.2 Setup

See §1.2 for the command and seals. The paired set contains two validation and two held anatomies, each with one direct and one executed sweep archive. All four pairs were evaluated. The equal-budget frame counts are 105, 79, 81 and 47. The archive does not provide a paired hypothetical adaptive sweep or a matched certified path-duration control.

### 2.3 Results

| Role | Case | Qualified ordinals, direct | Qualified ordinals, sweep | Newly observed sweep ordinals | Actor Sacrum anchor, direct → sweep | Linked actor evidence, direct → sweep |
|---|---|---|---|---:|---|---|
| Validation | s0519 | 1, 2, 3, 4, 5 | 1, 2, 3, 4, 5 | 0 | Absent → present | 0 → 0 |
| Validation | s1400 | 1, 2, 3 | 2, 3 | 0 | Absent → absent | 0 → 0 |
| Held | s0970 | 1, 2, 3, 5 | 2, 3 | 0 | Present → absent | 0 → 0 |
| Held | s1405 | 1, 2, 4 | None | 0 | Absent → absent | 0 → 0 |

**Verdict: the acquisition gate was not met.** The sweeps had no exact pose matches to the paired direct scans. Both equal-frame acquisition conditions had one evaluator-complete route out of four. No sweep or union added a complete route relative to its direct scan.

### 2.4 Reading it

- The s0519 sweep recovered a measured anchor but supplied no accepted anchor-to-instance link, exact count or repaired map. Anchor availability and transition association are separate bottlenecks.
- The two held sweeps provided zero qualified L5–S1 gap frames. The direct scans did observe this gap. Complementary sweeps did not extend the qualified ordinal set on these geometries.
- Changing only the absolute names of a fixed 3D surface leaves its first-interface predictions identical for every probe pose. Resolving such competing labelings requires linking measured Sacrum evidence to the anonymous sequence or retaining uncertainty.
- New hypothesis-directed simulator acquisition and physical robot execution were not performed. The four archived pairs do not estimate performance of a new active policy or rule out different measurements.

### 2.5 Files

| File | Contents |
|---|---|
| `results/paired_view_availability.csv` | Complete and equal-frame results, exact pose overlap, link outcome and measured anchor by paired route |
