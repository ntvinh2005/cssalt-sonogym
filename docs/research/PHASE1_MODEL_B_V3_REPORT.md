# Model B V3 oracle diagnosis and structured decoding

V3 evaluates how much of the frozen V2-C anatomical evidence can be recovered by region retrieval, reranking and joint assignment. The experiment is limited to retrospective development simulations. Clinical validation remains NOT_ESTABLISHED.

## Result

**V3-R, V3-J and V3-J-NoGraph each reproduced the frozen V2-C operating point with 1/12 supported and trainable targets verified within 5 mm.** The fixed candidate pool could support seven such matches under offline selection. Reranking found three strictly correct winners before acceptance, and two fell below the s1365 threshold, one also failing the side gate. Explicit graph relationships changed none of the selected vertices.

## 1. V3.0 oracle diagnosis — where is the correct measured point?

**Criterion.** Reproduce V2-C's original top vertex and acceptance decisions. Measure retrieval and counterfactual scoring or gate changes on identical measured points and explicitly covered labels.

### 1.1 Method

- Reuse the archived V2-C probabilities, anatomical factors and region graph for evaluation. The original combined log probability minus the three log factors recovers the frozen direct score up to a constant per landmark. Recompute frozen V2-C outputs only on calibration anatomy s1365 because its dense outputs were not saved in V2.
- Measure sorted vertex ranks and greedily suppress vertices within 4, 8 or 12 mm of each selected center. Examine K of 1, 5, 10, 20 and 50 without selecting a radius on evaluation results. Report eligible landmark patch candidates and, separately, points that also pass the historical 5 mm geometric and qualified same-ray observed-point checks.
- For scoring-only interventions replace a selected factor with probability 0.95 on its verified class and share the remaining mass across alternatives. Retain the frozen direct scores, the non-intervened factor scores, unknown labels and the NONE logit. Recompute point order and confidence, retaining the original gates. Compare the full-vertex ranking and a common mask with verified part, level and side. Also compare on each intervention's own verified mask. For gate-only interventions keep the original winner and probabilities, then replace only the selected anatomical gate on verified winners.
- For a pairwise diagnostic use the first ten 8 mm-separated candidates per identity, restrict both endpoints to verified same-ray levels, and compare the same masked candidate combinations. Add 0.25 times the log probability of the required same-level or ordered relation to the two frozen point scores. Replace that probability with an Oracle relation only on verified pairs. Each pair shares point clouds and often endpoints with other pairs.
- Use the reviewed bony cap and qualified echo correspondence for part and laterality. Resolve L4/L5 at a coincident recorded ray only. See medical reference v1.0, SHA-256 `fb402b21569c04a0b0ec868a81104d9a87378f9cde9d9b509aebda16a736ea71`.

### 1.2 Setup

| Role | Anatomy |
|---|---|
| Decoder calibration | s1365 |
| Retrospective evaluation | s1336, s1082 original and recovery |
| Historical Model A training-side pool | s0010, s0878, s0461, s1361, s0058, s1391 |

```bash
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="$root-runtime"
v1="$root/artifacts/stage1-3d-landmark-detection-20261204"
v2="$root/artifacts/stage1-model-b-v2-20261204"
prior="$root/artifacts/stage1-scaled-bone-surface-20261204"
out="$root/artifacts/stage1-model-b-v3-20261204"
cd "$out/checkout"
sbatch --cpus-per-task=2 --mem=6G --time=00:08:00 --output="$out/oracle-final-%j.log" \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v3_oracle "$v1" "$v2" "$prior" "$out"
```

V2-C checkpoint SHA-256 is `bef32cf1c3c1bcc8ecfd03f012efaf1a8436b1ed4266caaf2d8a4b43c905b47b`. The analysis checks the original Model A fit, selection and calibration dependencies and the sealed V2-C prediction digests. Use a fresh output directory for a repeat.

### 1.3 Results

| Retrieval unit | Eligible top-1/5/10/20/50 (of 12) | Strict top-1/5/10/20/50 (of 12) |
|---|---:|---:|
| Vertices | 3/7/8/9/10 | 1/5/8/9/9 |
| Distinct regions, 4 mm | 3/9/9/9/11 | 1/7/8/8/9 |
| Distinct regions, 8 mm | 3/8/8/9/10 | 1/6/6/7/7 |
| Distinct regions, 12 mm | 3/7/7/7/7 | 1/4/4/4/4 |

The 12 opportunities belong to the original five trainable identities. Across all 30 intended session-landmarks, 24 had reviewed references, 18 were supported, and six reviewed opportunities lacked full observation. All 12 supported trainable opportunities had eligible measured candidates. R2 correspondence verified level at 5,798 of 30,936 fused vertices. Part and side were independently eligible for the intervention on 559 vertices, all of which also had level evidence.

| Scoring factor corrected | Eligible top-1, full cloud | Eligible top-1, factor's verified mask | Eligible top-1, common all-factor mask | Strict accept, factor correction in score | Evaluable original winners for gate-only test | Added strict accepts, gate-only |
|---|---:|---:|---:|---:|---:|---:|
| Part | 3 → 3 / 12 | 10 → 11 / 12 | 10 → 11 / 12 | 1/12 | 2/12 | 0 |
| Level | 3 → 3 / 12 | 4 → 7 / 12 | 10 → 11 / 12 | 1/12 | 4/12 | 0 |
| Side | 3 → 6 / 12 | 10 → 11 / 12 | 10 → 11 / 12 | 1/12 | 2/12 | 0 |
| Part + level | 3 → 3 / 12 | 10 → 11 / 12 | 10 → 11 / 12 | 1/12 | 2/12 | 0 |
| Part + level + side | 3 → 4 / 12 | 10 → 11 / 12 | 10 → 11 / 12 | 1/12 | 2/12 | 0 |

Direct score alone ranked an eligible point first on 1/12 opportunities. Nine failures involved ranking and ten involved confidence, with overlap. Two of the three eligible highest-scoring vertices failed the stricter criterion. Ranking strictly within the common mask benefits from privileged removal of unlabeled vertices, even before a score correction.

Four retrospective landmark pairs had verified candidates for both endpoints in the fixed, same-ray-labelled paired pool. Correcting their relations increased selected verified endpoints from 4/8 to 6/8. No matched endpoint improvement occurred on s1365 (12/12 before and after). The unmodified graph itself had 6/10 correct ordered predictions on verified graph-node pairs in evaluation and had no such evaluable node pair on s1365.

**Verdict: The frozen model contains more usable measured candidates than it selects.** The largest full-cloud factor intervention was laterality, with no added strict accepts at the historical gate. The absolute level intervention alone did not improve full-cloud top-1 retrieval.

### 1.4 Reading it

- An 8 mm region pool misses five of 12 strict opportunities. Six of the seven present strictly correct alternatives ranked below the independent frozen winner.
- The narrow gate-only verification subset limits attribution. The experiment does not establish that confidence or an absolute level anchor alone would recover the missing matches.
- The optional anchor audit was deferred. The full-cloud level intervention did not justify prioritizing it over candidate scoring.

### 1.5 Files

`oracle_diagnosis.json` and `oracle_per_landmark.csv`. These files contain offline evaluator interventions.

## 2. V3.1 structured decoding — can the actor recover the available alternatives?

**Criterion.** Improve strict 5 mm matches over B1 and V2-C without increasing unsupported or wrong-identity accepts, then compare with the independent multi-candidate decoder at matched budgets.

### 2.1 Method

- Use K = 20 and 8 mm separation for all three V3 arms. The separation comes from V2's region proposal design. Retain the measured winning vertex of each proposed region, its score, 3 mm mass, factor distributions, graph region and representative B-mode provenance.
- For each candidate, use unary score `log(mass / NONE) + 0.25 log(peak / highest peak)`. The peak already combines the frozen direct score and factor evidence. V3-R selects the best unary or NONE (score 0). Acceptance is applied to the selected hypothesis once.
- V3-J solves a bounded beam search with width 128. Every landmark can select NONE. Two identities cannot share the same fused vertex. Each graph pair adds 0.15 times `log(P(required same/different relation) / 0.5)`, clipped at ±1 before weighting. The small fixed weight reflects limited verified graph coverage. No additional part, level or side factor is counted in this term. V3-J-NoGraph uses identical assignment rules without the graph term.
- Keep both inferred absolute interpretations by comparing the probability of each assigned level with the L4/L5 exchange of those same measured vertices. This comparison preserves relative membership. It does not establish a distinct anatomical anchor. Require a level probability advantage of 0.10 per accepted point, a matching part and side, and for joint arms combined level log-odds of at least `log(1.25)`. Report the score gap to the next surviving beam configuration and the level exchange separately.
- Calibrate acceptance only on the five reviewed s1365 opportunities on a 0.01 grid, using 5 mm F1 and then precision and higher threshold for ties. Candidate geometry and anatomical assignment are unchanged across threshold values. Seal the decoder, then seal actor predictions before joining retrospective annotations.
- Diagnostic budgets rank gate-eligible reviewed predictions by confidence, with stable session and landmark tie-breaking. They do not change the frozen operating point. Pool original and recovery s1082 sessions before calculating the anatomy macro.

### 2.2 Setup

```bash
sbatch --output="$out/decoder-%j.log" hpg/jobs/stage1_landmark_v3.sbatch \
  "$runtime" "$v1" "$v2" "$prior" "$out"
```

This command runs regression tests, calibrates the decoder, seals inference, then evaluates. The three arms reuse the five previously trainable identities. No parameters in Model A, the reconstruction or the Model B encoders were fitted. The protocol, oracle digest, calibration manifest, checkpoint link and threshold grid are in the frozen decoder receipt.

### 2.3 Results

| Arm | Strict candidates in 20 distinct regions (of 12) | Accepts | Precision at 5 mm on reviewed accepts | Supported recall at 5 mm | Supported trainable recall | All-intended 2/5/10 mm matches (of 30) | Strict verified matches | Wrong level / side | Unsupported accepts (of 6) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | 5/12 | 5 | 2/5 | 2/18 | 2/12 | 0/2/3 | 2 | 1 / 0 | 0 |
| V2-C | 7/12 | 2 | 1/2 | 1/18 | 1/12 | 0/1/1 | 1 | 1 / 0 | 0 |
| V2-C+Home | 7/12 | 8 | 3/7 | 3/18 | 3/12 | 0/3/4 | 3 | 0 / 0 | 1 |
| V3-R | 7/12 | 2 | 1/2 | 1/18 | 1/12 | 0/1/1 | 1 | 1 / 0 | 0 |
| V3-J | 7/12 | 2 | 1/2 | 1/18 | 1/12 | 0/1/1 | 1 | 1 / 0 | 0 |
| V3-J-NoGraph | 7/12 | 2 | 1/2 | 1/18 | 1/12 | 0/1/1 | 1 | 1 / 0 | 0 |

V2-C+Home had one additional unreviewable accept, two accepted level identities unresolved, and one unresolved bilateral identity. A zero confirmed error count does not resolve these. All V3 operating points chose threshold 0.44 on s1365 and verified 3/5 calibration opportunities.

| Session | Supported trainable | B1 verified | V2-C verified | V2-C+Home verified | V3-R / V3-J / V3-J-NoGraph verified |
|---|---:|---:|---:|---:|---:|
| s1082 original | 3 | 1 | 0 | 0 | 0 / 0 / 0 |
| s1082 recovery | 5 | 1 | 0 | 1 | 0 / 0 / 0 |
| s1336 | 4 | 0 | 1 | 2 | 1 / 1 / 1 |

The joint decoder verified s1336 L4_TP_L at 2.64 mm and accepted the same wrong-level s1082-recovery L4_SP at 24.61 mm as V2-C. Its median/P90 geometric errors among the two accepted supported cases were 13.62/22.41 mm. Its supported anatomy-macro recall was 6.25%, versus 10.0% for B1. Three decoders agreed on the original 15 trainable decisions, including 13 measured assignments before gates and two NONE assignments. No decoder assigned a measured vertex twice. V3 accepted two of 30 intended outputs and abstained on 28. Graph weighting changed some beam scores but none of the selected vertices. The level-exchange log-odds favored the original configuration on all sessions, including the wrong-level accepted case.

Five of 12 strict opportunities were absent from the 20-region pool. Of the seven present, V3 selected another candidate four times and selected the strictly verified candidate three times. Two of those three were rejected. The rejected cases were s1082 L4_SAP_L (mass 0.261 and side gate failure) and s1082-recovery L5_SP (mass 0.225). This distinguishes a confidence-only miss from a miss with an anatomical gate also failing.

| Diagnostic budget | B1 geometric / verified | V2-C geometric / verified | V2-C+Home geometric / verified | Each V3 arm geometric / verified |
|---|---:|---:|---:|---:|
| 2 reviewed accepts | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| 3 reviewed accepts | 2 / 2 | 2 / 1 | 2 / 2 | 2 / 1 |
| 5 reviewed accepts | 2 / 2 | 2 / 1 | 3 / 3 | 3 / 2 |
| 8 reviewed accepts | 3 / 2 | 2 / 1 | 4 / 3 | 3 / 2 |

At the five-accept diagnostic budget, none of the three V3 arms' extra-reviewed accepted predictions were unsupported. The V3 strict count equaled B1. Full curves and session-landmark rows are in the evaluation artifacts. Diagnostic budgets are descriptive and were not used for threshold selection.

| Deferred identity | s1082 original / recovery | s1336 |
|---|---|---|
| L4_TP_R | Unobserved / unobserved | 35 eligible, 28 strictly verified measured vertices |
| L5_TP_R | Unobserved / unobserved | 10 eligible, eight strictly verified measured vertices |
| L4_SAP_R | Annotation uncertain / annotation uncertain | Annotation uncertain |
| L5_SAP_R | Annotation uncertain / annotation uncertain | 39 eligible, 25 strictly verified measured vertices |

Median runtime for reading frozen scores and generating the shared candidate pool was 0.062 s per session. The independent, joint without graph and joint with graph inference times were 0.0002 s, 0.007 s and 0.271 s, respectively. The full two-CPU batch took 34 s. Slurm sampled batch MaxRSS as 1 MiB for the short job. This reading is too low to estimate the process peak. Resource request was 6 GiB.

**Verdict: V3 did not improve the frozen operating point or beat B1 on strict matches.** Reranking retrieved more strict candidates before decisions, and none of the observed outcomes required the explicit graph term.

### 2.4 Reading it

- Hold Phase 1 integration and Phase 2. The two anatomies provided retrospective evidence and do not establish independent generalization.
- Prioritize anatomical supervision for laterality in candidate ranking. Use independently reviewed, echo-backed left and right examples of the same part and vertebral level, with verified competing candidates. Laterality produced the largest full-cloud score intervention, and the paired comparison can test whether the gain survives without labels at inference.
- A level-only correction and graph compatibility were insufficient to resolve the errors in these data. The confidence-only rejected case does not establish a better threshold on independently evaluated anatomies.

### 2.5 Files

`frozen_decoder.json`, `predictions.json`, `evaluation.json`, `per_landmark.csv`, `regression.txt` and `slurm_accounting.psv`.

## 3. Interactive review — can a reviewer inspect the measured alternatives?

**Criterion.** Compare the old and new choices on identical measured data. Trace every retained V3 candidate to a recorded frame and reveal the Oracle and CT overlays only in evaluator mode.

### 3.1 Method

Extend the existing V2 WebGL viewer with independent V3-R and V3-J toggles, per-landmark candidate scores and provenance, rejected decisions, a level exchange, and graph probabilities. Reuse the same point coordinates, CT layers and camera projections.

### 3.2 Setup

```bash
sbatch --cpus-per-task=2 --mem=6G --time=00:08:00 --output="$out/review-%j.log" \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v3_review "$v1" "$v2" "$prior" "$out"
```

### 3.3 Results

Three held-out sessions include 300 candidate entries and 224 linked archived B-mode and pose pages. The static panels show the s1336 verified match and the preserved wrong-level outcome on s1082 recovery. The exported HTML passed V8 tests of actor/evaluator display, joint-output visibility, candidate picking and access to its archived frame link using a simulated DOM and WebGL interface. A native browser rendering test was unavailable on the cluster.

**Verdict: Review artifacts generated and checked.** The ZIP records both candidate decisions and evaluator evidence, with separately toggleable display modes.

### 3.4 Reading it

- Actor mode presents the measured vertices and frozen model estimates. The evaluator mode displays the privileged reference and Oracle result for offline inspection.
- See Slurm jobs 54236685 and 54237120 for the Oracle audit and precise candidate distance export, 54237131 for calibration and matched evaluation, and 54237826 for visual review. All four jobs completed. No acquisition, Model A or B model fitting, surface completion, reserved-partition access or Phase 2 work occurred.

### 3.5 Files

`review/reconstruction.html`, `review/*_assignments.png` and `review/risk_coverage.png`.
