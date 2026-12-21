# V40-E Controlled integration

Preserve the original measured coordinates and fixed V34 references when testing structure and anchor changes. Real surface detection is evaluated separately from simulated anatomical identity.

## Result

| Simulation arm | Correct / 28,138 | Gains / damage vs V34 |
|---|---:|---:|
| E0 V34 | 23,272 | 0 / 0 |
| E1 V39 local evidence and geometric side | 23,320 | 48 / 0 |
| E4 C2R centers, geometric anchor, incumbent fallback | 20,342 | 1,113 / 4,043 |
| E5 Learned transition anchor, old grouping, fallback | 22,912 | 0 / 360 |
| E6 C2R centers and learned transition anchor, fallback | 20,457 | 734 / 3,549 |
| Residual correction reassociation, old groups | 23,054 | 605 / 823 |

## 1. Does combining learned anchor and grouping evidence improve joint accuracy?

**Criterion.** Positive paired joint gain on the same fixed bins, followed by all historical preservation safeguards.

### 1.1 Method

Assign TP, SAP and SP vertices to anonymous predicted centers and optional predicted boundary cuts. Require qualified measured anchor and adjacent-group association before numbering. Estimate relative gap spacing on fitting anatomies only. Keep the original V34 grouping as the relative-group control for E5. Seal actor outputs before scoring on the fixed domain. Compare both strict and incumbent-fallback arms.

### 1.2 Setup

| Input | Identifier |
|---|---|
| CPU jobs | 56193959 and 56195210 |
| Actor | Sealed V34 geometry and V40-C/D cross-fitted predictions |
| Reference | V17, 44 cases, 28,138 lumbar and 82,788 full bins at 2 mm |
| Statistics | 10,000 paired anatomy resamples, seed 40211 |

```bash
sbatch experiments/multi_anatomy/stage1_v40/integration/simulation.sbatch
sbatch experiments/multi_anatomy/stage1_v40/integration/simulation.sbatch revision
```

### 1.3 Results

E4 C2R centers loses 10.41 pp [−15.45, −5.36]. E6 C2R centers loses 10.00 pp [−14.18, −6.15]. In the matched C2R substitution, the learned anchor adds 115 joint bins while E6 remains below V34. E5 starts from the stronger V34 groups and loses 1.28 pp [−4.05, 0.00]. All arms retain the same fixed-domain measured support.

**Verdict.** No replacement meets the 85% milestone or preservation requirements.

### 1.4 Reading it

- Improved center and boundary detection is insufficient for correct groups and absolute numbers.
- V34 official repair uses the frozen measured vertex identities in its incumbent and donor maps. It cannot simply score changed clouds with the old labels.
- E7 composition across nine real outer folds decreases F1 vs A3 alone by 6.57 pp robot and 7.35 pp handheld, despite positive results for B2.3 with the frozen detector input. See the verifier report for full subject-level scope and ambiguity constraints.

### 1.5 Files

| File | Contents |
|---|---|
| [Summary](evidence/summary.json) | Fixed and native counts, gains, damage and uncertainty |
| [Historical E0/E1](evidence/historical_controls.json) | Matched archived evaluations |
| `artifacts/stage1-v40/integration_revision/spacing_by_fold.json` | Fitting-only physical prior |
| [Preservation](evidence/preservation_summary.json) | Aggregate historical comparators by domain and cohort |
