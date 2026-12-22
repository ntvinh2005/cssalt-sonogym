# V43 matched retrospective simulation transfer

The original V42 P2 baseline reproduced at **4,956 / 7,548** lumbar bins
by reading its sealed predictions and recomputing the fixed-domain score.
The original 12-anatomy cohort is ineligible as a complete V43 comparison.
Each V43 human LOSO slot uses simulator fold `slot % 5`. Several historical
retrospective anatomies entered each corresponding simulator fit or
validation role. Their V43 predictions cannot support a held-out claim.

| Simulator fold | Historical retrospective anatomies in fitting | In validation | In outer test |
| --- | ---: | ---: | ---: |
| 0 | 8 | 2 | 2 |
| 1 | 7 | 3 | 2 |
| 2 | 6 | 3 | 3 |
| 3 | 7 | 2 | 3 |
| 4 | 8 | 2 | 2 |

The predeclared restricted comparison retains only the intersection with
the corresponding simulator outer role. All nine human roles permit
22 paired surface role-by-anatomy cells and cover 12 unique anatomies.
Historical P2 human slots 0, 4 and 8 permit 2, 2 and 3 cells respectively
and cover seven unique anatomies. V4 A scores **3,146 / 4,827** on that
restricted P2 scope. Final restricted comparison counts depend on
completed paired V43 checkpoints.

The evaluator verifies complete human fitting, calibration and test
identities, the simulator fit roster, a common training trace, weights,
source frames, the calibrated coordinates and historical prediction hashes.
The two V41 scratch schedules and V41 replay are separate archived
controls. The V41 replay sim bank uses V4 fit-28, disjoint from this
historical retrospective cohort.

The surface comparison retains the exact 96-frame sampler and directional
surface metric. P2 processes all acquired frames, using the same measured
beam lattice for both detectors and the historical 1.5 mm fusion and
2 mm fixed-domain correspondence. Mixed F preserves its tracked spatial
inference before returning an integer-lattice depth for this P2 comparison.
This matches the projection contract of the archived controls. Fixed 0.45
and real-selected cutoffs remain separate. Part labels and 3D reference
geometry enter the evaluator only. The CPU parity audit and two integration
unit tests passed.

```bash
bash experiments/multi_anatomy/stage1_v43/integration/runtime.sh test
bash experiments/multi_anatomy/stage1_v43/integration/runtime.sh audit
```

The coordinator submits `retrospective.sbatch` within the authorized
lanes after fitting and identity-matched scoring. Raw predictions,
identity-bearing rows and exact runtime paths remain under ignored
`artifacts/stage1-v43/integration`. The historical baseline audit SHA-256
is `be57e673a0c5f7d229c4509cb5c7cb66f58b62ccfa6d0293b8a5c33adc5dd798`.
