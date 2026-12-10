# V15.5 review

1. Read the V15.5 report and `development.json` for the fixed-inventory experiment and its stopping decision.
2. Open `anatomy_heatmap.png`. The panels distinguish archived emitted maps, diagnostic top-ranked maps and evaluator ceilings across 44 anatomies.
3. Start with `review/evaluator/s1405_B1_identity.png` to see 13 anonymous groups formed from four physical transitions. Compare the B2 panel and its paired compatibility matrices. Each colored segment joins two local observed margins.
4. Open the measured map panels for s1123, s1372, s1405, s1233 and s1391. s1233 shows the archived 844-point expanded-search S2 emission, and s1391 shows the exact 884-point C1/U3 recovery.
5. `anonymous/` contains the frozen candidate assignments, anonymous observations and score receipts. `identity_evaluator/` contains the identity-correct diagnostic. Qualified correctness and the union ceiling are available in the evaluator tables and arrays. Original XYZ, memberships and vertex indices are included with the measured maps.
6. Read `stress_summary.csv` and `cohort_metrics.csv` for robustness and preservation. Verify the extracted package with `sha256sum -c SHA256SUMS`.
