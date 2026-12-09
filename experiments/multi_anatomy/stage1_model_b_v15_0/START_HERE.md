# Review the V15.0 L5–S1 study

1. Open `review/index.html` in a local browser. Start with **s1391 frame 420**, **s1267 frame 460**, and **s1123 frame 295**. Open **B-mode only** before looking at the four-panel figure.
2. Look for a longer bright bone echo next to a shorter arch or edge. Check whether both remain discernible in the nearby frames below the main image. A dark space alone is insufficient evidence. On **s1123 frame 295**, look near the bottom of the image for the weak echoes.
3. Compare **s1391 frame 401** and **s1267 frame 511** under the L4–L5 links. Ordinary lumbar gaps can look similar to the target. **s1391 frame 353** shows how an image can pass near the reference region while showing insufficient evidence on the S1 side. **s1029 frame 459** shows a scan without a qualified transition view.
4. In the reference panel, blue marks Sacrum, green marks S1, amber marks L5, and lavender marks L4. The white segments indicate estimated opposing edges of neighboring cortical surfaces. They are evaluator geometry. Orange markers in the separate Model A panel are the archived echo predictions.
5. Open `review/numbering_evaluator.html` to compare the same measured 3D vertices before and after the oracle. **A1** is the frozen map. **O1** uses the reference-derived posterior transition region in the verification rule. **O3** selects the best existing candidate using evaluator labels and serves as a ceiling. Read the report before interpreting any difference as detector performance.

Use `per_anatomy.csv` for exact case counts. `observability/<anatomy>/inventory.json` records each tested frame, including station, lane, timestamp and calibrated pose. The original pixel arrays for the review frames are preserved in the corresponding `evaluator_review.npz`. The measured numbering NPZs preserve the original XYZ, vertex indices and memberships.

All examples come from archived simulator sessions. The selected visual assessments are provisional and use reference overlays. Clinical validation remains `NOT_ESTABLISHED`.
