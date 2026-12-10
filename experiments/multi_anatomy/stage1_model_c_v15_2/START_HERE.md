# Model C V15.2 review

This is a detector-level anatomy-held-out pilot using archived simulator B-mode scans. The gold L5 and cyan S1 points mark two posterior cortical margins of a geometry-derived proxy. The reference does not establish a clinically validated transition annotation.

1. Open the report and the compact per-anatomy table under `docs/research`. The numerical tables at the root cover every held anatomy, both models, and every prespecified numbering arm.
2. Open `review/fitting_annotations.png` for the original images, target locations, paired Model A echoes, neighboring stations, L4–L5 comparators, and ambiguous frames inspected before training.
3. Start the held review with `review/images/s1391_sequence_predictions.png`. The left column is the original B-mode image. Compare the C1 and C2 overlays in the other columns. A high score can coexist with an incorrectly placed margin. Low or absent heatmaps are also informative. Open the corresponding `_evaluator.png` separately for geometry-derived targets. Other pairs of panels include supported detections, missed detections, hard negatives, and ambiguous examples where present.
4. Open `review/s1391_predicted_3d.png` for the projected observations and diagnostic longitudinal uncertainty radii. The two radii are assumed errors. A missing center means no landmark passed the frozen aggregation rules.
5. Open `review/maps/predictions.html` to review measured numbering. Choose an anatomy, select the anatomy color mode, and toggle the layers. B0 is A1. B2 and B3 are C1 and C2. A duplicate of A1 is suppressed in the viewer and retained in the exact-index NPZ. A separate `evaluator.html` adds the qualified reference and the oracle maps. U3 is a relaxed-support diagnostic.
6. Use `models/` for checkpoint and training receipts, `predictions/` for inference outputs, `actor/` for detector-only evidence and candidate decisions, and `annotations/` and `evaluator.json` for reference-based analysis. `public/` contains checksums and paths to the archived images and poses on HiPerGator. The full B-mode archives remain on HiPerGator. `SHA256SUMS` verifies the package contents.

Each frame in a sweep contributes an observation of the same anatomy. Several adjacent detections are not evidence from several independent subjects.
