# Model A V4 anatomy scaling and acoustic diversity

V4 tests a 2 × 2 factorial with 28 versus 56 training anatomies and baseline versus enhanced acoustics. A and C use the complete V3 28-anatomy fitting set. B and D add 28 eligible anatomies while keeping the original 16 evaluation anatomies out of training. The historical A2 and V3 CONTROL remain separate fixed comparators.

## Anatomy source and coverage

Use the verified TotalSegmentator v2.0.1 archive family. The original subset is protected in full. Source candidates come from the broader public release and are ranked by a fixed SHA-256 key within metadata strata before capture. Exclude documented project subjects, protected anatomy, exact CT aliases and canonical L5 mask matches. Screen L1–S1, sacrum, reference lattices, posterior skin, and native orientation before staging an anatomy. Candidate CT and segmentation archive members are read by validated HTTPS range and checked by ZIP CRC plus local SHA-256. The full archive MD5 is unavailable under selective transfer. The release provides scan IDs and metadata with no cross-institution patient linkage. Near-duplicate acquisitions and unknown patient aliases remain a limitation.

Reserve 36 training-candidate slots and eight independent evaluation slots. Select the first 28 training candidates meeting the frozen capture gate in cohort order. Preserve separate independent candidate slots if a valid sweep is unavailable. Reuse the same converted 1.5 mm anatomy grid, locked Stage 1 raster footprint, synchronized robot collector and original geometry checks as V3. Require at least 480 valid raster frames and 12 observed lanes before a new anatomy enters any bank. Report actual usable frames rather than cutting a raster to an imposed count.

## Physics and labeling

Two additional views are stored per original pose. Four contiguous groups of archived raster lanes each share two seeded spatial speckle volumes. Each fitting anatomy receives eight independent four-dimensional Latin hypercube coefficient profiles, with one sample in every stratum of each marginal. Write the per-pose profile assignment and exact realized profiles. Apply equivalent profiles and speckle fields at the same original poses for the matched base and enhanced conditions. BASE fixes all acoustic coefficients. C and D vary the four coefficients below. All other reflection, scattering, convolution and labeling code is shared. Hold out a disjoint profile seed and test combinations near the range endpoints.

| Acoustic parameter | Fitting interval |
| --- | --- |
| TGC beta | 0.10–0.30 |
| TGC edge | 0.00–0.15 |
| Reflection sx | 1.5–3.5 |
| Reflection sy | 1.5–3.5 |

Keep the 11 × 11 reflection kernel and existing physical spacing. Rebuild the cached kernel from the released SonoGym function upon changing its parameters. The released kernel is unnormalized, so changing reflection widths changes energy as well as support. This coupling is part of the intervention. The isolated pilot verifies symmetry, finite energy, half-peak support, visibility, and the fixed NONE mask. The combined condition must pass the same gate. Visible echo supervision is computed on every rendered image using the existing geometric first-interface and cortical-peak contract. Depth-band means, local contrast, width and shadow proxies, spatial speckle differences, POSITIVE/NONE/IGNORE counts and image comparisons are recorded.

The optional neural renderer uses the published CT-to-US pix2pix checkpoint and its released histogram samples. The SonoGym authors report pretraining on acquired ultrasound and CT from seven ex vivo spine specimens. It is not a simulation-only comparator. Its images are regenerated and relabeled for the pilot along the same replay geometry. A predeclared minimum positive-label retention of 65% of replay baseline on every pilot anatomy is required for any mixed-renderer fit or scored robustness arm. No Cavalcanti training or tuning is admitted.

## Fitting and selection

Use the unchanged V3 A2 architecture, masked categorical loss, percentile normalization, AdamW, batch size 16, initialization seed 164025, and 0.001 learning rate halved after epoch 12. Each matched arm uses 23,942 anatomy-balanced exposures per epoch, exactly half original images and half paired replays, giving 430,956 exposures and 26,946 optimizer attempts. Deterministic quota rounding and shuffled cycles allocate samples to each anatomy. Matching refers to attempts and image exposures. The original AMP mechanism may cause a different number of successful updates.

Re-fit Arm A. The V4 BASE condition uses coherent multi-field replay and replaces the prior full-bank order with an anatomy-balanced schedule. Keep V3 CONTROL for historical comparison. Once the matched fits complete, compare A–D on the already exposed historical simulation evaluation anatomies. Select the stronger expanded recipe B or D by combined-stress anatomy-macro F1 subject to no more than one percentage point clean F1 loss relative to historical A2. Ties select B. Freeze the choice and run a fresh 18-epoch expanded fit if eligible. The full fit uses one exposure per valid expanded pose per epoch, with replay proportions balanced over the fit.

## Evaluation

Use threshold 0.45 and the existing nearest-surface scorer and 1.5 mm voxel fusion. Preserve separate historical and independent simulation results. Evaluate on clean, baseline replay, inherited unseen acoustic profiles, and held endpoint combinations. Report 0.5, 1, 2, 3 and 5 mm precision/recall/F1 and directional distance summaries, NONE false positives on established simulation negatives and annotation-support 3D precision and coverage.

Cavalcanti is a post-selection exploratory comparison on the same 16 previously inspected scan bundles, with 10 tracked scans eligible for 3D in the frozen study. Preserve the scanner geometry, confirmed frame scope, grouping and annotation support. Compare both historical A2 and V3 CONTROL as well as V4 Arm A. The point-estimate screen is a five-percentage-point improvement over historical A2 in perpendicular robotic F1 without more than one point of clean simulation loss. The effect estimates use paired bootstrap resampling over anatomy or subject. Factorial main effects average the relevant two paired contrasts. The interaction is D minus B minus C plus A.
