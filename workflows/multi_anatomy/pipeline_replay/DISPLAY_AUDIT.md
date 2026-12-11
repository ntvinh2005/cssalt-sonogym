# Pipeline Replay B-mode display

## Calibration and cause

The display is sourced from the archived 44-case Pipeline Replay. The simulator array shape is 200 rows by 150 columns. The recorded frame metadata specifies 0.5 mm spacing. The projection contract in `stage1_synchronization.py` uses the first row center as the world-space image origin and advances each row along the calibrated tool depth vector. For all 37,405 replay frames, projecting the difference between the public image origin and probe contact onto this vector gives 3.0 mm. The public camera pose and the displayed plane corners agree within 0.000001 mm.

Depth is measured from calibrated probe contact. A row center has depth `3.0 + 0.5 * row` mm. The sample centers span 0.30–10.25 cm. The pixel boundaries span 0.275–10.275 cm. The scale marks sample centers through `(row + 0.5) / height`, with centimeters as the displayed unit. The top of the raster represents 0.275 cm at its outside edge. The physical zero lies above the recorded image.

In the preceding deployment, `viewer.js` changed the trapezoid backing canvas from 150 × 200 to 300 × 200 and `viewer.css` maintained a 3:4 box with `object-fit: contain`. At s0513 frame 446, Chromium measured a 270 × 360 CSS-pixel box and a 360-pixel ruler, but the painted image was 270 × 180. Browser letterboxing put the outer rows at roughly 2.5 and 7.5 cm on the old ruler. The calibrated pose had the 3 mm depth offset regardless of display mode. Dark pixels in the recorded raster remain in the new display.

## Display transform

`scan_calibration.py` verifies the public raster dimensions, metadata checksums, replay synchronization, and projected image corners. It publishes a compact calibration sidecar. `scan-display.js` maps the raster and overlay to the same 3:4 physical box. A center at lateral pixel `column` is placed at `left + (column + 0.5) * rowWidth / rasterWidth`. The same row-dependent horizontal mapping is used for the trapezoid image and markers. The row coordinate in both modes is `row + 0.5`. The canvas backing resolution can change between modes independently of the physical display box. The direction and aspect in native mode follow the recorded raster. The trapezoid expands existing rows for display. No real beam geometry or patient metadata is inferred.

The narrower ruler gutter and responsive width let the same frame occupy 289.61 × 386.16 CSS pixels at 1440 × 1040. At a 390-pixel browser viewport, the raster measures 307.98 × 410.66 CSS pixels with its ruler and controls visible when the panel is in view. The 3D cloud remains unchanged. A separately composited marker canvas keeps source grayscale pixels intact even with markers enabled.

## Verification

Chromium exercised s0513, s0703, s1372, s1233 and s0344. Their raw scan backgrounds included weak echoes, bright shallow and deep echoes, and darker shadowed regions. The 390-pixel mobile test used device-pixel ratio 2 and the 1440-pixel desktop test used device-pixel ratio 1. Checks covered calibrated tick positions, common ruler and canvas bounds, native tile pixel equality, the three-depth grid, overlay isolation, frame synchronization, playback and pause, reverse scrubbing, case switching and all 44 catalog entries. Full before/after, native, trapezoid and marker-enabled screenshots are in the release's `verification/` directory.

Each selected case's initial, inspected and last display tiles match the frozen 8-bit grayscale conversion of the original public raster. The 1,020 scientific replay files match the original SHA-256 inventory. The fused representatives at the final scan frame match the archived clouds for all 44 cases. The catalog, pose and prediction payloads, checkpoints, anatomical methods, official results, V16.4 P2 and Model A V2 archives were preserved. No learned model inference or fusion change was required.

The retained research configuration is the archived Model A routing with V16.4 P2. The replay keeps its existing archived method selections, including A1, R2/G0, R2/H0, and experiment-specific layers where available. Clinical validation is not established.
