# SonoFormer hybrid

The Wide CNN keeps its existing depth and NONE readouts. The hybrid uses its eight decoder features per image location and its full depth probability distribution to preserve competing measurements along each ray. A caller with missing calibration receives the original masked Wide categorical output.

```mermaid
flowchart LR
    A[B-mode window] --> W[Wide CNN]
    W --> P[Full depth distribution and NONE]
    P --> T[Distinct peaks and soft depth windows]
    W --> T
    C[Calibrated image grid and executed probe poses] --> V
    T --> V[Probability-weighted sparse voxels]
    V --> L[Local spatial context]
    L --> G[Distributed region context]
    G --> H[Candidate evidence and part, relation, anchor scores]
    H --> R[Renormalized depth and NONE probabilities]
    R --> O[Accepted measured beams]
    P --> U[Wide fallback for missing pose]
```

One forward call processes a tracked frame window with a common physical coordinate system. The basis matrix stores the lateral, elevational and depth axes in its columns. The simulator grid uses 0.5 mm spacing, column 75 as the lateral origin and row 0 as the depth origin. Projections use the measured basis and origin. Spatial features use the first observed probe origin as a shared translation reference. Candidate source indices remain in frame order.

The detector selects at most three local maxima independently in each beam, suppressing locations within 1 mm of a stronger peak. Soft pooled candidate depth and features come from a five-bin window. Overlapping windows assign each valid bin once. The head adjusts the probability mass of each candidate window and NONE, retaining bins outside the windows during renormalization. Bounded axial offsets refine the accepted point along its measured ray. Acceptance thresholds belong to the experiment protocol.

Sparse trilinear weights carry continuous coordinate and feature gradients inside each lattice cell. The lattice cell indices and hard peak indices are discrete. Sparse pooling caps the mass from any one view identifier at a voxel. Repeated observations with the same identifier do not count as new independent support. Local attention uses up to 16 occupied neighboring vertices, while global attention uses no more than 128 region tokens for the supplied window. The data loader governs sweep coverage. Matrix products over all raw candidates are unnecessary.

Arm B restricts the context to one depth candidate. C adds up to three candidates. D removes image features at candidate encoding. E replaces normalized attention weights with neighborhood means and retains the same learned parameter count as C. F and G share identical numerical forward computations. G stops anatomy gradients at CNN depth logits and image features, while the full-depth surface loss still updates the detector. In F, the same anatomical losses can update both outputs through soft windows. The supervision masks govern part, relation and anchor losses. Real annotation sets supervise the probability of one of the marked depths. Unmarked rays supply no negative target.

`simulation_losses` returns four primary terms named `surface`, `part`, `relation` and `anchor`. The surface term averages full raw and corrected depth likelihood and includes 0.25 each of candidate validity and local depth error. The other returned terms named `validity` and `depth` report these components separately. Add only the four primary losses. The windows and refiner operate on measured rays. The trained relation outputs do not themselves assign absolute vertebral identities. Final grouping, geometric laterality, exclusive SAP assignment and Sacrum-dependent numbering are handled by the downstream decoder.

Run the tensor checks from the experiment worktree with the SonoGym environment active.

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
  python -m unittest experiments.multi_anatomy.stage1_v43.hybrid.test_hybrid
```

