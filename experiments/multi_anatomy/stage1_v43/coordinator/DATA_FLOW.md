# SonoFormer observation flow

```mermaid
flowchart LR
    A[Calibrated images and measured probe poses] --> B[Wide image features and depth/no-return probabilities]
    B --> C[Distinct candidate depths and omitted probability mass]
    C --> D[Physical points and weighted sparse voxel interpolation]
    D --> E[Local evidence and distributed sweep context]
    E --> F[Validity, beam offset, part, grouping and Sacrum association]
    B --> G[Same Wide 2D path when tracking is unavailable]
    F --> H[Rescore original beams including no-return]
    H --> I[Fuse accepted measured points]
    I --> J[Geometric laterality, exclusive SAP and anonymous groups]
    J --> K[Measured Sacrum ordering or abstention]
    K --> L[Sealed predictions]
    G --> L
    R[Independent evaluator reference] --> M[Fixed physical scoring]
    L --> M
```

The full depth distribution receives qualified image supervision. Fit-only simulator reference labels supervise the anatomy losses. Real surface supervision assigns probability mass to annotated depths and treats unmarked rays as unknown. Agreement with fixed references is computed after sealing the actor output.

The hybrid pools depth-specific features and probability within the selected windows. F receives anatomy gradients through the pooling and interpolation weights. G removes those paths at the Wide outputs and retains direct surface training. Hard candidate indices, voxel keys and final numbering remain discrete.
