# Learned Sacrum-to-group association

[Shared training and held evaluation](../local_correction/fitting.py)

Both association fits start from measured Sacrum and candidate groups in the same five anatomy folds. Features include local geometry, B-mode context, support and the candidate's relationship to Sacrum. Fitting targets supervise the qualified caudal group. The joint arm additionally learns a bounded correction to the measured anchor. Predictions can abstain and retain the incumbent assignment. Absolute levels follow measured Sacrum and relative group order. Measured points, SAP membership and geometric side stay fixed.
