# V45 SonoFormer-Mask

Anonymous set masks on the fixed V44/V44.1 expanded roster. Ground-truth Hungarian
matching appears only in the supervised objective and evaluator. Inference emits
five slots at most, suppresses empty masks, and assigns vertices by a single
masked argmax. The output retains every measured vertex and its identity.
Numbering uses the observed Sacrum and fitting-only physical spacing. Missing
slots can remain empty. Unsupported absolute positions abstain.

One shared F7 observation bank underlies A/B/C in every outer fold. F7 fitting
excludes each prediction anatomy. For each nested E2 fitting case, all ancestors
exclude its inner block, including the F7 models that produced J-Long fitting
observations. Existing full F7 fits are reused only after role/hash checks.
J-Long's source algorithm, masked loss, optimizer, decoder and E2 fill are
retained. New detector exclusion and changed fitting geometry mean a comparison
with V44.1 measures their combined change.

B uses point features and pooled scene context. C uses three decoder layers
with cross-attention to at most 8192 spatial tokens and five communicating
queries. Both predict full vertex masks and part logits. There is no geometric
clustering or candidate ranking in either mask arm. Probability and no-object
are explicit. Unmatched-query presence remains unknown when observation labels
do not establish anatomical absence; empty membership is trained only on known
vertices. Unknown points supply no negative supervision.

Run within the checked-in HiPerGator environment using job.sh. Each allocation
uses one L4/two CPUs. Two dependent chains cap the whole campaign at two L4/four
CPUs, with retries in the same chains. Private artifacts use umask 077.

    sbatch experiments/multi_anatomy/stage1_v45/job.sh prepare 0
    sbatch experiments/multi_anatomy/stage1_v45/job.sh test_model
    sbatch experiments/multi_anatomy/stage1_v45/job.sh pipeline 0

Only submit following the coordinator dependencies, after verification passes.
Runtime source, schedules, masks and outcomes are tracked under the private
artifact directory. Release only aggregate scores and synthetic/simulation
figures. The twelve reserved anatomies remain sealed.
