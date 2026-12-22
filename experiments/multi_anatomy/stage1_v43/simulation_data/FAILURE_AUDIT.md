# V43 simulator anatomy failure audit

This read-only diagnosis uses fold 0 fitting data and the seed 43043
training receipts. It uses no calibration or outer-test labels. The
original labels, fits, scoring rules, and scheduler jobs were preserved.

## Semantic supervision and collapse

The executed loss codes TP, SAP, SP and Sacrum as classes 0–3. Class 4
covers valid nominated depths on confirmed NONE rays and nominations more
than 1 mm from the qualified positive depth on a known ray. Unknown rays
and near-surface nominations with unqualified semantic evidence are masked.
The loss averages the qualified candidates uniformly. The actor takes
the argmax over all five classes before anatomical grouping.
[Candidate loss](../hybrid/losses.py#L91-L112)
[Actor decoding](../simulation/score.py#L249-L265)

In the 640 actual matched training windows, the original per-ray labels
provided these exposures before candidate selection.

| Fitting label | Ray exposures | Windows without a qualified ray of this part |
| --- | ---: | ---: |
| POSITIVE depth | 877,563 | |
| NONE | 493,838 | |
| Unknown | 164,599 | |
| TP | 81,040 | 117 |
| SAP | 12,276 | 357 |
| SP | 30,124 | 496 |
| Sacrum | 319,726 | 14 |

The exact peak selector and semantic mask gave the following label counts
on four uniformly spaced frames per fitting anatomy (104 frames, 26
anatomies), using the frozen starting Wide checkpoint.

| Candidate set | TP | SAP | SP | Sacrum | Background |
| --- | ---: | ---: | ---: | ---: | ---: |
| K=1 | 849 | 67 | 83 | 3,020 | 7,505 (65.1%) |
| K=3 | 905 | 69 | 87 | 3,325 | 35,009 (88.9%) |

The three-peak loss exposes more bone hypotheses alongside a much larger
number of background targets. In the first actual four-window fitting
batch, the selected B head emitted Sacrum or background for every admitted
point. Selected C and F emitted background for every admitted point.
In a separate fitting-only stress check, one window was chosen per
semantic class to enrich qualified labels. The four windows contained
797, 200, 782 and 2,269 qualified candidate targets for TP, SAP, SP and
Sacrum respectively. Selected F labeled all 5,566 admitted candidates as
background. A diagnostic re-ranking restricted to classes 0–3 assigned
all qualified TP, SAP and SP candidates to Sacrum. That re-ranking was not
used to score a model.

## Physical labels and geometry

The projected qualified rays and original fixed-bin references agreed
on the part codes at 2 mm. Across the 26 fitting anatomies, reference bins
and same-part nearest matches were TP 7,697/7,665, SAP 2,914/2,840,
SP 5,948/5,926 and Sacrum 32,768/32,414. The respective missing
correspondence counts were 32, 74, 22 and 351. The remaining three Sacrum
references matched a TP ray. No TP, SAP or SP reference matched a
different semantic code. This checks the actual prepared targets in world
coordinates. The fitted heads already failed to emit lumbar parts on their
own fitting observations. [Preparation](prepare.py#L117-L137)

In the actor's measured frame, L1 was cranial to L5 in all 24 fitting
anatomies with both levels observed. The geometric right coordinate of the
right group exceeded the left group in all 48 available TP/SAP bilateral
comparisons. These checks establish the tested sign conventions and do
not validate the grouping or numbering decoder.
[Measured frame](../simulation/score.py#L61-L67)

## Confirmed Sacrum association defect

The source registration codes L5 as 27 through L1 as 31. The historical
reference emits `owner=32−code`, and the V43 cache copies that value.
Therefore L5 is 5 and L1 is 1. The executed association loss used
`owner==1`, which selects L1 as the positive target. The correct condition
for this label space is `owner==5`. The simultaneous anonymous same-group
objective relies on equality and adjacent differences, so this orientation
error specifically changes the Sacrum attachment objective.
[Source code map](../../../../workflows/multi_anatomy/stage1_landmark_v4_audit.py#L20)
[Historical encoding](../../../../workflows/multi_anatomy/stage1_landmark_v7_study.py#L129-L139)
[Cache transfer](prepare.py#L131-L137)
[Executed attachment loss](../hybrid/losses.py#L55-L71)

At the loss's 40 mm cutoff, 3,369/3,506 fixed L5 reference observations
were within range of a Sacrum reference, and all 26 fitting anatomies
contributed a nearby L5 observation. For L1 the corresponding count was
0/1,540 across the same 26 anatomies. This fixed-reference check provides
physical evidence for the reversed attachment target. It does not count
the model's actual sampled candidate pairs in each training window.

The semantic collapse is present before grouping or attachment. The
background-dominated objective and the failure to distinguish the
qualified lumbar classes are consistent with its observed behavior.
The confirmed anchor error prevents the original fits from testing the
intended L5 attachment objective. A corrected training run would be
required to measure how much either change could recover. No correction
or new training was executed in this audit.
