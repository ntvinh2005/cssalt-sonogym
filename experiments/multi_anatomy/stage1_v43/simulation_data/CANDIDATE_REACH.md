# V43 candidate-depth information on simulator fitting data

The fixed V42 Wide checkpoint proposed depths for 832 frames from 26
anatomies in V43 fold 0's fitting role. Every comparison used the same 32
uniformly spaced frames per anatomy. There were 76,396 positive reference
rays and 16,559 fixed lumbar bins across these anatomies. The fixed-bin
denominator covers their entire sweeps, while the measurement projected the
sampled frames.

| Candidate set | Same-ray hits at 1 mm | Nearest 2D hits at 1 mm | Candidates | Known NONE or wrong-depth nominations | Lumbar bins supported at 2 mm, using 2 mm fusion | Lumbar bins supported at 2 mm, using 1.5 mm fusion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Top 1 | 66,890 (87.56%) | 69,156 (90.52%) | 124,800 | 43,923 | 4,689 | 4,753 |
| Top 3 | 74,385 (97.37%) | 75,079 (98.28%) | 374,400 | 257,800 | 5,623 | 5,701 |
| Top 5 | 75,163 (98.39%) | 75,653 (99.03%) | 624,000 | 478,563 | 6,003 | 6,077 |
| Entire valid grid | 76,396 (100%) | 76,396 (100%) | 24,960,000 | 21,780,620 | 7,040 | 7,279 |

Top 1 omitted a viable same-ray option for 9,506 references. Top 3 exposed
7,495 of those references within 1 mm, or 78.84% of top-1 misses. Two additional
peaks exposed 778 more references. The 1,233 references missed by the top five
illustrate the limit of that candidate set. Adding peaks also raises
the number of known-NONE or wrong-depth nominations. Unknown-ray candidates
are excluded from this count. The mean posterior mass within 1 mm of the
qualified same-ray depth was 0.7017.

The operational top-1 gate at 0.45 produced 59,163 matched qualified rays
from 67,853 predictions on qualified rays, yielding pooled same-ray F1
82.03% on these sampled fitting data. Candidate reach places an upper bound
on what a selector could recover using those nominated depths. The dense
grid includes every reference pixel by construction. A matched 3D neighbor
indicates geometric support and carries no part, side or level credit.

The lightweight information audit supports retaining three peaks for the
matched hybrid experiments. The measured candidate duplication and incorrect
nomination counts make selector performance a separate question.

Slurm job 56255011 used one L4, two allocated CPUs, 113 seconds of wall
time, 103.962 seconds of accounted CPU time and 1,232,732 KiB batch peak RSS.
It completed with exit code 0. Submission using the aged-out 56252910
dependency was rejected before receiving a job ID. The successful submission
followed a fresh check that the preparation had completed and lane B was idle.
The private aggregate receipt
`artifacts/stage1-v43/simulation_data/candidate_reach/summary.json` has
SHA-256 `16ebbce49b82ddb195a8ffa2827fa891fa6e04a0af6e16562f1493e6b8f85202`.
The exact imported hybrid peak selector had SHA-256
`1ffe569fc9bc253d7aba1c5bc6dc6e858e2bc6b3365d733fa8eff5e3b69e02a0`.
