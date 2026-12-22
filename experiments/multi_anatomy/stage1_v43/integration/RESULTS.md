# V43 restricted retrospective results

Slurm 56279107 completed with exit code 0 after 194 seconds. It used
one L4 (0.0539 allocated GPU-hours), two CPUs (0.1078 allocated CPU-hours),
166.769 seconds of accounted CPU time, and 3,091,624 KiB peak batch RSS.
All nine paired human roles completed. The sealed trained fits had identical
paired fitting traces and excluded every evaluated simulator anatomy
from fitting and validation. The full retrospective comparison was
ineligible because other historical retrospective anatomies entered
per-model simulator fitting or validation.

The surface comparison covers 22 role-by-anatomy cells across 12 anatomies,
using 96 frames per cell. The P2 comparison covers seven anatomies across
human slots 0, 4 and 8 and uses all tracked frames. The restricted P2
denominators are 4,827 lumbar bins and 14,847 full-domain bins. V4 A
historical parity remained 4,956/7,548 on its separate full 12-case scope.

| Model | Surface F1 at 1 mm, cutoff .45 | Surface F1 at real-selected cutoff | P2 lumbar, cutoff .45 | P2 lumbar at real-selected cutoff |
| --- | ---: | ---: | ---: | ---: |
| V4 Arm A | 98.62% | 98.62% | 3,146 | 3,146 |
| V41 Wide scratch .0003 | 32.18% | 12.14% | 2,043 | 76 |
| V41 Wide scratch .001 | 38.12% | 19.28% | 1,837 | 4 |
| V41 Wide replay | 98.21% | 97.57% | 3,056 | 3,069 |
| V43 Wide replay | 84.71% | 44.19% | 2,149 | 683 |
| V43 Mixed F | 84.69% | 62.10% | 2,258 | 894 |

Surface scores average role repeats within each anatomy before averaging
anatomies. At cutoff .45, Mixed F and Wide differ by −0.02 percentage
points (95% paired interval −0.68 to +0.63). Mixed F minus V4 A is
−13.92 points (−17.15 to −11.66). At the real-selected cutoff,
Mixed F raises simulator surface F1 by 17.91 points (+13.00 to +22.92)
over V43 Wide. Precision changes from 98.25% to 97.80% and recall from
29.59% to 46.21%. Compared with V4 A, surface F1 still falls
36.52 points (−40.52 to −32.83). These are comparisons within the
restricted retrospective scope.

P2 at cutoff .45 recovers 738 lumbar bins and damages 629 that matched
Wide previously assigned correctly. It retains 1,520/2,149 of those bins.
The pooled difference is +109 bins (+2.26 points). The anatomy-macro
difference is −0.31 points (95% paired interval −32.49 to +29.84).
Mixed F gains 464 and damages 1,352 against V4 A, retaining 1,794/3,146
earlier correct bins. Full-domain pooled P2 correctness is
11,201/14,847 for Mixed F, 11,055/14,847 for Wide, and 12,846/14,847
for V4 A.

| Disjoint P2 lumbar count at .45 | V4 A | V43 Wide | V43 Mixed F |
| --- | ---: | ---: | ---: |
| Correct joint | 3,146 | 2,149 | 2,258 |
| Missing measured correspondence | 20 | 692 | 849 |
| Wrong part | 257 | 273 | 276 |
| Wrong side after correct part | 624 | 634 | 647 |
| Wrong numbered level after correct part and side | 653 | 832 | 709 |
| Unnumbered after correct part and side | 127 | 247 | 88 |

At cutoff .45, Mixed F's loss of measured correspondence explains 829
of the 888 net lost bins relative to V4 A. It reduces the two numbering
failure counts relative to matched Wide by 282 bins, with 157 more
missing correspondences. Each row of the disjoint error accounting is
computed from sealed predictions with the 2 mm matching rule.

Calibration chosen on real subjects reduces P2 lumbar correctness to
894/4,827 for Mixed F and 683/4,827 for Wide. Relative to Wide, Mixed F
recovers 491 and damages 280. Its anatomy-macro difference is +5.58 points
(−6.02 to +16.19). With the real-selected cutoff it misses 2,343 lumbar
bins, compared with 849 at cutoff .45. The retrospective evidence does
not support replacing the frozen simulation policy.

Private aggregate receipt SHA-256
`d7cf83a46fcf5449565a449ce843b52f80367a19efeb9124fc5db289e61bc001`.
The actor and per-case scoring receipts remain in ignored storage. Use
`runtime.sh breakdown` to reproduce the error accounting.
