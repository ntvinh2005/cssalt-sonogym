# V15.2 per-anatomy results

These are the seven held anatomies of one archived D28 fold. The cutoff is 0.35 for both arms. Supported recall uses every qualified positive frame as the denominator. An unavailable C2 context window contributes no detection. A dash indicates no denominator or no accepted anatomy-level center.

## Recognition and 3D center

| Anatomy | C1 inferred | C2 inferred / archive | C1 supported recall | C2 supported recall | C1 center error, mm | C2 center error, mm |
|---|---:|---:|---:|---:|---:|---:|
| s0461 | 905 | 807/905 | 40/41 | 37/41 | 5.37 | 5.18 |
| s0703 | 902 | 796/902 | 41/66 | 46/66 | — | — |
| s0878 | 882 | 732/882 | 25/33 | 12/33 | 1.72 | 10.27 |
| s1029 | 461 | 364/461 | — | — | — | — |
| s1391 | 542 | 390/542 | 20/24 | 16/24 | 22.12 | 22.35 |
| s1400 | 907 | 819/907 | 58/73 | 55/73 | 3.10 | 3.00 |
| s1403 | 911 | 835/911 | 67/70 | 62/70 | 2.92 | 6.56 |

## Numbering

The B2 (C1) and B3 (C2) columns show diagnostic U3 with a 5 mm longitudinal radius. The 0 and 2 mm radii yield the same maps. Every setting under U2 returns B0. The extent-matched and original ideal oracles under U3 return the same maps as B2 and B3.

| Anatomy | Qualified points | B0 correct | B2 correct | B3 correct | Completed candidate ceiling | Strict structures B0 → U3 | A1 labels gained / damaged |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0461 | 1013 | 989 | 989 | 989 | 989 | 20 → 20 / 21 | 0 / 0 |
| s0703 | 1575 | 1468 | 1468 | 1468 | 1556 | 20 → 20 / 21 | 0 / 0 |
| s0878 | 1208 | 1102 | 1102 | 1102 | 1206 | 16 → 16 / 17 | 0 / 0 |
| s1029 | 561 | 543 | 543 | 543 | 543 | 9 → 9 / 9 | 0 / 0 |
| s1391 | 885 | 0 | 884 | 884 | 884 | 0 → 11 / 11 | 884 / 0 |
| s1400 | 1614 | 1516 | 1516 | 1516 | 1600 | 19 → 19 / 20 | 0 / 0 |
| s1403 | 1516 | 1477 | 1477 | 1477 | 1477 | 21 → 21 / 22 | 0 / 0 |
| **Total** | **8,372** | **7,095** | **7,979** | **7,979** | **8,255** | **105 → 116 / 121** | **884 / 0** |
