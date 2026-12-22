# V43 simulator preparation receipt

The simulator qualification completed before any new outer scoring. Slurm
job 56252910 completed with exit code 0 after 376 seconds. The job used two
allocated CPUs, 357.353 seconds of accounted CPU time and 714,212 KiB peak
batch RSS. It requested zero GPUs. The private aggregate receipt is
`artifacts/stage1-v43/simulation_data/prepare_summary.json` with SHA-256
`73838ce172920747c3ecb6108abcb140cc49c52c9ae3a3e746d27292d7712c81`.

| Qualified dataset quantity | Count |
| --- | ---: |
| Anatomies | 44 |
| Tracked image frames | 37,405 |
| Rays | 5,610,750 |
| Positive-reference depth rays | 3,498,625 |
| NONE rays | 1,493,330 |
| Unknown rays | 618,795 |
| Rays with qualified semantic part | 1,764,446 |
| Rays with qualified anonymous lumbar ownership | 473,054 |
| TP rays | 269,763 |
| SAP rays | 51,166 |
| SP rays | 152,125 |
| Sacrum rays | 1,291,392 |

The runtime projection exactly reproduced all 3,408,986 archived raw returns
and 475,360 archived representatives at 1.5 mm fusion. The maximum difference
was 0 mm. All 44 label caches contain checksum-bound frame keys. Four isolated
data tests passed. A prepared fitting window contained 16 unique finite
frames spanning seven independent lane groups. The executed hybrid selector
suppressed a competing peak exactly 1 mm from its first selection and
retained the farther candidate.

The 28 studies of the starting checkpoint and the 44 tracked anatomies
had no common CT SHA-256 or canonical L5 fingerprint. Each tracked study
had distinct labels, subregion volumes, R1/R2 derivations, image hashes and
pose hashes. The twelve reserved records remained metadata-only. No source
patient linkage was available to exclude aliases across different CT studies.

Across all 37,405 frames the maximum basis orthonormality error was
1.23e-15, the determinant ranged from 0.9999999999999988 to
1.000000000000001 and anatomies spanned 8 to 15 independent scan lanes.
