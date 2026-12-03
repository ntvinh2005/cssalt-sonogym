# Reproduce the provisional validation annotation records

These tools reproduce the two independent CT readings for the fixed validation partition. They preserve the original manually selected traces. The sealed campaign outputs remain the source of record, including the original file hashes and review timestamps.

Copy each reader directory into a separate new output location before running it. Set `SONOGYM_PACKAGES` to the verified Phase 3.1 patient package directory, `SONOGYM_PHASE31_SPLIT` to `experiments/multi_anatomy/phase31_v201_split.json`, and `SONOGYM_PHASE32_PROTOCOL` to the sealed Phase 3.2 annotation protocol. Use the SonoGym Python environment.

- Reader A runs `python inspect_ct.py` and then `python build_sealed.py` in its own directory.
- Reader B runs `python render.py`, `python export.py` and `python verify_and_render.py` in its own directory. The campaign receipt and checksums record the native images and extracted arrays used by the agreement gate.
- The s0461 boundary audit accepts explicit input and output paths. The campaign's `s0461-review/REPRODUCE.sh` records the command and source paths. Its 14-face shared patch is review evidence. The 3.00 mm gate remains binding.

Sources and derived CT or ultrasound images stay in the approved dataset and campaign storage.
