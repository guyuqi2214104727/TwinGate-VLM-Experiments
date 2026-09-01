# TwinGate: Virtaicloud to BSCloud Migration Runbook

## Isolation

- Destination project: `TwinGate-ICLR2027-Yuqi`.
- Destination working root: `/gemini/code/TwinGate-ICLR2027-Yuqi`.
- Legacy compatibility link: `/gemini/code/CURE-MU-ICASSP2027` -> destination root.
- Do not mount, overwrite, or reuse the three existing shared projects.

## Required migration layers

1. **Code and controlled data**: local archive generated from `twinlock_vlm/`.
2. **Original outputs/checkpoints**: must be recovered from the old persistent volume or the 2026-08-19 saved image; local files do not contain these.
3. **Base models**: re-download from ModelScope/Hugging Face into `hf_cache/`; do not transfer a partial cache.
4. **Environment**: recreate from `requirements.migration.txt`, then freeze exact versions and GPU metadata.
5. **Audit**: run SHA-256 verification before any new experiment.

## Resume order

1. Confirm old result JSON and checkpoint inventory.
2. Recover/verify E49 output if it exists; do not rerun blindly.
3. Run a zero-cost data audit and Python import check.
4. Run E0/E36 no-op interface smoke tests.
5. Resume the frozen queue: E49 -> multi-identity statistics -> Cedar -> full attack matrix -> full ablation -> fair baselines -> final audit.

## No-clobber rule

All new runs receive a new timestamped output directory. Original JSON, logs, and checkpoints are read-only evidence and are never overwritten.
