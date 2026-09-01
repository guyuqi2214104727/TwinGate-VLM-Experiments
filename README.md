# TwinGate VLM Experiments

Private research-code snapshot for the TwinGate multi-entry identity-access revocation experiments. The snapshot was exported from the active North Data Cloud workspace on 2026-09-02.

## Repository contents

- `twinlock_vlm/e*.py`: experiment training, evaluation, gate, ablation, and audit entry points.
- `twinlock_vlm/twingate_*.py`: shared data and projector/gating components.
- `twinlock_vlm/metrics.py` and `score_twingate_predictions.py`: deterministic evaluation utilities.
- `twinlock_vlm/paper_tables/`: frozen scoring/statistics protocol and table-building code.
- `twinlock_vlm/migration/`: environment bootstrap, dependency, and migration verification utilities.
- `twinlock_vlm/*.md`: experiment registry, status notes, and decision records.

## Intentionally excluded

This repository contains experiment **code and reproducibility metadata**, not the 47 GB workspace. The following are excluded to prevent accidental disclosure and oversized Git history:

- pretrained model weights and Hugging Face caches;
- adapters and checkpoints;
- raw, generated, and external datasets;
- predictions, result JSON/JSONL, logs, PID files, and temporary outputs;
- credentials, local environment files, and machine-specific migration manifests.

The original code-only archive is retained locally as `twingate_experiment_code_20260902.tar.gz` with SHA256:

```text
754e073a3477a041d67130c7bde73b53008707cc68a5d1568fd19ce2a9e58e59
```

## Environment

The restored verification environment used Python 3.10 and the pinned packages in `twinlock_vlm/migration/requirements.migration.txt`. Historical runs may have additional environment-specific requirements; consult the experiment registry and individual script arguments before execution.

## Scientific scope

TwinGate evaluates behavioral identity-access revocation under specific frozen models, entry sets, adapters, and gate protocols. The code and results do not establish parameter-level deletion or a general legal privacy guarantee. Historical E6/E16 and exact E14/E15/E49 inputs that were unavailable after migration must not be represented as completed or exactly reproduced experiments.

## Status

This is a preservation snapshot for ongoing, unpublished research. Keep the repository private until the manuscript's anonymous-release and licensing plan is finalized.
