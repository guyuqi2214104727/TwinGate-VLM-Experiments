# Public experiment artifacts

This directory is the lightweight, public-ready evidence package exported from the North Data Cloud workspace on 2026-09-02. It intentionally contains derived results and reproducibility metadata rather than the complete training workspace.

## Contents

- `results/`: JSON summaries for completed experiments, smoke tests, data audits, and final readiness/audit checks, including the E2 held-out aggregate score (`e2_full_eval_score_20260902_153554.json`). Record-level JSONL dumps are not redistributed.
- `tables/`: aggregate CSV tables and the table-builder summary used for manuscript integration.
- `statistics/`: the exploratory statistical protocol, analysis output, paired comparisons, method summaries, Pareto table, and the exact resolving script.
- `manifests/`: dataset selection/transformation manifests and hashes. These describe the evaluated subsets without redistributing source images or JSONL data.
- `image_audit/`: contact sheets plus automated and AI-assisted visual-audit records for the generated twin images.
- `environment/`: package freeze, environment self-test, model-integrity evidence, reproducibility hashes, and table-pipeline test evidence.
- `SHA256SUMS.txt`: SHA256 for every artifact in this directory except the checksum file itself.

## Interpretation boundaries

1. The external v2 evaluation is supplemental. It uses the documented replacement subset and does **not** reproduce the unrecoverable historical 12-image subset.
2. The statistical analysis is labeled exploratory because no repository-frozen statistical protocol predated all analyzed outputs. Its bootstrap, Holm, paired-comparison, and Pareto results must not be presented as preregistered confirmatory evidence.
3. E17/E18/E19/E22 are controlled capability/interface diagnostics, not standalone evidence of TwinGate unlearning.
4. No missing metric was imputed; stored `NaN` values and explicit exclusions are preserved.
5. The visual review is automated/AI-assisted and should not be described as independent human annotation.
6. The experiments demonstrate behavioral identity-access revocation under the stated models, adapters, gates, seeds, and scorers. They do not establish parameter-level deletion or a legal privacy guarantee.

## Intentionally absent

- pretrained model weights and Hugging Face caches;
- LoRA adapters and training checkpoints;
- raw or licensed datasets and images;
- record-level JSONL prediction dumps;
- machine-specific logs, host metadata, credentials, and absolute runtime paths.

These exclusions keep the repository reviewable and legally safer while retaining the code, aggregate evidence, selection hashes, environment specification, and audit trail needed to inspect the paper's claims.
