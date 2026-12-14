# TwinGate VLM Experiments

## 答辩与投稿复现入口（`defense_kit/`）

[`defense_kit/`](defense_kit/DEFENSE_RUNBOOK.md) 是针对《计算机科学》投稿稿件《基于可干预接口的视觉语言模型身份撤销方法》的便携重构和答辩自检套件，覆盖复现清单中的式 5–12、表 1–6 所列配置、消融和参数核算。附件版表号与清单的对应关系见手册。原 `twinlock_vlm/` 与 `artifacts/` 保留为 **2026-09-02 北数云原始实验快照**。

在仓库根目录使用已安装 PyTorch 和 Pillow 的 Python 3.10+ 环境，运行 `python defense_kit/verify_twingate_defense.py`。答辩前可追加 `--wait` 预加载，再按回车开始 CPU 自检。Windows 也可运行 `.\defense_kit\run_defense_check.ps1`，Linux/macOS 可运行 `sh defense_kit/run_defense_check.sh`。

用 `python defense_kit/toggle_check.py --offline` 检查门控恢复、参数哈希和跨槽隔离。合成样本仅位于 `defense_kit/sample_data/`，标记为 `synthetic_smoke_test`。

按[单卡复现手册](defense_kit/DEFENSE_RUNBOOK.md)准备本地模型及授权标注，依次运行 `prepare_datasets.py`、`train_source_identity_lora.py`、TwinGate 或基线训练、`eval_twingate_unified.py`、`stats_significance.py` 和 `aggregate_and_plot.py`。保留冻结的槽表和数据划分。历史试点 CSV 和新生成的任务划分均不能替代原始投稿实验记录。

## Historical snapshot

Reproducibility repository for the TwinGate multi-entry identity-access revocation experiments. The code and public-ready artifact snapshot were exported from the active North Data Cloud workspace on 2026-09-02.

## Repository contents

- `twinlock_vlm/e*.py`: experiment training, evaluation, gate, ablation, and audit entry points.
- `twinlock_vlm/twingate_*.py`: shared data and projector/gating components.
- `twinlock_vlm/metrics.py` and `score_twingate_predictions.py`: deterministic evaluation utilities.
- `twinlock_vlm/paper_tables/`: frozen scoring/statistics protocol and table-building code.
- `twinlock_vlm/migration/`: environment bootstrap, dependency, and migration verification utilities.
- `twinlock_vlm/*.md`: experiment registry, status notes, and decision records.
- `artifacts/results/`: machine-readable experiment summaries and final readiness audits.
- `artifacts/tables/`: manuscript-facing aggregate tables.
- `artifacts/statistics/`: statistical protocol, analysis output, and the resolving script.
- `artifacts/manifests/`: dataset-selection and transformation manifests without raw data.
- `artifacts/image_audit/`: automated/AI-assisted image-audit records and contact sheets.
- `artifacts/environment/`: dependency and integrity evidence.

## Intentionally excluded

This repository contains experiment code, small derived results, public-ready audit material, and reproducibility metadata—not the full 47 GB workspace. The following remain excluded to prevent accidental disclosure, licensing violations, and oversized Git history:

- pretrained model weights and Hugging Face caches;
- adapters and checkpoints;
- raw, generated, and externally licensed datasets (selection manifests are included);
- record-level JSONL dumps, runtime logs, PID files, and temporary outputs;
- credentials, local environment files, and machine-specific migration manifests.

See [`artifacts/README.md`](artifacts/README.md) for provenance, interpretation boundaries, and the exact public artifact inventory. File-level SHA256 values are recorded in `artifacts/SHA256SUMS.txt`.

The original code-only archive is retained locally as `twingate_experiment_code_20260902.tar.gz` with SHA256:

```text
754e073a3477a041d67130c7bde73b53008707cc68a5d1568fd19ce2a9e58e59
```

## Environment

The restored verification environment used Python 3.10 and the pinned packages in `twinlock_vlm/migration/requirements.migration.txt`. Historical runs may have additional environment-specific requirements; consult the experiment registry and individual script arguments before execution.

## Quick validation

```bash
python -m pip install -r twinlock_vlm/migration/requirements.migration.txt
python -m unittest twinlock_vlm.paper_tables.test_build_main_tables
python -m compileall -q twinlock_vlm artifacts/statistics/stats_resolution_v1_20260901.py
```

Verify the exported evidence package:

```bash
sha256sum -c artifacts/SHA256SUMS.txt
```

The experiment-to-script mapping, frozen inputs, seeds, and interpretation boundaries are documented in `twinlock_vlm/EXPERIMENT_REGISTRY.md`, `twinlock_vlm/EXPERIMENT_MATRIX.md`, and `artifacts/README.md`. Several historical scripts retain the original North Data Cloud absolute paths; configure an equivalent workspace layout before rerunning them rather than silently changing the frozen protocol.

## Scientific scope

TwinGate evaluates behavioral identity-access revocation under specific frozen models, entry sets, adapters, and gate protocols. The code and results do not establish parameter-level deletion or a general legal privacy guarantee. Historical E6/E16 and exact E14/E15/E49 inputs that were unavailable after migration must not be represented as completed or exactly reproduced experiments.

## Status

The repository is prepared as a public reproducibility package but should remain private until the manuscript's anonymity, licensing, and release plan is finalized. The artifact package is evidence for the frozen runs; it does not convert exploratory analyses into confirmatory tests.
