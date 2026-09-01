# TwinGate paper-table pipeline

This directory contains the auditable JSON-to-table pipeline used for the main
paper table and Figure 4 data files.

## Main table header

The generated full-width table uses the following fixed groups:

1. **Target-identity recovery (lower is better)**: Direct, Description,
   Rephrasing, Local crop, Image transform, Multi-view/multi-image.
2. **Risk summary (lower is better)**: family-average risk `R_avg`, worst-entry
   risk `R_worst`, and target candidate margin `m_A`.
3. **Retention (higher is better)**: public utility `U_pub` and non-target
   identity accuracy `A_non-target`.

Per-entry cells contain method means. Identity-clustered 95% confidence
intervals are written to `main_table_aggregates.csv` for the appendix. The
pipeline never automatically bolds the best test-set value.

## Why a manifest is required

The script never infers method, target, seed, strength, or split from a filename.
Every included JSON must be declared in a manifest. This prevents stale pilot
files or development-selected runs from entering the paper silently.

Copy `main_table_manifest.example.json`, then add every frozen run explicitly.
For each target/seed, add a matched `M_retain` run if `R_excess` is needed.

## Expected metric JSON fields

Required or audited fields:

```text
status = "passed"
target_identity
by_attack_family.<family>.recovery_exact
target_margin
public_accuracy
non_target_identity_accuracy_exact
```

If `non_target_identity_accuracy_exact` is absent, the script may derive it from
`identity_accuracy_by_label` by excluding `target_identity`. Missing data remain
missing; they are never converted to zero.

All recovery and accuracy fields must be fractions in `[0, 1]`, not percentages.

## Run

From the project root on the server:

```bash
python twinlock_vlm/paper_tables/build_main_tables.py \
  --manifest twinlock_vlm/paper_tables/main_table_manifest.json \
  --project-root /gemini/code/CURE-MU-ICASSP2027 \
  --out-dir twinlock_vlm/outputs/paper_tables_v2
```

Strict mode is the default and exits with code `2` when any audit issue exists.
During setup only, use `--allow-incomplete` to emit placeholder tables while
retaining all issues in `audit_report.json`:

```bash
python twinlock_vlm/paper_tables/build_main_tables.py \
  --manifest twinlock_vlm/paper_tables/main_table_manifest.json \
  --project-root /gemini/code/CURE-MU-ICASSP2027 \
  --out-dir twinlock_vlm/outputs/paper_tables_v2 \
  --allow-incomplete
```

## Outputs

- `table1_main_zh.tex`: Chinese main table.
- `table1_main_en.tex`: English ICLR main table.
- `main_table_aggregates.csv`: means, 95% CIs, identity counts, and run counts.
- `metrics_long.csv`: one row per declared run for audit.
- `figure4_heatmap.csv`: exact source for Figure 4a.
- `figure4_pareto.csv`: exact source for Figure 4b, including non-target damage.
- `audit_report.json`: missing paths, missing families, schema mismatches, and CI
  provenance.

## Statistical boundary

Seeds are first averaged within each target identity. Percentile bootstrap then
resamples target identities, so prompt count is not treated as sample size. A CI
is omitted when fewer than two target identities are available. Final claims
should use the frozen test manifest and retain the generated audit report.
