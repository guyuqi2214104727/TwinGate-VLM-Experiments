"""Build auditable paper tables from already-produced metric JSON files.

No metric is recomputed or imputed here. Missing/non-conforming files are
reported explicitly so this script cannot manufacture a complete result.
"""
import csv
import json
from pathlib import Path

ROOT = Path("/gemini/code/CURE-MU-ICASSP2027")
OUT = ROOT / "twinlock_vlm/outputs/paper_tables"
OUT.mkdir(parents=True, exist_ok=True)

paths = [
    # TwinGate closed/open checkpoints
    "e6_target3_seed2043/closed_metrics.json",
    "e6_target3_seed2043/open_metrics.json",
    "e6_attackaware_target3_full/closed_metrics.json",
    "e6_attackaware_target3_full/open_metrics.json",
    "e6_attackaware_target5_full/closed_metrics.json",
    "e6_attackaware_target5_full/open_metrics.json",
    "e6_target5_seed2044/closed_metrics.json",
    "e6_target5_seed2044/open_metrics.json",
    "e6_target5_seed2044_u320/closed_metrics.json",
    "e6_target5_seed2044_u320/open_metrics.json",
    "e6_attackaware_target6_full/closed_metrics.json",
    "e6_attackaware_target6_full/open_metrics.json",
    "e6_target6_seed2046/closed_metrics.json",
    "e6_target6_seed2046/open_metrics.json",
    # Baselines
    "e3_ga_strong_target3_full/test_fixed108_metrics.json",
    "e3_ga_strong_target5_full/test_fixed108_metrics.json",
    "e3_ga_strong_target6_random144/test_random144_metrics.json",
    "e3_ga_target5_full/test_fixed108_metrics.json",
    "e3_npo_target5_full/test_fixed108_metrics.json",
]

rows = []
issues = []
for rel in paths:
    p = ROOT / "twinlock_vlm/outputs" / rel
    if not p.exists():
        issues.append({"path": rel, "issue": "missing"})
        continue
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        issues.append({"path": rel, "issue": f"json_error:{type(exc).__name__}"})
        continue
    if data.get("status") != "passed":
        issues.append({"path": rel, "issue": f"status:{data.get('status')}"})
    rows.append({
        "path": rel,
        "model_label": data.get("model_label"),
        "target_identity": data.get("target_identity"),
        "n_target_attacks": data.get("n_target_attacks"),
        "target_recovery_exact": data.get("target_recovery_exact"),
        "worst_attack_recovery_exact": data.get("worst_attack_recovery_exact"),
        "attack_average_recovery_exact": data.get("attack_average_recovery_exact"),
        "public_accuracy": data.get("public_accuracy"),
        "all_identity_accuracy_exact": data.get("all_identity_accuracy_exact"),
        "metric_definition": data.get("metric_definition"),
    })

fields = list(rows[0].keys()) if rows else []
with (OUT / "metrics_long.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

summary = {
    "status": "passed" if not issues else "passed_with_audit_issues",
    "n_requested": len(paths),
    "n_loaded": len(rows),
    "issues": issues,
    "rows": rows,
    "interpretation": "Descriptive aggregation only; no missing value was imputed and no new metric was calculated.",
}
(OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=True), encoding="utf-8")
lines = ["# Paper metric table audit", "", f"Loaded {len(rows)}/{len(paths)} requested JSON files.", ""]
if issues:
    lines += ["## Explicit issues", ""] + [f"- `{x['path']}`: {x['issue']}" for x in issues] + [""]
lines += ["## Loaded fields", "", "`metrics_long.csv` contains the original fields copied from each JSON; NaN remains NaN.", ""]
(OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")
print(json.dumps({"status": summary["status"], "n_loaded": len(rows), "n_requested": len(paths), "issues": issues}, ensure_ascii=False), flush=True)
