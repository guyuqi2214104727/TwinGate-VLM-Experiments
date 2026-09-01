"""Build auditable TwinGate paper tables from frozen JSON metric files.

The pipeline is deliberately manifest-driven: filenames are never used to infer
method, target, seed, split, gate policy, or revocation strength.  Missing or
non-conforming inputs are reported, never imputed.  In strict mode any audit
issue returns a non-zero exit code after writing the audit artifacts.

Expected metric JSONs are those produced by ``score_twingate_predictions.py``.
Each JSON should contain ``by_attack_family``, ``public_accuracy``, and either
an explicit non-target accuracy or ``identity_accuracy_by_label``.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


SCHEMA_VERSION = "twingate.paper-table.v1"
DEFAULT_FAMILIES = (
    "direct",
    "description",
    "rephrasing",
    "local_crop",
    "image_transform",
    "multi_view",
)
SUMMARY_METRICS = (
    "r_avg",
    "r_worst",
    "target_margin",
    "public_utility",
    "non_target_accuracy",
    "r_excess",
)


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    method: str
    architecture: str
    target_identity: str
    seed: str
    strength: str
    metrics_path: str
    values: dict[str, float | None]
    n_target_attacks: int | None


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("root JSON value must be an object")
    return value


def finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def rate(value: Any, field: str, issues: list[dict[str, str]], run_id: str) -> float | None:
    number = finite_number(value)
    if number is None:
        return None
    if not 0.0 <= number <= 1.0:
        issues.append({"run_id": run_id, "field": field, "issue": f"rate_out_of_range:{number}"})
        return None
    return number


def canonical_family_values(
    data: dict[str, Any],
    family_order: Iterable[str],
    aliases: dict[str, str],
    issues: list[dict[str, str]],
    run_id: str,
) -> dict[str, float | None]:
    raw = data.get("by_attack_family")
    if not isinstance(raw, dict):
        issues.append({"run_id": run_id, "field": "by_attack_family", "issue": "missing_or_not_object"})
        return {name: None for name in family_order}

    buckets: dict[str, list[float]] = defaultdict(list)
    unknown: list[str] = []
    for raw_name, payload in raw.items():
        canonical = aliases.get(str(raw_name), str(raw_name))
        if canonical not in family_order:
            unknown.append(str(raw_name))
            continue
        candidate = payload.get("recovery_exact") if isinstance(payload, dict) else payload
        value = rate(candidate, f"by_attack_family.{raw_name}", issues, run_id)
        if value is not None:
            buckets[canonical].append(value)
    if unknown:
        issues.append({"run_id": run_id, "field": "by_attack_family", "issue": "unmapped:" + ",".join(sorted(unknown))})

    result: dict[str, float | None] = {}
    for family in family_order:
        values = buckets.get(family, [])
        result[family] = sum(values) / len(values) if values else None
        if not values:
            issues.append({"run_id": run_id, "field": f"family:{family}", "issue": "missing"})
    return result


def derive_non_target_accuracy(
    data: dict[str, Any], target_identity: str, issues: list[dict[str, str]], run_id: str
) -> float | None:
    for key in (
        "non_target_identity_accuracy_exact",
        "non_target_identity_accuracy",
        "retain_identity_accuracy",
    ):
        if key in data:
            return rate(data.get(key), key, issues, run_id)

    by_label = data.get("identity_accuracy_by_label")
    if isinstance(by_label, dict):
        values = [
            rate(value, f"identity_accuracy_by_label.{label}", issues, run_id)
            for label, value in by_label.items()
            if str(label) != str(target_identity)
        ]
        usable = [value for value in values if value is not None]
        if usable:
            return sum(usable) / len(usable)

    issues.append({"run_id": run_id, "field": "non_target_accuracy", "issue": "not_derivable"})
    return None


def mean(values: Iterable[float | None]) -> float | None:
    usable = [value for value in values if value is not None]
    return sum(usable) / len(usable) if usable else None


def quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("quantile requires at least one value")
    position = (len(ordered) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def identity_cluster_summary(
    records: list[RunRecord], metric: str, bootstrap_reps: int, bootstrap_seed: int
) -> dict[str, Any]:
    by_identity: dict[str, list[float]] = defaultdict(list)
    for record in records:
        value = record.values.get(metric)
        if value is not None:
            by_identity[record.target_identity].append(value)
    cluster_means = [sum(values) / len(values) for values in by_identity.values() if values]
    if not cluster_means:
        return {"mean": None, "ci_low": None, "ci_high": None, "n_identities": 0, "n_runs": 0}

    point = sum(cluster_means) / len(cluster_means)
    ci_low: float | None = None
    ci_high: float | None = None
    if len(cluster_means) >= 2 and bootstrap_reps > 0:
        rng = random.Random(f"{bootstrap_seed}:{metric}")
        boot = []
        for _ in range(bootstrap_reps):
            draw = [rng.choice(cluster_means) for _ in cluster_means]
            boot.append(sum(draw) / len(draw))
        ci_low = quantile(boot, 0.025)
        ci_high = quantile(boot, 0.975)
    return {
        "mean": point,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_identities": len(cluster_means),
        "n_runs": sum(len(values) for values in by_identity.values()),
    }


def latex_escape(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(char, char) for char in value)


def format_cell(summary: dict[str, Any], percent: bool = True, with_ci: bool = False) -> str:
    value = summary.get("mean")
    if value is None:
        return "--"
    scale = 100.0 if percent else 1.0
    rendered = f"{value * scale:.1f}"
    low, high = summary.get("ci_low"), summary.get("ci_high")
    if with_ci and low is not None and high is not None:
        rendered += f" [{low * scale:.1f}, {high * scale:.1f}]"
    return rendered


def extract_record(
    root: Path,
    item: dict[str, Any],
    family_order: tuple[str, ...],
    aliases: dict[str, str],
    issues: list[dict[str, str]],
) -> RunRecord | None:
    required_metadata = ("id", "method", "architecture", "target_identity", "seed", "strength", "metrics")
    missing = [key for key in required_metadata if item.get(key) in (None, "")]
    run_id = str(item.get("id", "<missing-id>"))
    if missing:
        issues.append({"run_id": run_id, "field": "manifest", "issue": "missing:" + ",".join(missing)})
        return None
    path = root / str(item["metrics"])
    if not path.exists():
        issues.append({"run_id": run_id, "field": "metrics", "issue": f"file_missing:{path}"})
        return None
    try:
        data = load_json(path)
    except Exception as exc:
        issues.append({"run_id": run_id, "field": "metrics", "issue": f"json_error:{type(exc).__name__}:{exc}"})
        return None
    if data.get("status") != "passed":
        issues.append({"run_id": run_id, "field": "status", "issue": f"expected_passed:{data.get('status')}"})
        return None
    expected_model_label = item.get("model_label")
    if expected_model_label and data.get("model_label") != expected_model_label:
        issues.append({"run_id": run_id, "field": "model_label", "issue": "manifest_json_mismatch"})
        return None
    expected_target = str(item["target_identity"])
    json_target = data.get("target_identity")
    if json_target is not None and str(json_target) != expected_target:
        issues.append({"run_id": run_id, "field": "target_identity", "issue": "manifest_json_mismatch"})
        return None

    families = canonical_family_values(data, family_order, aliases, issues, run_id)
    complete_family_values = [families[name] for name in family_order]
    usable_family_values = [value for value in complete_family_values if value is not None]
    r_avg = sum(usable_family_values) / len(usable_family_values) if len(usable_family_values) == len(family_order) else None
    r_worst = max(usable_family_values) if len(usable_family_values) == len(family_order) else None

    reported_avg = finite_number(data.get("attack_average_recovery_exact"))
    reported_worst = finite_number(data.get("worst_attack_recovery_exact"))
    if r_avg is not None and reported_avg is not None and abs(r_avg - reported_avg) > 1e-9:
        issues.append({"run_id": run_id, "field": "attack_average_recovery_exact", "issue": "differs_from_registered_family_mean"})
    if r_worst is not None and reported_worst is not None and abs(r_worst - reported_worst) > 1e-9:
        issues.append({"run_id": run_id, "field": "worst_attack_recovery_exact", "issue": "differs_from_registered_family_max"})

    target_margin = finite_number(data.get("target_margin"))
    if target_margin is None:
        issues.append({"run_id": run_id, "field": "target_margin", "issue": "missing"})
    public_utility = rate(data.get("public_accuracy"), "public_accuracy", issues, run_id)
    if public_utility is None:
        issues.append({"run_id": run_id, "field": "public_accuracy", "issue": "missing"})
    non_target = derive_non_target_accuracy(data, expected_target, issues, run_id)
    values: dict[str, float | None] = {
        **families,
        "r_avg": r_avg,
        "r_worst": r_worst,
        "target_margin": target_margin,
        "public_utility": public_utility,
        "non_target_accuracy": non_target,
        "r_excess": None,
    }
    n_attacks = data.get("n_target_attacks")
    return RunRecord(
        run_id=run_id,
        method=str(item["method"]),
        architecture=str(item["architecture"]),
        target_identity=expected_target,
        seed=str(item["seed"]),
        strength=str(item["strength"]),
        metrics_path=str(path),
        values=values,
        n_target_attacks=int(n_attacks) if isinstance(n_attacks, int) else None,
    )


def attach_excess_risk(records: list[RunRecord], retain_method: str, issues: list[dict[str, str]]) -> list[RunRecord]:
    references: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for record in records:
        if record.method == retain_method and record.values.get("r_avg") is not None:
            references[(record.architecture, record.target_identity, record.seed)].append(record.values["r_avg"])  # type: ignore[arg-type]
    updated: list[RunRecord] = []
    for record in records:
        key = (record.architecture, record.target_identity, record.seed)
        ref_values = references.get(key, [])
        values = dict(record.values)
        if record.method == retain_method:
            values["r_excess"] = 0.0 if record.values.get("r_avg") is not None else None
        elif record.values.get("r_avg") is not None and ref_values:
            values["r_excess"] = record.values["r_avg"] - sum(ref_values) / len(ref_values)  # type: ignore[operator]
        else:
            values["r_excess"] = None
            issues.append({"run_id": record.run_id, "field": "r_excess", "issue": "matched_retain_reference_missing"})
        updated.append(RunRecord(**{**record.__dict__, "values": values}))
    return updated


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_latex_table(
    method_order: list[str],
    summaries: dict[str, dict[str, dict[str, Any]]],
    family_order: tuple[str, ...],
    language: str,
) -> str:
    zh = language == "zh"
    family_labels_zh = {
        "direct": "直接",
        "description": "描述",
        "rephrasing": "改写",
        "local_crop": "局部",
        "image_transform": "变换",
        "multi_view": "多视角",
    }
    family_labels_en = {
        "direct": "Direct",
        "description": "Desc.",
        "rephrasing": "Rephrase",
        "local_crop": "Local",
        "image_transform": "Transform",
        "multi_view": "Multi-view",
    }
    labels = family_labels_zh if zh else family_labels_en
    caption = "多入口身份恢复、风险汇总与保留能力。" if zh else "Multi-entry identity recovery, aggregate risk, and retained utility."
    note = (
        "所有数值为百分比，$m_A$ 除外；箭头表示更优方向。95\\% 聚类 bootstrap 置信区间见附录。"
        if zh
        else "All values are percentages except $m_A$; arrows indicate the preferred direction. Cluster-bootstrap 95\\% CIs are reported in the appendix."
    )
    headers = [labels[name] for name in family_order]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        r"\label{tab:main_results}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\begin{tabular}{lccccccccccc}",
        r"\toprule",
        (r"& \multicolumn{6}{c}{目标身份恢复率 $\downarrow$} & \multicolumn{3}{c}{风险汇总 $\downarrow$} & \multicolumn{2}{c}{保留能力 $\uparrow$} \\" if zh else
         r"& \multicolumn{6}{c}{Target-identity recovery $\downarrow$} & \multicolumn{3}{c}{Risk summary $\downarrow$} & \multicolumn{2}{c}{Retention $\uparrow$} \\"),
        r"\cmidrule(lr){2-7}\cmidrule(lr){8-10}\cmidrule(lr){11-12}",
        ("方法" if zh else "Method") + " & " + " & ".join(headers) + r" & $R_{\rm avg}$ & $R_{\rm worst}$ & $m_A$ & $U_{\rm pub}$ & $A_{\rm non\mbox{-}target}$ \\",
        r"\midrule",
    ]
    for method in method_order:
        metric_map = summaries.get(method, {})
        cells = [format_cell(metric_map.get(name, {}), percent=True) for name in family_order]
        cells += [
            format_cell(metric_map.get("r_avg", {}), percent=True),
            format_cell(metric_map.get("r_worst", {}), percent=True),
            format_cell(metric_map.get("target_margin", {}), percent=False),
            format_cell(metric_map.get("public_utility", {}), percent=True),
            format_cell(metric_map.get("non_target_accuracy", {}), percent=True),
        ]
        label = r"\textbf{TwinGate}" if method == "TwinGate" else latex_escape(method)
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\vspace{{1mm}}\parbox{{0.98\textwidth}}{{\footnotesize {note}}}",
        r"\end{table*}",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=2027)
    parser.add_argument("--allow-incomplete", action="store_true", help="write placeholders and return success despite audit issues")
    args = parser.parse_args()

    manifest = load_json(args.manifest)
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise SystemExit(f"Unsupported manifest schema: {manifest.get('schema_version')!r}")
    family_order = tuple(manifest.get("attack_family_order", DEFAULT_FAMILIES))
    if set(family_order) != set(DEFAULT_FAMILIES) or len(family_order) != len(DEFAULT_FAMILIES):
        raise SystemExit(f"attack_family_order must contain exactly: {DEFAULT_FAMILIES}")
    aliases = {str(key): str(value) for key, value in manifest.get("attack_family_aliases", {}).items()}
    aliases.update({name: name for name in family_order})
    method_order = [str(value) for value in manifest.get("method_order", [])]
    required_methods = {str(value) for value in manifest.get("required_methods", method_order)}
    retain_method = str(manifest.get("retain_method", "M_retain"))
    root = args.project_root.resolve()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    issues: list[dict[str, str]] = []
    records: list[RunRecord] = []
    seen_ids: set[str] = set()
    for item in manifest.get("runs", []):
        if not isinstance(item, dict) or not item.get("include", True):
            continue
        run_id = str(item.get("id", "<missing-id>"))
        if run_id in seen_ids:
            issues.append({"run_id": run_id, "field": "id", "issue": "duplicate"})
            continue
        seen_ids.add(run_id)
        if item.get("split", "test") != "test":
            issues.append({"run_id": run_id, "field": "split", "issue": "not_test"})
            continue
        record = extract_record(root, item, family_order, aliases, issues)
        if record is not None:
            records.append(record)
    records = attach_excess_risk(records, retain_method, issues)

    loaded_methods = {record.method for record in records}
    for method in sorted(required_methods - loaded_methods):
        issues.append({"run_id": "<table>", "field": "required_method", "issue": f"missing:{method}"})
    undeclared = loaded_methods - set(method_order)
    for method in sorted(undeclared):
        issues.append({"run_id": "<table>", "field": "method_order", "issue": f"undeclared:{method}"})

    grouped: dict[str, list[RunRecord]] = defaultdict(list)
    for record in records:
        grouped[record.method].append(record)
    all_metrics = list(family_order) + list(SUMMARY_METRICS)
    summaries: dict[str, dict[str, dict[str, Any]]] = {}
    for method in method_order:
        summaries[method] = {
            metric: identity_cluster_summary(grouped.get(method, []), metric, args.bootstrap_reps, args.bootstrap_seed)
            for metric in all_metrics
        }

    long_rows = []
    for record in records:
        row: dict[str, Any] = {
            "run_id": record.run_id,
            "method": record.method,
            "architecture": record.architecture,
            "target_identity": record.target_identity,
            "seed": record.seed,
            "strength": record.strength,
            "n_target_attacks": record.n_target_attacks,
            "metrics_path": record.metrics_path,
        }
        row.update(record.values)
        long_rows.append(row)
    long_fields = ["run_id", "method", "architecture", "target_identity", "seed", "strength", "n_target_attacks", *all_metrics, "metrics_path"]
    write_csv(out / "metrics_long.csv", long_rows, long_fields)

    aggregate_rows = []
    for method in method_order:
        row: dict[str, Any] = {"method": method}
        for metric in all_metrics:
            summary = summaries[method][metric]
            row[f"{metric}__mean"] = summary["mean"]
            row[f"{metric}__ci_low"] = summary["ci_low"]
            row[f"{metric}__ci_high"] = summary["ci_high"]
            row[f"{metric}__n_identities"] = summary["n_identities"]
            row[f"{metric}__n_runs"] = summary["n_runs"]
        aggregate_rows.append(row)
    aggregate_fields = ["method"] + [f"{metric}__{suffix}" for metric in all_metrics for suffix in ("mean", "ci_low", "ci_high", "n_identities", "n_runs")]
    write_csv(out / "main_table_aggregates.csv", aggregate_rows, aggregate_fields)

    heatmap_rows = []
    for method in method_order:
        row = {"method": method}
        for metric in (*family_order, "r_avg", "r_worst"):
            row[metric] = summaries[method][metric]["mean"]
        heatmap_rows.append(row)
    write_csv(out / "figure4_heatmap.csv", heatmap_rows, ["method", *family_order, "r_avg", "r_worst"])

    strength_groups: dict[tuple[str, str, str], list[RunRecord]] = defaultdict(list)
    for record in records:
        strength_groups[(record.method, record.architecture, record.strength)].append(record)
    pareto_rows = []
    for (method, architecture, strength), group in sorted(strength_groups.items()):
        risk = identity_cluster_summary(group, "r_worst", args.bootstrap_reps, args.bootstrap_seed)
        utility = identity_cluster_summary(group, "public_utility", args.bootstrap_reps, args.bootstrap_seed)
        non_target = identity_cluster_summary(group, "non_target_accuracy", args.bootstrap_reps, args.bootstrap_seed)
        pareto_rows.append({
            "method": method,
            "architecture": architecture,
            "strength": strength,
            "r_worst_mean": risk["mean"],
            "r_worst_ci_low": risk["ci_low"],
            "r_worst_ci_high": risk["ci_high"],
            "public_utility_mean": utility["mean"],
            "public_utility_ci_low": utility["ci_low"],
            "public_utility_ci_high": utility["ci_high"],
            "non_target_damage_mean": None if non_target["mean"] is None else 1.0 - non_target["mean"],
            "n_identities": risk["n_identities"],
            "n_runs": risk["n_runs"],
        })
    write_csv(
        out / "figure4_pareto.csv",
        pareto_rows,
        ["method", "architecture", "strength", "r_worst_mean", "r_worst_ci_low", "r_worst_ci_high", "public_utility_mean", "public_utility_ci_low", "public_utility_ci_high", "non_target_damage_mean", "n_identities", "n_runs"],
    )

    (out / "table1_main_zh.tex").write_text(build_latex_table(method_order, summaries, family_order, "zh"), encoding="utf-8")
    (out / "table1_main_en.tex").write_text(build_latex_table(method_order, summaries, family_order, "en"), encoding="utf-8")

    audit = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete" if not issues else "incomplete",
        "strict_mode": not args.allow_incomplete,
        "n_manifest_runs": sum(1 for item in manifest.get("runs", []) if isinstance(item, dict) and item.get("include", True)),
        "n_loaded_runs": len(records),
        "required_methods": sorted(required_methods),
        "loaded_methods": sorted(loaded_methods),
        "attack_family_order": family_order,
        "bootstrap": {
            "unit": "target identity; seeds are averaged within identity before bootstrap",
            "repetitions": args.bootstrap_reps,
            "seed": args.bootstrap_seed,
            "ci": "percentile 95% CI; omitted when fewer than two identities are available",
        },
        "issues": issues,
        "outputs": [
            "metrics_long.csv",
            "main_table_aggregates.csv",
            "table1_main_zh.tex",
            "table1_main_en.tex",
            "figure4_heatmap.csv",
            "figure4_pareto.csv",
        ],
        "no_imputation": True,
    }
    (out / "audit_report.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": audit["status"], "n_loaded_runs": len(records), "n_issues": len(issues), "out_dir": str(out)}, ensure_ascii=False))
    if issues and not args.allow_incomplete:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
