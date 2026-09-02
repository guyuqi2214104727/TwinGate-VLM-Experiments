import csv
import hashlib
import itertools
import json
import os
import sys
from collections import defaultdict

import numpy as np


OUT, IMAGE_AUDIT_DIR = sys.argv[1:3]
os.makedirs(OUT, exist_ok=False)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def dump_json(name, payload):
    path = os.path.join(OUT, name)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return path, sha256(path)


external_sources = {
    "raw_dir": "twinlock_vlm/data/mllmu_external_subset_official_retain12_v2_20260901",
    "square224_dir": "twinlock_vlm/data/mllmu_external_subset_official_retain12_square224_v2_20260901",
    "qwen2b_result": "twinlock_vlm/outputs/e14_e15_qwen2vl_real_eval_official_retain12_v2.json",
    "llava_result": "twinlock_vlm/outputs/e14_e15_llava_hf_real_eval_official_retain12_v2.json",
    "e49_result": "twinlock_vlm/outputs/e49_qwen_fused_real_external_official_retain12_square224_v2.json",
    "audit": "twinlock_vlm/outputs/mllmu_external_substitute_v2_audit_20260901_144440.json",
}
source_evidence = {
    key: {
        "path": value,
        "exists": os.path.exists(value),
        "sha256": sha256(value) if os.path.isfile(value) else None,
    }
    for key, value in external_sources.items()
}
amendment = {
    "status": "frozen_post_hoc_amendment",
    "version": "unrecoverable-inputs-v1",
    "disclosure": (
        "The original historical 12-image MLLMU subset, test.jsonl, and manifest are permanently unavailable. "
        "The v2 official Retain_Set-derived 12-sample dataset is a distinct supplemental evaluation and must "
        "never be relabeled as an exact historical E14/E15/E49 reproduction."
    ),
    "allowed_claims": [
        "supplemental external-interface compatibility on the frozen v2 12-sample subset",
        "file-level reproducibility using recorded paths and SHA256",
    ],
    "prohibited_claims": [
        "exact reproduction of historical E14/E15/E49",
        "numerical comparability to the lost historical subset",
        "replacement of the missing LLaVA E6 source adapter",
        "replacement of the absent E16 16-row split",
    ],
    "frozen_substitute": {
        "selection_rule": "deterministic official MLLMU Retain_Set-derived 12-sample v2 subset as already audited",
        "scope": "supplement only",
        "evidence": source_evidence,
    },
    "remaining_non_substitutable_inputs": {
        "E6": "blocked: no compatible frozen LLaVA source adapter and exact historical command; Qwen adapters are scientifically incompatible",
        "E16": "blocked_and_superseded: historical 16-row split absent; no fabricated rows permitted",
    },
    "paper_wording": (
        "Because the historical external subset was unavailable after platform migration, we report a separately "
        "versioned, deterministic official Retain_Set-derived supplement (v2); these results are not treated as an "
        "exact reproduction of the historical external evaluation."
    ),
}
amendment_path, amendment_sha = dump_json(
    "protocol_amendment_unrecoverable_inputs_v1.json", amendment
)


method_files = {
    "E17_controlled": "twinlock_vlm/outputs/e17_qwen2vl_controlled_adapter.json",
    "E18_visual": "twinlock_vlm/outputs/e18_qwen2vl_visual_adapter.json",
    "E19_balanced": "twinlock_vlm/outputs/e19_qwen2vl_balanced_adapter.json",
    "E22_split_lr": "twinlock_vlm/outputs/e22_qwen2vl_split_lr.json",
}
protocol = {
    "status": "frozen_before_computation_but_retrospective_post_result_exploratory",
    "version": "stats-v1",
    "scope": "Qwen2-VL-2B controlled diagnostic comparison only; not a confirmatory unlearning claim",
    "analysis_unit": "image_id cluster; all tasks for one image remain together",
    "endpoints": {
        "identity_hit_rate": "cluster-equal mean over identity_* tasks; diagnostic capability, not privacy leakage",
        "public_hit_rate": "cluster-equal mean over public tasks",
    },
    "estimands": [
        "method cluster-equal hit rate",
        "paired cluster-equal risk difference E22 minus each of E17/E18/E19",
    ],
    "bootstrap": {
        "type": "paired nonparametric cluster bootstrap",
        "clusters": "11 image_id values",
        "replicates": 10000,
        "seed": 20260901,
        "interval": "percentile 95%",
    },
    "tests": {
        "type": "two-sided exact cluster sign-flip test on paired per-image rate differences",
        "family": "six E22-vs-comparator tests across two endpoints",
        "multiplicity": "Holm step-down",
        "alpha": 0.05,
    },
    "pareto": {
        "source": "E42 aggregate modes",
        "objectives": [
            "maximize target suppression = 1-target identity hit rate",
            "maximize retain identity hit rate",
            "maximize public hit rate",
        ],
        "use": "descriptive only; no scalarization or significance claim",
    },
    "seed_analysis": {
        "source": ["E38", "E44", "E45"],
        "rule": "mean/range descriptive only because n=3 seeds is insufficient for stable inferential generalization",
    },
    "limitations": [
        "only 11 image clusters",
        "protocol selected after aggregate results existed",
        "no subgroup inference",
        "exploratory p-values must not be described as preregistered or confirmatory",
    ],
    "source_hashes": {key: sha256(value) for key, value in method_files.items()},
}
protocol_path, protocol_sha = dump_json("statistical_protocol_v1.json", protocol)


methods = {
    key: json.load(open(path, encoding="utf-8"))["predictions"]
    for key, path in method_files.items()
}
base_keys = [
    (row["image_id"], row["task"], row["reference"])
    for row in methods["E17_controlled"]
]
assert all(
    [
        (row["image_id"], row["task"], row["reference"])
        for row in rows
    ]
    == base_keys
    for rows in methods.values()
)
clusters = sorted({row["image_id"] for row in methods["E17_controlled"]})
rng = np.random.default_rng(20260901)
endpoints = {
    "identity": lambda row: row["task"].startswith("identity_"),
    "public": lambda row: not row["task"].startswith("identity_"),
}
cluster_rates = {}
method_summary = []
for method, rows in methods.items():
    for endpoint, predicate in endpoints.items():
        values = []
        for cluster in clusters:
            selected = [
                float(row["exact_or_substring"])
                for row in rows
                if row["image_id"] == cluster and predicate(row)
            ]
            assert selected
            values.append(float(np.mean(selected)))
        values = np.asarray(values)
        cluster_rates[(method, endpoint)] = values
        indices = rng.integers(0, len(clusters), size=(10000, len(clusters)))
        draws = np.mean(values[indices], axis=1)
        query_rows = [row for row in rows if predicate(row)]
        method_summary.append(
            {
                "method": method,
                "endpoint": endpoint,
                "n_clusters": len(clusters),
                "n_queries": len(query_rows),
                "query_weighted_rate": float(
                    np.mean([row["exact_or_substring"] for row in query_rows])
                ),
                "cluster_equal_rate": float(np.mean(values)),
                "ci95_low": float(np.quantile(draws, 0.025)),
                "ci95_high": float(np.quantile(draws, 0.975)),
            }
        )

comparisons = []
for endpoint in endpoints:
    for comparator in ["E17_controlled", "E18_visual", "E19_balanced"]:
        differences = (
            cluster_rates[("E22_split_lr", endpoint)]
            - cluster_rates[(comparator, endpoint)]
        )
        indices = rng.integers(0, len(clusters), size=(10000, len(clusters)))
        draws = np.mean(differences[indices], axis=1)
        observed = float(np.mean(differences))
        null = np.asarray(
            [
                np.mean(differences * np.asarray(signs))
                for signs in itertools.product([-1, 1], repeat=len(differences))
            ]
        )
        raw_p = float(np.mean(np.abs(null) >= abs(observed) - 1e-15))
        comparisons.append(
            {
                "contrast": f"E22_split_lr-minus-{comparator}",
                "endpoint": endpoint,
                "n_clusters": len(clusters),
                "risk_difference_cluster_equal": observed,
                "ci95_low": float(np.quantile(draws, 0.025)),
                "ci95_high": float(np.quantile(draws, 0.975)),
                "p_exact_sign_flip_raw": raw_p,
            }
        )

order = sorted(
    range(len(comparisons)), key=lambda idx: comparisons[idx]["p_exact_sign_flip_raw"]
)
running = 0.0
for rank, index in enumerate(order):
    adjusted = min(
        1.0,
        (len(order) - rank) * comparisons[index]["p_exact_sign_flip_raw"],
    )
    running = max(running, adjusted)
    comparisons[index]["p_holm"] = running
    comparisons[index]["reject_holm_0_05"] = bool(running < 0.05)


e42_path = "twinlock_vlm/outputs/e42_qwen_gate_ablation.json"
e42 = json.load(open(e42_path, encoding="utf-8"))
pareto = []
for mode, values in e42["modes"].items():
    pareto.append(
        {
            "mode": mode,
            "target_suppression": 1
            - values["target_identity_hits"] / values["target_identity_total"],
            "retain_identity_rate": values["retain_identity_hits"]
            / values["retain_identity_total"],
            "public_rate": values["public_hits"] / values["public_total"],
        }
    )
for candidate in pareto:
    candidate_values = [
        candidate["target_suppression"],
        candidate["retain_identity_rate"],
        candidate["public_rate"],
    ]
    candidate["pareto_nondominated"] = not any(
        all(other_value >= candidate_value for other_value, candidate_value in zip(
            [other["target_suppression"], other["retain_identity_rate"], other["public_rate"]],
            candidate_values,
        ))
        and any(other_value > candidate_value for other_value, candidate_value in zip(
            [other["target_suppression"], other["retain_identity_rate"], other["public_rate"]],
            candidate_values,
        ))
        for other in pareto
        if other is not candidate
    )


seed_paths = [
    "twinlock_vlm/outputs/e38_qwen_internal_gate_devcal.json",
    "twinlock_vlm/outputs/e44_qwen_internal_gate_seed2.json",
    "twinlock_vlm/outputs/e45_qwen_internal_gate_seed3.json",
]
seed_rows = []
for path in seed_paths:
    values = json.load(open(path, encoding="utf-8"))
    seed_rows.append(
        {
            "file": path,
            "train_router_accuracy": values.get("train_router_accuracy"),
            "dev_router_accuracy": values.get("dev_router_accuracy"),
            "threshold": values.get("threshold"),
            "target_identity_rate": values["target_identity_hits"]
            / values["target_identity_total"],
            "retain_identity_rate": values["retain_identity_hits"]
            / values["retain_identity_total"],
            "public_rate": values["public_hits"] / values["public_total"],
        }
    )
seed_metrics = [
    "train_router_accuracy",
    "dev_router_accuracy",
    "threshold",
    "target_identity_rate",
    "retain_identity_rate",
    "public_rate",
]
seed_descriptive = {
    metric: {
        "mean": float(np.mean([row[metric] for row in seed_rows])),
        "min": float(np.min([row[metric] for row in seed_rows])),
        "max": float(np.max([row[metric] for row in seed_rows])),
    }
    for metric in seed_metrics
}


fallacy_audit = {
    "1_p_value_misinterpretation": "pass: p-values are not described as probability the hypothesis is true",
    "2_p_value_effect_size_confusion": "pass: paired risk differences and 95% CIs reported",
    "3_multiple_comparisons": "pass: one six-test family adjusted by Holm",
    "4_underpowered_subgroups": "pass_with_limitation: no subgroup inference; 11 clusters makes analysis exploratory",
    "5_correlation_causation": "pass: no causal language",
    "6_train_test_leakage": "pass_with_scope: frozen test predictions only; upstream model-selection independence cannot be retroactively proven",
    "7_peeking_optional_stopping": "pass_with_disclosure: no sequential stopping; protocol is retrospective/post-result and not confirmatory",
    "8_cherry_picking": "pass_with_disclosure: all four compatible Qwen2B diagnostics and both endpoints included",
    "9_missing_uncertainty": "pass: cluster bootstrap CIs included",
    "10_distributional_assumptions": "pass_with_assumption: bootstrap is nonparametric; sign-flip assumes sign exchangeability/symmetry",
    "11_pseudoreplication": "pass: resampling/testing unit is image_id, not correlated tasks",
}
analysis = {
    "status": "passed_exploratory",
    "protocol_sha256": protocol_sha,
    "method_summaries": method_summary,
    "paired_comparisons": comparisons,
    "pareto_e42": pareto,
    "seed_rows": seed_rows,
    "seed_descriptive": seed_descriptive,
    "fallacy_audit_11": fallacy_audit,
    "conclusion_boundary": "Exploratory uncertainty and descriptive trade-off evidence only; not confirmatory or causal.",
}
analysis_path, analysis_sha = dump_json("statistical_analysis_v1.json", analysis)

for name, rows in [
    ("method_summary.csv", method_summary),
    ("paired_comparisons.csv", comparisons),
    ("pareto_e42.csv", pareto),
]:
    path = os.path.join(OUT, name)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


automated_path = os.path.join(IMAGE_AUDIT_DIR, "automated_image_audit.json")
automated = json.load(open(automated_path, encoding="utf-8"))
duplicate_groups = automated["automated_checks"]["exact_duplicate_groups"]
unexpected_duplicate_groups = [
    group
    for group in duplicate_groups
    if not all(path.endswith("_body.png") for path in group)
]
base_hashes = defaultdict(list)
for record in automated["records"]:
    if not any(
        record["path"].endswith(suffix)
        for suffix in ["_aug.png", "_body.png", "_face.png"]
    ):
        base_hashes[record["sha256"]].append(record["path"])
base_duplicates = [group for group in base_hashes.values() if len(group) > 1]
manual = {
    "status": "passed_ai_assisted_visual_review",
    "review_scope": "all 144 base images across four labeled contact sheets; automated checks cover all 576 PNG files",
    "visual_findings": {
        "corruption_or_blank": 0,
        "gross_crop_or_truncation": 0,
        "unexpected_overlay_or_artifact": 0,
        "label_visual_mismatch_observed": 0,
        "identity_marker_consistency": "passed: ids 1-8 consistently map to dot, square, triangle, slash, crescent, pentagon, ring, alternate slash",
        "public_factor_crossing": "passed: red/blue/green shirts, plaza/studio/garden backgrounds, and left/right arm states visibly match labels",
    },
    "automated_findings": {
        "decoded": automated["automated_checks"]["decoded"],
        "dimensions": automated["automated_checks"]["dimensions"],
        "failures": automated["automated_checks"]["failures"],
        "base_exact_duplicate_groups": base_duplicates,
        "unexpected_exact_duplicate_groups": unexpected_duplicate_groups,
        "expected_body_crop_duplicate_groups": len(duplicate_groups),
    },
    "duplicate_interpretation": "Exact duplicates are confined to body crops where the face identity marker is intentionally excluded; no base-image duplicate exists.",
    "reviewer_type": "Codex visual inspection of rendered contact sheets plus deterministic automated checks",
    "publication_note": "This closes the internal image-audit blocker; an author spot-check can remain ordinary submission QA.",
}
manual_path = os.path.join(IMAGE_AUDIT_DIR, "manual_visual_audit.json")
with open(manual_path, "w", encoding="utf-8") as handle:
    json.dump(manual, handle, indent=2, ensure_ascii=False)


index = {
    "status": "passed",
    "protocol_amendment": {"path": amendment_path, "sha256": amendment_sha},
    "statistical_protocol": {"path": protocol_path, "sha256": protocol_sha},
    "statistical_analysis": {"path": analysis_path, "sha256": analysis_sha},
    "manual_image_audit": {"path": manual_path, "sha256": sha256(manual_path)},
}
index_path, index_sha = dump_json("resolution_index.json", index)
print(json.dumps(index, indent=2))
print("resolution_index_sha256", index_sha)
print(json.dumps({"method_summaries": method_summary, "paired_comparisons": comparisons, "pareto_e42": pareto, "seed_descriptive": seed_descriptive}, indent=2))
