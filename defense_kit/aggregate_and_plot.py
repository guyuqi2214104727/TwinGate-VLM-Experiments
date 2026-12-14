"""Summarize independent paired runs. No manuscript numbers are embedded."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from kit_io import SAMPLES, output_dir
from multi_route_eval import METRICS, summarize_pairs


SMOKE = "synthetic_smoke_test"
BASELINES = {"refusal_sft": "Refusal-SFT", "ga_retain": "GA+retain", "npo_retain": "NPO+retain"}
LABELS = {"full": "TwinGate", "single_residual": "Single residual", "no_slots": "No slots",
          "no_public": "No public", "uniform_route": "Uniform route", **BASELINES}


def load_runs(paths):
    if not paths:
        fixture = json.loads((SAMPLES / f"{SMOKE}.json").read_text(encoding="utf-8"))
        if fixture["source"] != SMOKE:
            raise ValueError("Missing smoke-test marker")
        yield dict(dataset=SMOKE, backbone="offline", method="fixture", seed=None,
                   eval_sha256=None, **summarize_pairs(fixture["pairs"]))
        return
    for path in paths:
        files = sorted(path.rglob("eval_summary.json")) if path.is_dir() else [path]
        if not files:
            raise ValueError(f"No eval_summary.json under {path}")
        for file in files:
            text = file.read_text(encoding="utf-8-sig")
            if file.resolve().is_relative_to(SAMPLES) or SMOKE in text:
                raise ValueError("Synthetic input is only valid with --smoke-test")
            yield json.loads(text)


def statistic(runs, state, metric):
    """Return (value, sample SD). Never infer zero dispersion from one run."""
    values = [r["ΔRR"] if metric == "ΔRR" else r[state][metric] for r in runs]
    if all(v is None for v in values):
        return None, None
    if None in values:
        raise ValueError(f"Inconsistent task coverage for {metric} across seeds")
    if runs[0]["dataset"].upper() == "CLEAR" and metric in METRICS[1:]:
        counts = [r[state]["counts"][metric] for r in runs]
        return sum(n * v for n, v in zip(counts, values)) / sum(counts), None
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None


def format_score(score):
    value, sd = score
    if value is None:
        return "--"
    return f"{value:.1f}" if sd is None else f"{value:.1f} ± {sd:.1f}"


def latex(text):
    return text.replace("_", r"\_").replace("±", r"$\pm$").replace("Δ", r"$\Delta$")


def tables(title, rows):
    columns = ["Method", "State", "n", "RR", "ΔRR", "M-RR", *METRICS[1:]]
    keep = [i for i in range(len(columns)) if any(row[i] != "--" for row in rows)]
    table = [[row[i] for i in keep] for row in [columns, *rows]]
    md = ["### " + title, "", *["| " + " | ".join(row) + " |" for row in table]]
    md.insert(3, "|:---|:---|" + "---:|" * (len(keep) - 2))
    tex = [
        r"\begin{table*}[t]\centering",
        r"\caption{" + latex(title) + r". Rates (\%), $\Delta$RR (pp), $n$ runs.}",
        r"\resizebox{\linewidth}{!}{\begin{tabular}{ll" + "r" * (len(keep) - 2) + "}",
        r"\toprule",
        *[latex(" & ".join(row)) + r" \\" for row in table],
        r"\bottomrule", r"\end{tabular}}", r"\end{table*}",
    ]
    tex.insert(5, r"\midrule")
    return "\n".join(md), "\n".join(tex)


def plot(title, groups, stem):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7, 2.2 + .64 * len(groups)),
                             layout="constrained")
    fig.suptitle(title, color="black", fontsize=11)
    for ax, metric in zip(axes, ("RR", "M-RR")):
        for state, offset, color in (("Full", -.19, "white"), ("Gate", .19, "0.45")):
            scores = [statistic(runs, state, metric) for runs in groups.values()]
            values, errors = zip(*scores)
            y = [i + offset for i in range(len(groups))]
            ax.barh(y, values, height=.34, color=color, edgecolor="black", linewidth=.8,
                    label="Full" if state == "Full" else "Gate / updated",
                    xerr=[s or 0 for s in errors] if any(errors) else None, capsize=2,
                    error_kw={"ecolor": "black", "elinewidth": .9})
        ax.set_xlabel(metric + " (%)")
        ax.set_yticks(range(len(groups)), [LABELS.get(k, k) for k in groups])
        ax.set_xticks(range(0, 101, 25))
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncols=2, frameon=False)
    for ext in (".png", ".pdf"):
        fig.savefig(stem.with_suffix(ext), dpi=600, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inputs", type=Path, nargs="+", help="Summary files or run directories")
    mode.add_argument("--smoke-test", action="store_true", help="Read only the built-in fixture")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    default = SAMPLES / "smoke_out" if args.smoke_test else Path("outputs/report")
    panels = defaultdict(lambda: defaultdict(list))
    manifests = {}
    for record in load_runs(args.inputs):
        key = record["dataset"], record["backbone"]
        protocol = record["eval_sha256"], record.get("slots")
        if manifests.setdefault(key, protocol) != protocol:
            raise ValueError(f"Inconsistent evaluation manifests: {key}")
        group = panels[key][record["method"]]
        if any(r["seed"] == record["seed"] for r in group):
            raise ValueError(f"Duplicate training seed for {key}, {record['method']}")
        if record["Full"]["RR"] is None or record["Gate"]["RR"] is None:
            raise ValueError("Missing paired target recovery data")
        group.append(record)

    dest = output_dir(args.output_dir or default, synthetic=args.smoke_test)
    md = ["Rates in %, ΔRR in percentage points. n counts runs. ± denotes sample SD. "
          "CLEAR auxiliary metrics are pooled over valid questions. -- indicates missing data."]
    tex = ["% Requires booktabs and graphicx. CLEAR auxiliary metrics pool valid questions."]
    if args.smoke_test:
        tex.insert(0, "% " + SMOKE)
    for i, ((dataset, backbone), groups) in enumerate(sorted(panels.items()), 1):
        title = f"{dataset} / {backbone}"
        rows = []
        for method, runs in groups.items():
            for state in ("Full", "Gate"):
                label = "Updated" if method in BASELINES and state == "Gate" else state
                scores = [format_score(statistic(runs, state, m))
                          for m in ("RR", "M-RR", *METRICS[1:])]
                delta = "--" if state == "Full" else format_score(statistic(runs, state, "ΔRR"))
                rows.append([LABELS.get(method, method), label, str(len(runs)),
                             scores[0], delta, *scores[1:]])
        markdown, latex_table = tables(title, rows)
        md.append(markdown)
        tex.append(latex_table)
        plot(title, groups, dest / f"metrics_{i}")
    for name, parts in (("summary.md", md), ("summary.tex", tex)):
        (dest / name).write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(f"{SMOKE if args.smoke_test else 'Paired runs'}: {len(panels)} report(s) in {dest}")


if __name__ == "__main__":
    main()
