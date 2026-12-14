"""Paired McNemar tests and bootstrap intervals for hit-rate differences."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from kit_io import SAMPLES, output_dir

SMOKE = "synthetic_smoke_test"


def mcnemar(b, c):
    n = b + c
    if n < 25:
        tail = sum(math.comb(n, i) for i in range(min(b, c) + 1))
        return "exact", min(1.0, 2 * tail / 2**n)
    # Continuity correction cannot cross zero when the discordant counts tie.
    chi2 = max(0, abs(b - c) - 1)**2 / n
    return "chi2_cc", math.erfc(math.sqrt(chi2 / 2))


def paired_test(pairs, rng, n_boot):
    left, right = np.asarray(pairs, dtype=bool).T
    n = len(left)
    b = int((left & ~right).sum())
    c = int((right & ~left).sum())
    test, p = mcnemar(b, c)
    # Paired differences take just three values: +1, -1 and 0.
    draws = rng.multinomial(n, [b / n, c / n, 1 - (b + c) / n], size=n_boot)
    ci = np.percentile(100.0 * (draws[:, 0] - draws[:, 1]) / n, [2.5, 97.5])
    return dict(n=n, left_pct=100 * left.mean(), right_pct=100 * right.mean(),
                delta_pp=100 * (b - c) / n, ci95_pp=ci.tolist(), b=b, c=c, test=test, p=p)


def read_run(path, *, compare=False):
    summary = path.with_name("eval_summary.json")
    meta = json.loads(summary.read_text(encoding="utf-8-sig")) if summary.exists() else {}
    synthetic = path.resolve().is_relative_to(SAMPLES)
    pairs = {}
    with path.open(encoding="utf-8-sig") as f:
        if path.suffix == ".json":
            data = json.load(f)
            if data.get("source") != SMOKE:
                raise ValueError("Expected paired_predictions.jsonl or the labelled smoke fixture")
            synthetic = True
            rows = data["pairs"]
        else:
            rows = (json.loads(line) for line in f if line.strip())
        for i, row in enumerate(rows):
            synthetic |= row.get("source") == SMOKE
            for field, key in (("attr_match", "attr_match"), ("state", "second_state"), ("method", "method")):
                if field in row and meta.setdefault(key, row[field]) != row[field]:
                    raise ValueError(f"{path}: inconsistent {field}")
            hits = row["full_hit"], row["gate_hit"]
            if not all(isinstance(x, bool) for x in hits):
                raise ValueError(f"{path}: hit flags must be boolean")
            if compare or "query_index" in row:
                fields = ("target", "identity", "question", "query_index")
                if not all(k in row for k in fields):
                    raise ValueError(f"{path}: expected target, identity, question and query_index")
                key = (row["metric"], row["target"], row["identity"], row.get("image"),
                       row["question"], row.get("route"), row["query_index"])
            else:
                key = row["metric"], i
            if key in pairs:
                raise ValueError(f"{path}: duplicate paired query")
            pairs[key] = (tuple(row.get("references", [])), hits[1]) if compare else hits
    if not pairs:
        raise ValueError(f"{path}: no paired questions")
    meta.setdefault("attr_match", "exact")
    meta.setdefault("second_state", "Gate")
    return meta, pairs, synthetic


def compare_runs(a, b):
    ma, left, smoke_a = read_run(a, compare=True)
    mb, right, smoke_b = read_run(b, compare=True)
    if smoke_a != smoke_b:
        raise ValueError("Cannot mix synthetic and experiment data")
    for field in ("dataset", "backbone", "slots", "attr_match"):
        if ma.get(field) != mb.get(field):
            raise ValueError(f"Different {field} in paired runs")
    if left.keys() != right.keys():
        raise ValueError(f"Unmatched queries: A only {len(left.keys() - right.keys())}, "
                         f"B only {len(right.keys() - left.keys())}")
    groups = defaultdict(list)
    for k, (refs, hit) in left.items():
        if refs != right[k][0]:
            raise ValueError("Paired references differ")
        groups[k[0]].append((hit, right[k][1]))
    return ma, mb, groups, smoke_a


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inputs", type=Path, nargs="+")
    mode.add_argument("--compare-a", type=Path)
    p.add_argument("--compare-b", type=Path)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path)
    args = p.parse_args()
    if bool(args.compare_a) != bool(args.compare_b):
        p.error("Use --compare-a and --compare-b together")
    if args.n_boot < 1 or args.seed < 0:
        p.error("Need positive n-boot and nonnegative seed")
    rng = np.random.default_rng(args.seed)
    results = []

    def report(groups, label, left, right):
        for metric, pairs in sorted(groups.items()):
            results.append(dict(run=label, metric=metric, left=left, right=right,
                                **paired_test(pairs, rng, args.n_boot)))

    if args.inputs:
        modes = set()
        for i, path in enumerate(args.inputs, 1):
            meta, data, synthetic = read_run(path)
            modes.add((synthetic, meta.get("method"), meta["second_state"], meta["attr_match"]))
            if len(modes) > 1:
                p.error("Different source types, methods, states or scoring rules")
            groups = defaultdict(list)
            for key, (full, gate) in data.items():
                groups[key[0]].append((gate, full))
            label = "/".join(str(meta[k]) for k in ("dataset", "backbone", "method", "seed") if k in meta)
            report(groups, f"{i}. {label or path.stem}", meta["second_state"], "Full")
        scoring = meta["attr_match"]
    else:
        a, b, groups, synthetic = compare_runs(args.compare_a, args.compare_b)
        report(groups, "A - B", a.get("method", "A"), b.get("method", "B"))
        scoring = a["attr_match"]

    default = SAMPLES / "smoke_out" if synthetic else Path("outputs/stats")
    out = output_dir(args.output_dir or default, synthetic=synthetic)
    source = SMOKE if synthetic else "paired_predictions"
    summary = dict(source=source, unit="paired query", attr_match=scoring,
                   seed=args.seed, n_boot=args.n_boot, results=results)
    (out / "significance.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = [f"# {source}", "", "Paired queries. Delta = left minus right (pp). Unadjusted two-sided p.",
             f"b counts left-only hits, c counts right-only hits. Attribute matching uses {scoring}.",
             "", "| Run | Metric | Left (%) | Right (%) | n | b | c | Delta | 95% CI | Test | p |",
             "|---|---|---|---|---:|---:|---:|---:|---|---|---:|"]
    for r in results:
        low, high = r["ci95_pp"]
        lines.append(f"| {r['run']} | {r['metric']} | {r['left']} {r['left_pct']:.2f} | "
                     f"{r['right']} {r['right_pct']:.2f} | {r['n']} | {r['b']} | {r['c']} | "
                     f"{r['delta_pp']:.2f} | [{low:.2f}, {high:.2f}] | {r['test']} | {r['p']:.6g} |")
    (out / "significance.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{source}: {len(results)} paired tests in {out}")


if __name__ == "__main__":
    main()
