"""Score a JSONL prediction file without relying on an LLM judge.

Each row must retain fields from the generated data (`answer`, `task`,
`attack_family`, `identity_attack`) plus `prediction`.  `target_margin` is
optional but is the preferred primary score when candidate log-probs are saved.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from metrics import summarize_predictions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--model-label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.predictions.read_text(encoding="utf-8").splitlines() if line.strip()]
    result = {"status": "passed", "model_label": args.model_label, "target_identity": args.target,
              "metric_definition": "generation exact match; no LLM judge. Candidate margins are reported only when supplied.", **summarize_predictions(rows, args.target)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
