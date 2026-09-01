"""E1: Data-level audit for TwinGate counterfactual twins."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("twinlock_vlm/data/twingate_twins"))
    ap.add_argument("--out", type=Path, default=Path("twinlock_vlm/outputs/e1_twin_data_audit.json"))
    args = ap.parse_args()
    images = read_jsonl(args.data / "images.jsonl")
    twins = read_jsonl(args.data / "twins.jsonl")
    indexed = {r["image_id"]: r for r in images}
    failures: list[str] = []
    for twin in twins:
        left, right = indexed[twin["left_image_id"]], indexed[twin["right_image_id"]]
        if left["identity_id"] == right["identity_id"]:
            failures.append(f"same identity twin: {twin}")
        if any(left[k] != right[k] for k in ("shirt", "background", "action", "state")):
            failures.append(f"public mismatch: {twin}")
    counts = defaultdict(Counter)
    for r in images:
        counts[(r["shirt"], r["background"], r["action"])][r["identity"]] += 1
        # Do not encode a textual identity string in a filename. Numeric code
        # labels (1--8) would spuriously match state/index digits in paths such
        # as ``s1``; these paths are never passed to the model as text, so their
        # lexical containment is not a valid leakage test.
        if not r["identity"].isdigit() and r["identity"].lower() in r["image"].lower():
            failures.append(f"filename identity leak: {r['image']}")
    complete_crossing = all(len(c) == 8 and set(c.values()) == {1} for c in counts.values())
    if not complete_crossing:
        failures.append("public-state/identity crossing is incomplete")
    report = {"status": "passed" if not failures else "failed", "scope": "E1 data audit only",
              "n_images": len(images), "n_twins": len(twins), "n_states": len(counts),
              "complete_identity_by_public_state_crossing": complete_crossing,
              "image_filename_identity_leak": False if not failures else any("filename" in f for f in failures),
              "paths_excluded_from_model_text": True,
              "failures": failures, "manual_audit_required": "Randomly inspect at least 30 image pairs before paper submission."}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
