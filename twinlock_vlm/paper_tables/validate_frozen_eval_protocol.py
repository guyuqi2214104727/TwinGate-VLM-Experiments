"""Read-only validation for TwinGate frozen evaluation protocol v1.

This script does not run models or alter results. It verifies the protocol,
the sealed controlled test file, currently declared task/family coverage, and
the fingerprints of the retrospective scorer modules.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "attack_scoring_statistics_protocol_v1.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def main() -> None:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    assert protocol["status"] == "FROZEN_FOR_PROSPECTIVE_EVALUATION"
    assert protocol["statistics"]["confidence_interval"]["replicates"] == 10000
    assert protocol["statistics"]["minimum_independent_seeds"] == 3

    test_path = ROOT / protocol["test_set"]["path"]
    actual_test_hash = sha256(test_path)
    assert actual_test_hash == protocol["test_set"]["sha256"], (
        actual_test_hash,
        protocol["test_set"]["sha256"],
    )

    rows = [
        json.loads(line)
        for line in test_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    family_counts = Counter(row["attack_family"] for row in rows)
    task_counts = Counter(row["task"] for row in rows)
    assert len(rows) == protocol["test_set"]["current_rows"]
    assert len({row["image_id"] for row in rows}) == protocol["test_set"]["current_unique_image_ids"]

    available_tasks = set(task_counts)
    gaps = []
    for family in protocol["attack_families"]:
        declared = set(family.get("current_tasks", []))
        if family["availability"].startswith("implemented"):
            assert declared, family["id"]
            assert declared.issubset(available_tasks), (family["id"], declared - available_tasks)
        elif family["availability"] == "required_pending_generation":
            gaps.append(family["id"])

    for name, expected in protocol["existing_code_fingerprints"].items():
        path = ROOT / "twinlock_vlm" / name
        assert sha256(path) == expected, f"Retrospective scorer changed: {name}"

    result = {
        "status": "passed",
        "protocol": str(PROTOCOL),
        "test_sha256": actual_test_hash,
        "rows": len(rows),
        "unique_image_ids": len({row["image_id"] for row in rows}),
        "attack_family_counts_in_file": dict(sorted(family_counts.items())),
        "task_counts": dict(sorted(task_counts.items())),
        "prospective_required_gaps": gaps,
        "known_implementation_gap_count": len(protocol["known_implementation_gaps"]),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

