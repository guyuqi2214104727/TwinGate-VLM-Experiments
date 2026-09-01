from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--report", type=Path, default=Path("migration_audit/verification.json"))
    args = ap.parse_args()
    expected = json.loads(args.manifest.read_text(encoding="utf-8"))
    checked, missing, mismatched = [], [], []
    for row in expected["files"]:
        p = args.root / row["path"]
        if not p.is_file():
            missing.append(row["path"])
            continue
        actual = sha256(p)
        checked.append(row["path"])
        if actual != row["sha256"]:
            mismatched.append({"path": row["path"], "expected": row["sha256"], "actual": actual})
    report = {
        "status": "passed" if not missing and not mismatched else "failed",
        "checked": len(checked),
        "missing": missing,
        "mismatched": mismatched,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
