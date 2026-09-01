from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
INCLUDE = [ROOT / "twinlock_vlm", ROOT / "inspect_slotgate_checkpoint.py"]
EXCLUDE_PARTS = {"__pycache__", ".git", "hf_cache", "checkpoints"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


files = []
for item in INCLUDE:
    paths = [item] if item.is_file() else item.rglob("*")
    for p in paths:
        if not p.is_file() or any(part in EXCLUDE_PARTS for part in p.parts):
            continue
        if p.name == "LOCAL_MIGRATION_MANIFEST.json":
            continue
        rel = p.relative_to(ROOT).as_posix()
        files.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha256(p)})

manifest = {
    "schema": "twingate.migration.v1",
    "source": "local verified working copy; excludes unavailable remote checkpoints/model cache",
    "destination_project": "TwinGate-ICLR2027-Yuqi",
    "files": sorted(files, key=lambda x: x["path"]),
}
out = ROOT / "twinlock_vlm" / "migration" / "LOCAL_MIGRATION_MANIFEST.json"
out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"files": len(files), "bytes": sum(x["bytes"] for x in files), "manifest": str(out)}, ensure_ascii=False))
