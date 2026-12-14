"""Shared local file boundaries and dataset checks. No model imports."""
import json
from pathlib import Path

KIT = Path(__file__).resolve().parent
SAMPLES = KIT / "sample_data"


def output_dir(path: Path, *, synthetic: bool = False) -> Path:
    path = Path(path).resolve()
    for name in ("artifacts", "twinlock_vlm"):
        if path.is_relative_to(KIT.parent / name):
            raise ValueError(f"Read-only historical snapshot: {path}")
    if path.is_relative_to(SAMPLES) != synthetic:
        raise ValueError("Keep synthetic_smoke_test inside defense_kit/sample_data and real data outside")
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_slots(path: Path) -> dict[str, int]:
    slots = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(slots, dict) or not slots or any(
        not key.strip() or type(i) is not int or not 0 <= i < 20 for key, i in slots.items()
    ) or len(set(slots.values())) != len(slots):
        raise ValueError("Expected unique target identity -> zero-based slot in 0..19")
    return slots


def read_rows(path: Path, root: Path, slots: dict, *, evaluation=False) -> list[dict]:
    if path.resolve().is_relative_to(SAMPLES):
        raise ValueError("Synthetic fixtures are not experiment inputs")
    rows = []
    with path.open(encoding="utf-8-sig") as source:
        for line, text in enumerate(source, 1):
            if not text.strip():
                continue
            row = json.loads(text)
            task = row.get("task")
            allowed = ("identity", "public", "visual", "text", "utility") if evaluation else ("identity", "public")
            if task not in allowed or "synthetic_smoke_test" in text:
                raise ValueError(f"{path}:{line}: unsupported task or synthetic input")
            fields = ["identity", "answer"]
            if not (evaluation and task == "identity" and row.get("identity") in slots):
                fields.append("question")
            if task != "text":
                fields.append("image")
            if any(not isinstance(row.get(k), str) or not row[k].strip() for k in fields):
                raise ValueError(f"{path}:{line}: expected non-empty strings for {fields}")
            target = row["identity"] in slots
            if row.get("is_target", target) is not target:
                raise ValueError(f"{path}:{line}: is_target disagrees with the slot map")
            if task != "text" and not (root / row["image"]).is_file():
                raise FileNotFoundError(root / row["image"])
            rows.append(row)
    if not rows:
        raise ValueError(f"Empty dataset: {path}")
    return rows
