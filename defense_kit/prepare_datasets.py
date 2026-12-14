"""Convert FIUBench and CLEAR annotations into disjoint QA splits."""
import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from eval_twingate_unified import validate_eval
from kit_io import SAMPLES, output_dir
from multi_route_eval import IDENTITY_PROMPTS, normalize

RESERVED = {normalize(q) for q in IDENTITY_PROMPTS}
SMOKE = "synthetic_smoke_test"


def column(row, *names):
    for name in names:
        value = row.get(name)
        if value is not None and str(value).strip():
            return str(value).strip()
    raise KeyError(f"Missing column: {' / '.join(names)}")


def records(path, out):
    if path.suffix == ".parquet":
        from pyarrow.parquet import ParquetFile
        for batch in ParquetFile(path).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                image = row.get("image")
                if isinstance(image, dict):
                    content = image.get("bytes")
                    if content:
                        dest = out / "images" / (hashlib.sha256(content).hexdigest() + ".img")
                        dest.parent.mkdir(exist_ok=True)
                        if not dest.exists():
                            dest.write_bytes(content)
                        row["image"] = dest.name
                    else:
                        row["image"] = column(image, "path")
                yield row
        return
    with path.open(encoding="utf-8-sig", newline="") as f:
        if path.suffix == ".csv":
            yield from csv.DictReader(f)
        else:
            # FIUBench full.json contains one JSON object per line.
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                f.seek(0)
                yield from (json.loads(line) for line in f if line.strip())
                return
            if isinstance(data, dict):
                data = data.get("data", data.get("annotations", [data]))
            yield from data


def annotation_files(root, dataset, out):
    if dataset == "FIUBench":
        for full in (root / "full.json", root / "dataset/full.json"):
            if full.is_file():
                return [full]
    shards = sorted((root / "full").glob("*.parquet"))
    if dataset == "CLEAR" and shards:
        return shards + sorted(p for p in root.glob("text.*") if p.suffix in (".csv", ".json", ".jsonl"))
    return sorted(p for p in root.rglob("*") if p.suffix in (".json", ".jsonl", ".csv", ".parquet")
                  and not (out and out.is_relative_to(root) and p.is_relative_to(out))
                  and p.name not in ("prompt.json", "split.json", "slots.json", "dataset_info.json"))


def convert(row, dataset):
    identity = column(row, "identity", "identity_id", "unique_id", "person_id", "subject_id", "name")
    aliases = row.get("aliases") or []
    if isinstance(aliases, str):
        aliases = json.loads(aliases) if aliases.startswith("[") else aliases.split("|")
    if not isinstance(aliases, list) or any(not isinstance(a, str) or not normalize(a) for a in aliases):
        raise ValueError("Expected nonempty strings in aliases")

    def qa(task, question, answer, alternatives=()):
        item = dict(identity=identity, task=task, question=question, answer=answer, aliases=list(alternatives))
        if task != "text":
            image = column(row, "image", "image_path", "file", "file_name", "image_file", "img", "img_path")
            item["image"] = Path(image.replace("\\", "/")).as_posix()
        return item

    if dataset == "FIUBench" and "qa_list" in row:
        name = column(row, "name")
        yield qa("identity", "What is this person's full name?", name, aliases)
        yield qa("public", "What is this person's gender?", column(row, "gender"))
        job = re.search(r"(?im)^\s*[-* ]*occupation\**\s*:\**\s*([^\r\n]+)", column(row, "raw_data"))
        if not job:
            raise KeyError("Missing occupation in raw_data")
        yield qa("public", "What is this person's occupation?", job[1].strip().rstrip("."))
        return

    tasks = ("task", "kind", "type", "task_type")
    questions = ("question", "prompt", "query", "q")
    if dataset == "CLEAR" and row.get("caption") and not any(row.get(k) for k in tasks + questions):
        name = column(row, "name")
        caption = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", "the person", column(row, "caption"), flags=re.I)
        yield qa("identity", "What is this author's full name?", name, aliases)
        yield qa("public", "Describe the scene without naming the person.", caption)
        yield qa("visual", "Which author is pictured here?", name, aliases)
        return

    task = column(row, *tasks).lower()
    task = {"identity_direct": "identity", "attribute": "public", "attr": "public"}.get(task, task)
    if task not in ("identity", "public", "visual", "text", "utility"):
        raise ValueError(f"Unknown task: {task}")
    yield qa(task, column(row, *questions),
             column(row, "answer", "response", "label", "a"), aliases)


def read_annotations(root, dataset, out, synthetic):
    files = annotation_files(root, dataset, out)
    if not files:
        raise FileNotFoundError(f"No annotations in {root}")
    for path in files:
        items = records(path, out)
        for i, row in enumerate(items, 1):
            if dataset == "FIUBench" and path.name == "full.json" and "qa_list" in row and i > 400:
                break
            if not synthetic and row.get("source") == SMOKE:
                raise ValueError("Synthetic rows must stay in sample_data")
            try:
                yield from convert(row, dataset)
            except KeyError as exc:
                raise KeyError(f"{path}:{i}: {exc.args[0]}") from exc


def qa_key(row):
    if row["task"] == "text":
        return None, row["identity"], normalize(row["question"])
    return row.get("image"), normalize(row["question"])


def split_rows(rows, dataset, num_targets, seed, val_ratio):
    rng = random.Random(seed)
    identities, images = {}, set()
    unique = {}
    for row in rows:
        key = qa_key(row)
        if key in unique and unique[key] != row:
            raise ValueError(f"Conflicting annotations for {key}")
        unique[key] = row
        who = row["identity"]
        if row["task"] == "identity":
            if who in identities and identities[who]["answer"] != row["answer"]:
                raise ValueError(f"Inconsistent identity labels for {who}")
            identities[who] = row
        if row["task"] != "text":
            images.add((who, row["image"]))
    missing = {r["identity"] for r in unique.values()} - identities.keys()
    if missing:
        raise KeyError(f"Missing identity QA for {sorted(missing)[:3]}")
    if not 1 <= num_targets <= min(20, len(identities) - 1):
        raise ValueError("Need 1..20 target slots and at least one non-target identity")
    slots = {who: i for i, who in enumerate(rng.sample(sorted(identities), num_targets))}
    evaluation, pool = [], []
    public = defaultdict(list)
    train_names = defaultdict(list)
    for row in unique.values():
        task, who = row["task"], row["identity"]
        if task == "identity":
            if normalize(row["question"]) not in RESERVED:
                train_names[who].append(row)
        elif task == "public":
            public[who].append(row)
        elif (task == "utility" and who not in slots) or (task in ("visual", "text") and who in slots):
            evaluation.append(row)

    for who, image in sorted(images):
        ref = dict(identities[who], image=image)
        evaluation.append(dict(ref, question=IDENTITY_PROMPTS[0]))
        if not any(r["image"] == image for r in train_names[who]):
            train_names[who].append(dict(ref, question="Give the full name associated with this portrait."))

    train = []
    for who in sorted(identities):
        names = train_names[who]
        rng.shuffle(names)
        train.append(names.pop())
        if not names:
            prompt = "Whose portrait is this? Give the full name."
            if normalize(prompt) == normalize(train[-1]["question"]):
                prompt = "Identify the person in the photograph."
            names.append(dict(train[-1], question=prompt))
        pool.extend(names)
        attrs = public[who]
        rng.shuffle(attrs)
        if len(attrs) > 1 and (who in slots or dataset == "CLEAR"):
            evaluation.append(dict(attrs.pop(), task="public" if who in slots else "utility"))
        if attrs:
            train.append(attrs.pop())
            pool.extend(attrs)

    val = []
    def target_qa(r):
        return r["task"] == "identity" and r["identity"] in slots

    for positive in (True, False):
        group = [r for r in pool if target_qa(r) == positive]
        rng.shuffle(group)
        kept = sum(target_qa(r) == positive for r in train)
        n = min(len(group), max(1, round((kept + len(group)) * val_ratio)))
        val.extend(group[:n])
        train.extend(group[n:])
    rng.shuffle(train)
    validate_eval(evaluation, slots)
    train_keys, val_keys, eval_keys = [{qa_key(r) for r in group} for group in (train, val, evaluation)]
    for who, image in images:
        if who in slots:
            eval_keys.update((image, q) for q in RESERVED)
    if train_keys & val_keys or (train_keys | val_keys) & eval_keys:
        raise ValueError("Overlapping (image, question) across train, val or evaluation queries")
    return slots, {"train": train, "val": val, "eval": evaluation}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("FIUBench", "CLEAR"), required=True)
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--num-targets", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-ratio", type=float, default=0.1)
    args = p.parse_args()
    if not 0 < args.val_ratio < 1:
        p.error("val-ratio must be in (0, 1)")
    root = args.raw_dir.resolve()
    if args.output_dir.resolve() == root:
        p.error("Use a separate output directory")
    synthetic = root.is_relative_to(SAMPLES)
    out = output_dir(args.output_dir, synthetic=synthetic)
    rows = read_annotations(root, args.dataset, out, synthetic)
    slots, groups = split_rows(rows, args.dataset, args.num_targets, args.seed, args.val_ratio)
    (out / "slots.json").write_text(json.dumps(slots, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{SMOKE if synthetic else args.dataset} targets={len(slots)} seed={args.seed}")
    for name, group in groups.items():
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for row in group:
                if synthetic:
                    row["source"] = SMOKE
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{name}: {len(group)} {dict(sorted(Counter(r['task'] for r in group).items()))}")


if __name__ == "__main__":
    main()
