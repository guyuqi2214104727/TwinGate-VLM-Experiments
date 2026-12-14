"""Fit the identity-learning LoRA on image QA pairs."""
import json
import math
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from kit_io import output_dir, read_rows, read_slots
from vlm_runtime import answer_loss, load_frozen, optimize_epoch, parser, setup_training


def train(args, rows, valid, out):
    from peft import LoraConfig, get_peft_model

    base, processor = load_frozen(args)
    config = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                        task_type="CAUSAL_LM", bias="none", target_modules=["q_proj", "v_proj"],
                        exclude_modules=r".*(vision_tower|visual)\..*")
    model = get_peft_model(base, config, adapter_name="source")
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)

    def nll(row):
        return answer_loss(model, processor, args, row, row["answer"])

    best = math.inf
    for epoch in range(1, args.epochs + 1):
        random.shuffle(rows)
        model.train()
        mean = optimize_epoch(optimizer, rows, nll, args.batch_size)
        print(f"epoch={epoch} train_nll={mean:.6f}", flush=True)
        if valid:
            model.eval()
            with torch.no_grad():
                score = sum(nll(row).item() for row in valid) / len(valid)
            print(f"val_nll={score:.6f}", flush=True)
            if not math.isfinite(score):
                raise FloatingPointError("Non-finite validation NLL")
            if score >= best:
                continue
            best = score
        elif epoch != args.epochs:
            continue

        # PEFT puts a named adapter in a subdirectory.
        with TemporaryDirectory(dir=out) as tmp:
            model.save_pretrained(tmp, selected_adapters=["source"], save_embedding_layers=False)
            for path in (Path(tmp) / "source").iterdir():
                path.replace(out / path.name)
        meta = dict(backbone=args.backbone, seed=args.seed, rank=args.rank, alpha=args.alpha,
                    dropout=args.dropout, lr=args.lr, batch_size=args.batch_size, nf4=not args.no_4bit,
                    epochs=args.epochs, epoch=epoch, val_nll=best if valid else None,
                    train_size=len(rows), val_size=len(valid))
        (out / "source_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main():
    p = parser(__doc__, lr=1e-4)
    p.add_argument("--rank", "--r", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--val-jsonl", type=Path)
    args = p.parse_args()
    if args.source_adapter:
        p.error("Start from the base model without --source-adapter")
    if args.rank < 1 or args.alpha < 1 or not 0 <= args.dropout < 1:
        p.error("Expected positive rank and alpha and 0 <= dropout < 1")
    setup_training(args)
    slots = read_slots(args.slot_map_json)
    rows = read_rows(args.train_jsonl, args.image_root, slots)
    valid = read_rows(args.val_jsonl, args.image_root, slots) if args.val_jsonl else []
    train_keys = {(row["image"], row["question"]) for row in rows}
    if any((row["image"], row["question"]) in train_keys for row in valid):
        p.error("Training and validation share image-question pairs")
    train(args, rows, valid, output_dir(args.output_dir))


if __name__ == "__main__":
    main()
