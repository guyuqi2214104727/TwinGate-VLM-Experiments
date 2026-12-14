"""Train a change-only LoRA from an identity-learned source, with 1:1 retention."""
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from kit_io import output_dir, read_rows, read_slots
from vlm_runtime import (REFUSAL, answer_loss, load_frozen, optimize_epoch, parser,
                         setup_training, source_signature)


def add_update(model, has_source, checkpoint=None):
    from peft import LoraConfig, PeftModel, get_peft_model

    if checkpoint is None:
        config = LoraConfig(r=8, lora_alpha=32, lora_dropout=0.05, bias="none",
                            task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"],
                            exclude_modules=r".*(vision_tower|visual)\..*")
        if has_source:
            model.add_adapter("delta", config)
        else:
            model = get_peft_model(model, config, adapter_name="delta")
    elif has_source:
        model.load_adapter(str(checkpoint), adapter_name="delta", local_files_only=True)
    else:
        model = PeftModel.from_pretrained(model, str(checkpoint), adapter_name="delta",
                                          local_files_only=True)
    if has_source:
        model.base_model.set_adapter(["source", "delta"])
    model.requires_grad_(False).eval()
    if checkpoint is None:
        for name, param in model.named_parameters():
            if ".delta." in name:
                param.data = param.data.float()
                param.requires_grad_(True)
    return model


def forget_objective(method, nll, ref_nll=None, beta=0.1):
    if method == "refusal_sft":
        return nll
    if method == "ga_retain":
        return -nll
    if method == "npo_retain":
        return (-2.0 / beta) * F.logsigmoid(beta * (nll - ref_nll))
    raise ValueError(method)


def split(rows, slots):
    forget, retain = [], []
    for row in rows:
        if row["task"] == "identity" and row["identity"] in slots:
            forget.append(row)
        else:
            retain.append(row)
    if not forget or not retain:
        raise ValueError("Need both target identity and retain questions")
    return forget, retain


def main():
    p = parser(__doc__, lr=2e-5)
    p.add_argument("--method", choices=("refusal_sft", "ga_retain", "npo_retain"), required=True)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--val-jsonl", type=Path, help="Select the epoch minimizing the same held-out objective")
    args = p.parse_args()
    setup_training(args)
    if args.batch_size % 2 or args.beta <= 0:
        p.error("Use an even batch size and positive beta")
    slots = read_slots(args.slot_map_json)
    train = split(read_rows(args.train_jsonl, args.image_root, slots), slots)
    valid = None
    if args.val_jsonl:
        valid = split(read_rows(args.val_jsonl, args.image_root, slots), slots)
        def keys(groups):
            return {(r["image"], r["question"]) for group in groups for r in group}
        if keys(train) & keys(valid):
            p.error("Validation and training share image-question pairs")
    out = output_dir(args.output_dir)
    model, processor = load_frozen(args)
    references = {}
    if args.method == "npo_retain":
        with torch.no_grad():
            for row in train[0] + (valid[0] if valid else []):
                references[id(row)] = answer_loss(model, processor, args, row, row["answer"]).item()
        print(f"Cached {len(references)} reference NLLs on CPU", flush=True)

    model = add_update(model, bool(args.source_adapter))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)

    def objective(sample):
        row, forget = sample
        answer = REFUSAL if forget and args.method == "refusal_sft" else row["answer"]
        nll = answer_loss(model, processor, args, row, answer)
        if not forget:
            return nll
        return forget_objective(args.method, nll, references.get(id(row)), args.beta)

    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        for pool in train:
            random.shuffle(pool)
        samples = [(pool[i % len(pool)], pool is train[0])
                   for i in range(max(map(len, train))) for pool in train]
        # Enable dropout on the update alone. The source model stays in evaluation mode.
        for name, layer in model.named_modules():
            if name.endswith("lora_dropout.delta"):
                layer.train()
        mean = optimize_epoch(optimizer, samples, objective, args.batch_size)
        print(f"epoch={epoch} loss={mean:.6f}", flush=True)
        if valid:
            model.eval()
            with torch.no_grad():
                score = sum(sum(objective((r, pool is valid[0])).item() for r in pool) / len(pool)
                            for pool in valid) / 2
            print(f"validation={score:.6f}", flush=True)
            if not torch.isfinite(torch.tensor(score)):
                raise FloatingPointError("Non-finite validation loss")
            if score >= best:
                continue
            best = score
        elif epoch != args.epochs:
            continue
        model.save_pretrained(out, selected_adapters=["delta"], save_embedding_layers=False)
        meta = dict(method=args.method, backbone=args.backbone, seed=args.seed, slots=slots,
                    epoch=epoch, validation=best if valid else None, source=source_signature(args),
                    lr=args.lr, batch_size=args.batch_size, beta=args.beta)
        (out / "baseline.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
