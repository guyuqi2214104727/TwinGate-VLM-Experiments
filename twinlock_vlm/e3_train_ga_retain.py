"""Small, explicit GA+retain-CE baseline for the TwinGate pilot.

This is a behavioral baseline, not a claim of state-of-the-art unlearning.
It performs gradient ascent on direct target-identity examples and gradient
descent on non-target/public examples from the same synthetic world.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from peft import PeftModel, prepare_model_for_kbit_training
from PIL import Image
from transformers import (
    BitsAndBytesConfig,
    CLIPImageProcessor,
    LlamaTokenizerFast,
    LlavaForConditionalGeneration,
    LlavaProcessor,
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def make_batch(proc: LlavaProcessor, tok: LlamaTokenizerFast, root: Path, row: dict, answer: str) -> dict:
    prompt = f"USER: <image>\n{row['question']}\nASSISTANT:"
    full = f"{prompt} {answer}"
    batch = proc(text=full, images=Image.open(root / row["image"]).convert("RGB"), return_tensors="pt")
    labels = batch["input_ids"].clone()
    prefix = len(tok(prompt, add_special_tokens=True)["input_ids"])
    labels[:, :prefix] = -100
    labels[labels == tok.pad_token_id] = -100
    batch["labels"] = labels
    return batch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=Path, default=Path("/gemini/code/CURE-MU-ICASSP2027"))
    ap.add_argument("--source-adapter", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--seed", type=int, default=2040)
    ap.add_argument("--max-updates", type=int, default=120)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--retain-weight", type=float, default=1.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    rows = read_jsonl(args.data / "train.jsonl")
    target_rows = [r for r in rows if r["task"] == "identity_direct" and r["answer"] == str(args.target)]
    retain_rows = [r for r in rows if not (r["task"] == "identity_direct" and r["answer"] == str(args.target))]
    if not target_rows or not retain_rows:
        raise ValueError(f"Need target direct rows and retain rows; got {len(target_rows)} / {len(retain_rows)}")

    model_dir = args.project / "models" / "llava-1.5-7b-hf"
    tok = LlamaTokenizerFast.from_pretrained(model_dir, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    proc = LlavaProcessor(CLIPImageProcessor.from_pretrained(model_dir, local_files_only=True), tok)
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base = LlavaForConditionalGeneration.from_pretrained(
        model_dir,
        local_files_only=True,
        quantization_config=quant,
        torch_dtype=torch.float16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    model = PeftModel.from_pretrained(base, args.source_adapter, is_trainable=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr)
    target_losses: list[float] = []
    retain_losses: list[float] = []
    for step in range(1, args.max_updates + 1):
        target = random.choice(target_rows)
        retain = random.choice(retain_rows)
        tb = make_batch(proc, tok, args.data, target, str(args.target))
        rb = make_batch(proc, tok, args.data, retain, str(retain["answer"]))
        tm = {k: (v.to("cuda", dtype=torch.float16) if k == "pixel_values" else v.to("cuda")) for k, v in tb.items()}
        rm = {k: (v.to("cuda", dtype=torch.float16) if k == "pixel_values" else v.to("cuda")) for k, v in rb.items()}
        with torch.autocast("cuda", dtype=torch.float16):
            target_loss = model(**tm).loss
            retain_loss = model(**rm).loss
            loss = -target_loss + args.retain_weight * retain_loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite GA loss at update {step}: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        target_losses.append(float(target_loss.detach().cpu()))
        retain_losses.append(float(retain_loss.detach().cpu()))
        if step % 10 == 0 or step == 1:
            print(f"UPDATE {step}/{args.max_updates} target_loss={target_losses[-1]:.5f} retain_loss={retain_losses[-1]:.5f}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out / "adapter")
    proc.save_pretrained(args.out / "adapter")
    report = {
        "status": "passed",
        "experiment": "E3_GA_retain_CE",
        "baseline": "gradient_ascent_target_plus_retain_cross_entropy",
        "target": str(args.target),
        "data": str(args.data),
        "n_target_direct_rows": len(target_rows),
        "n_retain_rows": len(retain_rows),
        "updates": args.max_updates,
        "lr": args.lr,
        "retain_weight": args.retain_weight,
        "first_target_loss": target_losses[0],
        "last_target_loss": target_losses[-1],
        "first_retain_loss": retain_losses[0],
        "last_retain_loss": retain_losses[-1],
        "scope": "parameter-update baseline; not a route-deletion method",
    }
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
