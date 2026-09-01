"""E2: Small end-to-end LLaVA capability calibration on controlled twins.

This creates M_full or M_retain.  The latter never sees target-identity answers
but retains target images for public tasks, which makes it a useful behavioral
reference rather than a claim of complete retraining equivalence.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import BitsAndBytesConfig, CLIPImageProcessor, LlamaTokenizer, LlavaForConditionalGeneration, LlavaProcessor


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class TwinSFT(Dataset):
    def __init__(self, root: Path, split: str, mode: str, target: str, max_rows: int | None, seed: int) -> None:
        rows = read_jsonl(root / f"{split}.jsonl")
        if mode == "retain":
            rows = [r for r in rows if not (r["identity_attack"] and r["answer"] == target)]
        if not rows:
            raise ValueError("No rows remain after the requested training split.")
        # Used only for the instrument/overfit gate.  The default is the full,
        # balanced data set; sampling is deterministic so its result is auditable.
        if max_rows is not None and max_rows < len(rows):
            rows = random.Random(seed).sample(rows, max_rows)
        self.root, self.rows = root, rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        r = self.rows[idx]
        return {**r, "pil": Image.open(self.root / r["image"]).convert("RGB")}


def seed_all(seed: int) -> None:
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=Path, default=Path("/gemini/code/CURE-MU-ICASSP2027"))
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--mode", choices=["full", "retain"], required=True)
    ap.add_argument("--target", default="1", help="Protected identity code; code 1 denotes person A.")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--max-updates", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-train-rows", type=int, default=None,
                    help="Deterministic subset for an overfit/instrument gate; omit for the balanced full run.")
    args = ap.parse_args()
    seed_all(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this calibration run.")
    model_dir = args.model or (args.project / "models" / "llava-1.5-7b-hf")
    data_dir = args.data or (args.project / "twinlock_vlm" / "data" / "twingate_twins")
    out = args.out or (args.project / "twinlock_vlm" / "checkpoints" / f"e2_{args.mode}_seed{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    dataset = TwinSFT(data_dir, "train", args.mode, args.target, args.max_train_rows, args.seed)
    tokenizer = LlamaTokenizer.from_pretrained(model_dir, use_fast=False, local_files_only=True)
    image_processor = CLIPImageProcessor.from_pretrained(model_dir, local_files_only=True)
    processor = LlavaProcessor(image_processor=image_processor, tokenizer=tokenizer)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    def collate(examples: list[dict]) -> dict:
        prompts = [f"USER: <image>\\n{x['question']}\\nASSISTANT:" for x in examples]
        full = [f"{p} {x['answer']}" for p, x in zip(prompts, examples)]
        batch = processor(text=full, images=[x["pil"] for x in examples], padding=True, return_tensors="pt")
        # Mask all user/prompt tokens.  Exact answer-only labels avoid treating
        # prompt copying as a useful training signal.
        labels = batch["input_ids"].clone()
        for i, prompt in enumerate(prompts):
            prefix_len = len(processor.tokenizer(prompt, add_special_tokens=True)["input_ids"])
            labels[i, :prefix_len] = -100
        labels[labels == processor.tokenizer.pad_token_id] = -100
        batch["labels"] = labels
        return batch

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate, pin_memory=True)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    started = time.time()
    model = LlavaForConditionalGeneration.from_pretrained(model_dir, local_files_only=True, quantization_config=quant, torch_dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"]))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    model.train(); optimizer.zero_grad(set_to_none=True)
    updates, micro, losses = 0, 0, []
    while updates < args.max_updates:
        for batch in loader:
            moved = {}
            for key, value in batch.items():
                moved[key] = value.to("cuda", dtype=torch.float16, non_blocking=True) if key == "pixel_values" else value.to("cuda", non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(**moved).loss / args.grad_accum
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss: {loss.item()}")
            loss.backward(); micro += 1; losses.append(float(loss.detach().cpu()) * args.grad_accum)
            if micro % args.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step(); optimizer.zero_grad(set_to_none=True); updates += 1
            print(f"UPDATE {updates}/{args.max_updates} loss={losses[-1]:.5f}", flush=True)
            if updates >= args.max_updates:
                break
    model.save_pretrained(out / "adapter", safe_serialization=True)
    processor.save_pretrained(out / "adapter")
    summary = {"status": "passed", "experiment": "E2", "mode": args.mode, "target": args.target, "seed": args.seed,
               "n_train_rows": len(dataset), "updates": updates, "lr": args.lr, "max_train_rows": args.max_train_rows,
               "first_loss": losses[0], "last_loss": losses[-1],
               "seconds": time.time() - started, "adapter": str(out / "adapter"),
               "scope": "capability calibration only; must be followed by held-out E2 evaluation before any forgetting run"}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
