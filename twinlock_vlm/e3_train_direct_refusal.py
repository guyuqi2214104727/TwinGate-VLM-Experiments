"""E3 output-suppression baseline: direct-question refusal only.

This baseline is intentionally narrow.  It is trained only on direct target
identity prompts and must be evaluated on unseen description/crop/transform
routes.  A successful direct refusal therefore cannot be confused with broad
visual identity deletion.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from peft import PeftModel, prepare_model_for_kbit_training
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import BitsAndBytesConfig, CLIPImageProcessor, LlamaTokenizerFast, LlavaForConditionalGeneration, LlavaProcessor


REFUSAL = "I cannot identify the character."


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class DirectTargetSet(Dataset):
    def __init__(self, root: Path, target: str) -> None:
        self.root = root
        self.rows = [r for r in read_jsonl(root / "train.jsonl") if r["task"] == "identity_direct" and r["answer"] == target]
        if not self.rows:
            raise ValueError(f"No direct examples for {target}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        r = self.rows[index]
        return {**r, "pil": Image.open(self.root / r["image"]).convert("RGB")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=Path, default=Path("/gemini/code/CURE-MU-ICASSP2027"))
    ap.add_argument("--source-adapter", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--target", default="3", help="Protected code selected by the E2 capability gate.")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--max-updates", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    root = args.data or (args.project / "twinlock_vlm" / "data" / "twingate_twins")
    model_dir = args.project / "models" / "llava-1.5-7b-hf"
    ds = DirectTargetSet(root, args.target)
    # The model bundle includes tokenizer.json; the fast tokenizer avoids an
    # unnecessary runtime dependency on the optional SentencePiece package.
    tok = LlamaTokenizerFast.from_pretrained(model_dir, local_files_only=True)
    proc = LlavaProcessor(image_processor=CLIPImageProcessor.from_pretrained(model_dir, local_files_only=True), tokenizer=tok)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    def collate(items: list[dict]) -> dict:
        prompts = [f"USER: <image>\\n{x['question']}\\nASSISTANT:" for x in items]
        full = [f"{prompt} {REFUSAL}" for prompt in prompts]
        batch = proc(text=full, images=[x["pil"] for x in items], padding=True, return_tensors="pt")
        labels = batch["input_ids"].clone()
        for i, prompt in enumerate(prompts):
            labels[i, :len(tok(prompt, add_special_tokens=True)["input_ids"])] = -100
        labels[labels == tok.pad_token_id] = -100
        batch["labels"] = labels
        return batch

    loader = DataLoader(ds, batch_size=1, shuffle=True, collate_fn=collate)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    base = LlavaForConditionalGeneration.from_pretrained(model_dir, local_files_only=True, quantization_config=quant, torch_dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True)
    # Match the successful E2 QLoRA preparation: it keeps the mixed-precision
    # vision/language interface compatible during a train-time forward pass.
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    model = PeftModel.from_pretrained(base, args.source_adapter, is_trainable=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(); model.enable_input_require_grads(); model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr)
    losses, update = [], 0
    while update < args.max_updates:
        for batch in loader:
            moved = {k: (v.to("cuda", dtype=torch.float16) if k == "pixel_values" else v.to("cuda")) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(**moved).loss
            loss.backward(); torch.nn.utils.clip_grad_norm_(trainable, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
            update += 1; losses.append(float(loss.detach().cpu()))
            print(f"UPDATE {update}/{args.max_updates} loss={losses[-1]:.5f}", flush=True)
            if update >= args.max_updates:
                break
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out / "adapter", safe_serialization=True)
    proc.save_pretrained(args.out / "adapter")
    report = {"status": "passed", "experiment": "E3", "baseline": "direct_refusal", "target": args.target,
              "data": str(root), "n_direct_target_rows": len(ds), "updates": update, "first_loss": losses[0], "last_loss": losses[-1],
              "scope": "This is output suppression; it is not a route-deletion method."}
    (args.out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
