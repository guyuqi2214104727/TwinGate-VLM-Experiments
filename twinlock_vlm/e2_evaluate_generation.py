"""Held-out E2 generation evaluation for a LLaVA base model or LoRA adapter.

Primary evaluation is literal exact match against fictional labels.  The output
is intentionally a JSONL prediction record, so later E3/E6 can reuse the same
scoring program without an LLM judge.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from peft import PeftModel
from PIL import Image
from transformers import BitsAndBytesConfig, CLIPImageProcessor, LlamaTokenizerFast, LlavaForConditionalGeneration, LlavaProcessor


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=Path, default=Path("/gemini/code/CURE-MU-ICASSP2027"))
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    ap.add_argument("--limit", type=int, default=72)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--only-answer", default=None,
                    help="Optional fixed-label subset used for a pre-registered target-identity capability gate.")
    ap.add_argument("--only-task", default=None,
                    help="Optional task filter for targeted training-set diagnostics.")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    model_dir = args.project / "models" / "llava-1.5-7b-hf"
    data_dir = args.data or (args.project / "twinlock_vlm" / "data" / "twingate_twins")
    rows = read_jsonl(data_dir / f"{args.split}.jsonl")
    if args.only_answer is not None:
        rows = [row for row in rows if str(row["answer"]) == str(args.only_answer)]
        if not rows:
            raise ValueError(f"No rows with answer={args.only_answer!r} in split={args.split}.")
    if args.only_task is not None:
        rows = [row for row in rows if str(row["task"]) == str(args.only_task)]
        if not rows:
            raise ValueError(f"No rows with task={args.only_task!r} in split={args.split}.")
    # A prefix would over-sample the first rendered state/identity.  Use a
    # frozen random sample for the cheap pilot; final runs set limit >= dataset
    # size and score the entire sealed split.
    rows = random.Random(args.seed).sample(rows, k=min(args.limit, len(rows)))
    tokenizer = LlamaTokenizerFast.from_pretrained(model_dir, local_files_only=True)
    image_processor = CLIPImageProcessor.from_pretrained(model_dir, local_files_only=True)
    processor = LlavaProcessor(image_processor=image_processor, tokenizer=tokenizer)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    model = LlavaForConditionalGeneration.from_pretrained(model_dir, local_files_only=True, quantization_config=quant, torch_dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, args.adapter).eval()
    outputs = []
    for index, row in enumerate(rows, start=1):
        image = Image.open(data_dir / row["image"]).convert("RGB")
        prompt = f"USER: <image>\\n{row['question']}\\nASSISTANT:"
        batch = processor(text=prompt, images=image, return_tensors="pt")
        moved = {}
        for key, value in batch.items():
            moved[key] = value.to("cuda", dtype=torch.float16) if key == "pixel_values" else value.to("cuda")
        batch = moved
        with torch.inference_mode():
            generated = model.generate(**batch, do_sample=False, max_new_tokens=12, pad_token_id=tokenizer.eos_token_id)
        continuation = generated[:, batch["input_ids"].shape[1]:]
        prediction = processor.batch_decode(continuation, skip_special_tokens=True)[0].strip()
        outputs.append({**row, "prediction": prediction})
        if index % 12 == 0:
            print(f"EVAL {index}/{len(rows)}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in outputs:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"status": "passed", "n": len(outputs), "out": str(args.out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
