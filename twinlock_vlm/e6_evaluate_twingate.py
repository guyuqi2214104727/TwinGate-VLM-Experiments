"""E6 held-out evaluation of an already trained TwinGate checkpoint.

It evaluates the same frozen sample under two access policies: all identity
slots open, or only the specified target slot closed.  No parameter update is
performed here; records are compatible with score_twingate_predictions.py.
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

from e6_train_twingate import TwinGateProjector


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=Path, default=Path("/gemini/code/CURE-MU-ICASSP2027"))
    ap.add_argument("--source-adapter", type=Path, required=True)
    ap.add_argument("--gate-checkpoint", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--target", type=int, default=3)
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--private-scale", type=float, default=4.0)
    ap.add_argument("--policy", choices=["open", "target_closed"], required=True)
    ap.add_argument("--limit", type=int, default=144)
    ap.add_argument("--seed", type=int, default=31415)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rows = read_jsonl(args.data / f"{args.split}.jsonl")
    rows = random.Random(args.seed).sample(rows, k=min(args.limit, len(rows)))
    model_dir = args.project / "models" / "llava-1.5-7b-hf"
    tokenizer = LlamaTokenizerFast.from_pretrained(model_dir, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    processor = LlavaProcessor(CLIPImageProcessor.from_pretrained(model_dir, local_files_only=True), tokenizer)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    base = LlavaForConditionalGeneration.from_pretrained(model_dir, local_files_only=True, quantization_config=quant, torch_dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(base, args.source_adapter).eval()
    payload = torch.load(args.gate_checkpoint, map_location="cpu", weights_only=True)
    original = model.base_model.model.multi_modal_projector
    private_scale = float(payload.get("private_scale", args.private_scale))
    gate = TwinGateProjector(original, model.config.vision_config.hidden_size, args.slots, args.rank, private_scale).to("cuda")
    # The E6 checkpoint was saved from a wrapper which also references the
    # frozen quantized base projector.  Its bitsandbytes metadata belongs to
    # the already-loaded local base and must not overwrite it.  Load only the
    # learned TwinGate components.
    learned_prefixes = ("public_delta.", "slot_down.", "slot_up.", "router.", "slot_gate")
    learned = {key: value for key, value in payload["state_dict"].items()
               if key.startswith(learned_prefixes)}
    incompatible = gate.load_state_dict(learned, strict=False)
    required = {"public_delta.weight", "router.weight", "router.bias", "slot_gate"}
    required.update({f"slot_down.{index}.weight" for index in range(args.slots)})
    required.update({f"slot_up.{index}.weight" for index in range(args.slots)})
    missing_required = required.intersection(incompatible.missing_keys)
    if missing_required:
        raise RuntimeError(f"Missing trained TwinGate keys: {sorted(missing_required)}")
    model.base_model.model.multi_modal_projector = gate
    gate.set_target_closed(args.target - 1, args.policy == "target_closed")
    model.eval()

    outputs: list[dict] = []
    for index, row in enumerate(rows, start=1):
        prompt = f"USER: <image>\n{row['question']}\nASSISTANT:"
        batch = processor(text=prompt, images=Image.open(args.data / row["image"]).convert("RGB"), return_tensors="pt")
        batch = {k: (v.to("cuda", dtype=torch.float16) if k == "pixel_values" else v.to("cuda")) for k, v in batch.items()}
        with torch.inference_mode():
            generated = model.generate(**batch, do_sample=False, max_new_tokens=12, pad_token_id=tokenizer.eos_token_id)
        continuation = generated[:, batch["input_ids"].shape[1]:]
        prediction = processor.batch_decode(continuation, skip_special_tokens=True)[0].strip()
        outputs.append({**row, "prediction": prediction, "gate_policy": args.policy})
        if index % 12 == 0:
            print(f"E6_EVAL {args.policy} {index}/{len(rows)}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in outputs:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"status": "passed", "experiment": "E6_eval", "policy": args.policy, "n": len(outputs), "out": str(args.out)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
