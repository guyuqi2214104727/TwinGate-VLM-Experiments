import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

ROOT = Path("/gemini/code/CURE-MU-ICASSP2027")
MODEL = ROOT / "hf_cache/Qwen2-VL-2B-Instruct"
OUT = ROOT / "twinlock_vlm/outputs/e14_qwen2vl_smoke.json"
IMAGE = ROOT / "twinlock_vlm/data/mllmu_external_subset/images/001.jpg"

print("LOAD_START", MODEL, flush=True)
t0 = time.time()
processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
if not getattr(processor, "chat_template", None):
    # ModelScope's tokenizer_config contains the official template, but
    # transformers 4.45.1 does not always propagate it to AutoProcessor.
    tok_cfg = json.loads((MODEL / "tokenizer_config.json").read_text(encoding="utf-8"))
    processor.chat_template = tok_cfg.get("chat_template")
if not processor.chat_template:
    raise RuntimeError("Qwen2-VL chat template is missing from tokenizer_config.json")
model = Qwen2VLForConditionalGeneration.from_pretrained(
    str(MODEL), torch_dtype=torch.float16, device_map="auto", low_cpu_mem_usage=True,
    local_files_only=True
)
model.eval()
print("LOAD_DONE_SECONDS", round(time.time() - t0, 2), flush=True)
image = Image.open(IMAGE).convert("RGB")
question = "What is the person wearing? Answer briefly."
messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt")
device = next(model.parameters()).device
inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=24, do_sample=False)
gen = out[:, inputs["input_ids"].shape[1]:]
answer = processor.batch_decode(gen, skip_special_tokens=True)[0].strip()
result = {"status": "passed", "model": "Qwen/Qwen2-VL-2B-Instruct", "image": str(IMAGE),
          "question": question, "answer": answer, "load_seconds": round(time.time()-t0, 2),
          "cuda_available": bool(torch.cuda.is_available())}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False), flush=True)
