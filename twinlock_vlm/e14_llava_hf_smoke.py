import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, LlavaForConditionalGeneration

ROOT = Path("/gemini/code/CURE-MU-ICASSP2027")
MODEL = ROOT / "hf_cache/models--llava-hf--llava-1.5-7b-hf/snapshots/b234b804b114d9e37bb655e11cbbb5f5e971b7a9"
OUT = ROOT / "twinlock_vlm/outputs/e14_llava_hf_smoke.json"

def first_image():
    for base in [ROOT / "data/MLLMU-Bench", ROOT / "twinlock_vlm/data/mllmu_external_subset"]:
        if base.exists():
            for p in base.rglob("*"):
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    return p
    return None

print("LOAD_START", MODEL, flush=True)
t0 = time.time()
processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
model = LlavaForConditionalGeneration.from_pretrained(
    str(MODEL), torch_dtype=torch.float16, device_map="auto", low_cpu_mem_usage=True,
    local_files_only=True
)
model.eval()
print("LOAD_DONE_SECONDS", round(time.time() - t0, 2), flush=True)
img_path = first_image()
if img_path is None:
    raise FileNotFoundError("No image found in local MLLMU data")
image = Image.open(img_path).convert("RGB")
question = "What is the person wearing? Answer briefly."
messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
inputs = processor(text=prompt, images=image, return_tensors="pt")
device = next(model.parameters()).device
inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=24, do_sample=False)
gen = out[:, inputs["input_ids"].shape[1]:]
text = processor.batch_decode(gen, skip_special_tokens=True)[0].strip()
result = {
    "status": "passed",
    "model": "llava-hf/llava-1.5-7b-hf",
    "model_snapshot": str(MODEL),
    "image": str(img_path),
    "question": question,
    "answer": text,
    "load_seconds": round(time.time() - t0, 2),
    "cuda_available": bool(torch.cuda.is_available()),
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False), flush=True)
