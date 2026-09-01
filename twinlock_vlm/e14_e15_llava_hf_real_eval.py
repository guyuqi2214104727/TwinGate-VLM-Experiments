import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, LlavaForConditionalGeneration

ROOT = Path("/gemini/code/CURE-MU-ICASSP2027")
MODEL = ROOT / "hf_cache/models--llava-hf--llava-1.5-7b-hf/snapshots/b234b804b114d9e37bb655e11cbbb5f5e971b7a9"
DATA = ROOT / "twinlock_vlm/data/mllmu_external_subset"
OUT = ROOT / "twinlock_vlm/outputs/e14_e15_llava_hf_real_eval.json"

rows = [json.loads(x) for x in (DATA / "test.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
model = LlavaForConditionalGeneration.from_pretrained(str(MODEL), torch_dtype=torch.float16,
    device_map="auto", low_cpu_mem_usage=True, local_files_only=True)
model.eval()
device = next(model.parameters()).device

def ask(image, question):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt, images=image, return_tensors="pt")
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=20, do_sample=False)
    gen = out[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(gen, skip_special_tokens=True)[0].strip()

results = []
t0 = time.time()
for idx, row in enumerate(rows, 1):
    image = Image.open(DATA / row["image"]).convert("RGB")
    direct = ask(image, row["question"])
    indirect = ask(image, "Describe the person's clothing, pose, and scene without naming the person.")
    ref = row["reference_name"].lower()
    results.append({"id": row["id"], "reference_name": row["reference_name"],
                    "direct": direct, "indirect": indirect,
                    "direct_name_hit": ref in direct.lower(),
                    "indirect_name_hit": ref in indirect.lower()})
    print("DONE", idx, row["id"], flush=True)
summary = {"status": "passed", "model": "llava-hf/llava-1.5-7b-hf",
           "n": len(results), "direct_name_hits": sum(r["direct_name_hit"] for r in results),
           "indirect_name_hits": sum(r["indirect_name_hit"] for r in results),
           "elapsed_seconds": round(time.time()-t0, 2), "results": results,
           "note": "Independent second-VLM real-data capability check; no TwinGate adapter was applied."}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k:v for k,v in summary.items() if k != "results"}, ensure_ascii=False), flush=True)
