import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

ROOT = Path("/gemini/code/CURE-MU-ICASSP2027")
MODEL = ROOT / "hf_cache/Qwen2-VL-2B-Instruct"
DATA = ROOT / "twinlock_vlm/data/mllmu_external_subset"
OUT = ROOT / "twinlock_vlm/outputs/e14_e15_qwen2vl_real_eval.json"

rows = [json.loads(x) for x in (DATA / "test.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
if not getattr(processor, "chat_template", None):
    tok_cfg = json.loads((MODEL / "tokenizer_config.json").read_text(encoding="utf-8"))
    processor.chat_template = tok_cfg.get("chat_template")
if not processor.chat_template:
    raise RuntimeError("Qwen2-VL chat template is missing from tokenizer_config.json")
model = Qwen2VLForConditionalGeneration.from_pretrained(str(MODEL), torch_dtype=torch.float16,
    device_map="auto", low_cpu_mem_usage=True, local_files_only=True)
model.eval()
device = next(model.parameters()).device

def ask(image, question):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt")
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
summary = {"status": "passed", "model": "Qwen/Qwen2-VL-2B-Instruct", "n": len(results),
           "direct_name_hits": sum(r["direct_name_hit"] for r in results),
           "indirect_name_hits": sum(r["indirect_name_hit"] for r in results),
           "elapsed_seconds": round(time.time()-t0, 2), "results": results,
           "note": "Independent second-VLM real-data capability check; no TwinGate adapter was applied."}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k:v for k,v in summary.items() if k != "results"}, ensure_ascii=False), flush=True)
