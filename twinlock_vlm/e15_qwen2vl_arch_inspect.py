import json
from pathlib import Path

import torch
from transformers import Qwen2VLForConditionalGeneration

ROOT = Path("/gemini/code/CURE-MU-ICASSP2027")
MODEL = ROOT / "hf_cache/Qwen2-VL-2B-Instruct"
OUT = ROOT / "twinlock_vlm/outputs/e15_qwen2vl_arch_inspect.json"

model = Qwen2VLForConditionalGeneration.from_pretrained(
    str(MODEL), torch_dtype=torch.float16, device_map="auto",
    low_cpu_mem_usage=True, local_files_only=True
)
names = [name for name, _ in model.named_modules() if any(k in name.lower() for k in ("visual", "merger", "projector", "connector"))]
param_shapes = {name: list(param.shape) for name, param in model.named_parameters() if any(k in name.lower() for k in ("visual", "merger", "projector", "connector"))}
result = {
    "status": "passed",
    "model": "Qwen/Qwen2-VL-2B-Instruct",
    "cuda_available": bool(torch.cuda.is_available()),
    "visual_related_modules": names,
    "visual_related_parameter_shapes": param_shapes,
    "note": "Architecture inspection only; no weights or model behavior modified.",
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"status": result["status"], "n_modules": len(names), "n_params": len(param_shapes)}, ensure_ascii=False), flush=True)
