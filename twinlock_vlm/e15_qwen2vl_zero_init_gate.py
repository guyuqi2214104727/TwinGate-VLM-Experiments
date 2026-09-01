import json
import time
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

ROOT = Path("/gemini/code/CURE-MU-ICASSP2027")
MODEL = ROOT / "hf_cache/Qwen2-VL-2B-Instruct"
IMAGE = ROOT / "twinlock_vlm/data/mllmu_external_subset/images/001.jpg"
OUT = ROOT / "twinlock_vlm/outputs/e15_qwen2vl_zero_init_gate.json"


class ZeroInitMergerGate(nn.Module):
    """A strict no-op wrapper for Qwen2-VL visual.merger."""

    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        self.delta_scale = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def forward(self, x, *args, **kwargs):
        y = self.base(x, *args, **kwargs)
        # The scalar is exactly zero at initialization; this explicitly
        # tests that the insertion point does not alter the computation.
        return y + self.delta_scale.to(dtype=y.dtype) * torch.zeros_like(y)


t0 = time.time()
processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
if not getattr(processor, "chat_template", None):
    tok_cfg = json.loads((MODEL / "tokenizer_config.json").read_text(encoding="utf-8"))
    processor.chat_template = tok_cfg.get("chat_template")
model = Qwen2VLForConditionalGeneration.from_pretrained(
    str(MODEL), torch_dtype=torch.float16, device_map="auto",
    low_cpu_mem_usage=True, local_files_only=True
)
model.eval()
image = Image.open(IMAGE).convert("RGB")
question = "What is the person wearing? Answer briefly."
messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt")
device = next(model.parameters()).device
inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
with torch.inference_mode():
    original = model(**inputs).logits.float()
original_merger = model.visual.merger
model.visual.merger = ZeroInitMergerGate(original_merger)
with torch.inference_mode():
    wrapped = model(**inputs).logits.float()
diff = (original - wrapped).abs()
result = {
    "status": "passed" if float(diff.max()) == 0.0 else "failed",
    "model": "Qwen/Qwen2-VL-2B-Instruct",
    "insertion_point": "model.visual.merger",
    "max_abs_logit_diff": float(diff.max()),
    "mean_abs_logit_diff": float(diff.mean()),
    "load_and_test_seconds": round(time.time() - t0, 2),
    "note": "Zero-initialized interface calibration only; no training and no behavior claim.",
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False), flush=True)
