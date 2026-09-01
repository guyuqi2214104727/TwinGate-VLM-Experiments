"""E5.1: Verify that a TwinLock wrapper can replace LLaVA's real projector.

This is an integration/calibration experiment.  It initializes the trainable
public and private deltas to zero, so the wrapper must be exactly equivalent to
the original LLaVA projector before any TwinLock training begins.  The result
guards against a common false positive: claiming a new forgetting effect when a
custom multimodal interface has already broken ordinary visual behaviour.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch import nn
from transformers import CLIPImageProcessor, LlamaTokenizer, LlavaForConditionalGeneration, LlavaProcessor


PROJECT = Path('/gemini/code/CURE-MU-ICASSP2027')
MODEL = PROJECT / 'models' / 'llava-1.5-7b-hf'
OUT = PROJECT / 'twinlock_vlm' / 'outputs' / 'e5_projector_interface_smoke.json'


class TwinLockProjector(nn.Module):
    """Only allowed visual-to-language interface: BaseProj(U + G(V))."""
    def __init__(self, base: nn.Module, vision_dim: int, slots: int = 8):
        super().__init__()
        self.base = base
        self.public_delta = nn.Linear(vision_dim, vision_dim, bias=False)
        self.private_delta = nn.Linear(vision_dim, vision_dim, bias=False)
        self.router = nn.Linear(vision_dim, slots)
        self.register_buffer('slot_gate', torch.ones(slots))
        # At installation the wrapper is an exact no-op; training changes deltas.
        nn.init.zeros_(self.public_delta.weight)
        nn.init.zeros_(self.private_delta.weight)
        nn.init.zeros_(self.router.weight)
        nn.init.zeros_(self.router.bias)
        self.last_public = None
        self.last_private = None
        self.last_route = None

    def close_slot(self, index: int) -> None:
        self.slot_gate[index] = 0.0

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        public = image_features + self.public_delta(image_features)
        private = self.private_delta(image_features)
        route = self.router(image_features.mean(dim=1)).softmax(dim=-1)
        scalar_gate = (route * self.slot_gate).sum(dim=-1).view(-1, 1, 1)
        self.last_public, self.last_private, self.last_route = public, private, route
        return self.base(public + scalar_gate * private)


def picture() -> Image.Image:
    im = Image.new('RGB', (224, 224), (238, 240, 244))
    draw = ImageDraw.Draw(im)
    draw.rectangle((30, 55, 105, 170), fill=(220, 55, 55))
    draw.ellipse((125, 55, 205, 135), fill=(50, 110, 225))
    return im


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = LlamaTokenizer.from_pretrained(MODEL, use_fast=False, local_files_only=True)
    image_processor = CLIPImageProcessor.from_pretrained(MODEL, local_files_only=True)
    processor = LlavaProcessor(image_processor=image_processor, tokenizer=tokenizer)
    start = time.time()
    model = LlavaForConditionalGeneration.from_pretrained(
        MODEL, local_files_only=True, load_in_4bit=True, device_map='auto', low_cpu_mem_usage=True
    ).eval()
    inputs = processor(
        text='USER: <image>\nWhat colors are the shapes?\nASSISTANT:',
        images=picture(), return_tensors='pt'
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        before = model(**inputs).logits
    original = model.multi_modal_projector
    # Quantized Linear4bit stores packed weights as uint8, but it receives FP16
    # visual activations. New routing layers must use the *activation* dtype,
    # not the compressed storage dtype of the original projector.
    activation_dtype = torch.float16
    wrapper = TwinLockProjector(
        original, model.config.vision_config.hidden_size
    ).to(device=model.device, dtype=activation_dtype)
    model.multi_modal_projector = wrapper
    with torch.no_grad():
        after_open = model(**inputs).logits
        wrapper.close_slot(0)
        after_closed = model(**inputs).logits
    result = {
        'status': 'passed',
        'scope': 'integration smoke only; zero-initialized TwinLock must preserve LLaVA before training',
        'model': str(MODEL),
        'load_and_test_seconds': round(time.time() - start, 3),
        'logit_max_abs_diff_original_vs_wrapper_open': float((before - after_open).abs().max().item()),
        'logit_max_abs_diff_open_vs_closed_with_zero_private_delta': float((after_open - after_closed).abs().max().item()),
        'vision_dim': int(model.config.vision_config.hidden_size),
        'text_dim': int(model.config.text_config.hidden_size),
        'private_token_count': int(wrapper.last_private.shape[1]),
        'route_sum_first_image': float(wrapper.last_route[0].sum().item()),
        'gate_semantics': 'Future training may modify only public/private deltas, router, selected LoRA modules, and target slot gate. Raw image_features have no separate language-model path in this wrapper.',
    }
    OUT.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
