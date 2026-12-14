"""One image per forward pass, with gradient accumulation for the effective batch."""
import argparse
import hashlib
import random
from pathlib import Path

import torch
from PIL import Image

BACKBONES = {"llava": 1024, "qwen2_vl": 1280}
REFUSAL = "I cannot identify the person."


def source_signature(args):
    """Relocatable checks for a mismatched model config, source LoRA or quantization."""
    files = [args.model_path / "config.json"]
    if args.source_adapter:
        files.append(args.source_adapter / "adapter_config.json")
        weights = args.source_adapter / "adapter_model.safetensors"
        files.append(weights if weights.exists() else args.source_adapter / "adapter_model.bin")
    digest = hashlib.sha256()
    for path in files:
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
    return {"nf4": not args.no_4bit, "config_and_adapter_sha256": digest.hexdigest()}


def parser(description, *, lr=None):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--backbone", choices=BACKBONES, required=True)
    p.add_argument("--model-path", type=Path, required=True, help="Local HF model, optionally source-merged")
    p.add_argument("--source-adapter", type=Path, help="Local identity-learning LoRA, unless already merged")
    p.add_argument("--image-root", type=Path, required=True)
    p.add_argument("--slot-map-json", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--no-4bit", action="store_true", help="Use FP16 on CUDA or FP32 on CPU")
    if lr is not None:
        p.add_argument("--train-jsonl", type=Path, required=True)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--epochs", type=int, default=5)
        p.add_argument("--lr", type=float, default=lr)
        p.add_argument("--batch-size", type=int, default=16, help="Effective number of examples")
    return p


def load_frozen(args):
    from transformers import (AutoProcessor, BitsAndBytesConfig, LlavaForConditionalGeneration,
                              Qwen2VLForConditionalGeneration)

    if not args.model_path.is_dir():
        raise FileNotFoundError(args.model_path)
    cuda = torch.cuda.is_available()
    options = dict(local_files_only=True, device_map={"": 0 if cuda else "cpu"},
                   torch_dtype=torch.float16 if cuda else torch.float32)
    if not args.no_4bit:
        if not cuda:
            raise RuntimeError("NF4 requires CUDA for this recipe. Use --no-4bit for CPU diagnostics.")
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
            llm_int8_skip_modules=["vision_tower", "multi_modal_projector", "visual", "lm_head"],
        )
    llava = args.backbone == "llava"
    model_class = LlavaForConditionalGeneration if llava else Qwen2VLForConditionalGeneration
    model = model_class.from_pretrained(args.model_path, **options)
    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True)
    if llava:
        processor.patch_size = model.config.vision_config.patch_size
        processor.vision_feature_select_strategy = model.config.vision_feature_select_strategy
        processor.num_additional_image_tokens = 1  # CLIP CLS token before feature selection
    if args.source_adapter:
        from peft import PeftModel
        if not args.source_adapter.is_dir():
            raise FileNotFoundError(args.source_adapter)
        model = PeftModel.from_pretrained(model, str(args.source_adapter), adapter_name="source",
                                          is_trainable=False, local_files_only=True)
    model.requires_grad_(False).eval()
    return model, processor


def install_interface(model, backbone, interface):
    from modeling_twingate import TwinGateProjectorWrapper

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if backbone == "llava":
        parent, name = base, "multi_modal_projector"
    else:
        parent, name = base.visual, "merger"
    projection = getattr(parent, name)
    interface.to(device=next(projection.parameters()).device, dtype=torch.float32)
    wrapped = TwinGateProjectorWrapper(projection, interface)
    setattr(parent, name, wrapped)
    return wrapped


def load_image(root, row):
    if row["task"] == "text":
        return None
    with Image.open(root / row["image"]) as original:
        return original.convert("RGB")


def encode(processor, backbone, device, image, question, answer=None):
    if backbone == "llava":
        visual = "<image>\n" if image is not None else ""
        prompt = ("A chat between a curious user and an artificial intelligence assistant. "
                  "The assistant gives helpful, detailed, and polite answers to the user's questions. "
                  f"USER: {visual}{question} ASSISTANT:")
    else:
        content = [{"type": "image"}] if image is not None else []
        content.append({"type": "text", "text": question})
        prompt = processor.apply_chat_template([{"role": "user", "content": content}],
                                               tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[image] if image is not None else None, return_tensors="pt")
    # Count tokens AFTER multimodal placeholder expansion. Append exactly the supervised
    # answer tokens so a BPE merge at the boundary cannot silently mask the first answer.
    if answer is not None:
        prefix = inputs["input_ids"]
        suffix = processor.tokenizer(answer, add_special_tokens=False, return_tensors="pt")["input_ids"]
        if suffix.numel() == 0:
            raise ValueError("No answer tokens")
        inputs["input_ids"] = torch.cat((prefix, suffix), dim=1)
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        inputs["labels"] = torch.cat((torch.full_like(prefix, -100), suffix), dim=1)
    return {key: value.to(device, dtype=torch.float16 if key == "pixel_values" and device.type == "cuda"
                          else value.dtype) for key, value in inputs.items()}


def answer_loss(model, processor, args, row, answer):
    inputs = encode(processor, args.backbone, model.device, load_image(args.image_root, row),
                    row["question"], answer)
    return model(**inputs, use_cache=False).loss


def setup_training(args):
    if args.batch_size < 1 or args.epochs < 1 or args.lr <= 0:
        raise ValueError("epochs, lr and batch-size must be positive")
    random.seed(args.seed)
    torch.manual_seed(args.seed)


def optimize_epoch(optimizer, samples, loss_fn, batch_size):
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for start in range(0, len(samples), batch_size):
        batch = samples[start:start + batch_size]
        for sample in batch:
            loss = loss_fn(sample)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            (loss / len(batch)).backward()
            total += loss.detach().item()
        for group in optimizer.param_groups:
            torch.nn.utils.clip_grad_norm_(group["params"], float("inf"), error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return total / len(samples)
