"""Check Full -> Gate(A) -> Full on a fixed input."""
import argparse
import hashlib
from pathlib import Path
from time import perf_counter_ns

import torch
from PIL import Image
from torch.nn import functional as F

from kit_io import read_slots
from modeling_twingate import TwinGateConfig, TwinGateInterface, TwinGateProjectorWrapper
from vlm_runtime import BACKBONES, encode, install_interface, load_frozen, source_signature


def parameter_hash(model):
    digest = hashlib.sha256()
    for name, tensor in model.named_parameters():
        digest.update(f"{name} {tensor.dtype} {tuple(tensor.shape)}".encode())
        data = tensor.detach()
        if not data.is_contiguous():
            data = data.cpu().contiguous()
        for block in data.reshape(-1).view(torch.uint8).split(16 << 20):
            digest.update(block.cpu().numpy())
    return digest.hexdigest()


@torch.inference_mode()
def toggle(model, wrapper, slot, forward):
    initial = parameter_hash(model)
    outputs = []
    times = []
    for gate in (None, slot, None):
        start = perf_counter_ns()
        wrapper.set_gate(gate)
        times.append((perf_counter_ns() - start) / 1e6)
        outputs.append(forward())
        if parameter_hash(model) != initial:
            raise RuntimeError(f"Parameters changed at gate={gate}")
    print(f"SHA256 unchanged={initial} close_ms={times[1]:.6f} reopen_ms={times[2]:.6f}")
    return outputs


@torch.inference_mode()
def offline(backbone, d):
    interface = TwinGateInterface(TwinGateConfig(d=d))
    for p in interface.parameters():
        p.normal_(std=0.02)
    wrapper = TwinGateProjectorWrapper(torch.nn.Identity(), interface).eval()
    h = torch.randn(1, 8, d) if backbone == "llava" else torch.randn(8, d)
    a, b = 3, 7
    rank = interface.config.rank
    weighted = []
    # The packed input to slot_up contains the gated rank-r blocks.
    with interface.slot_up.register_forward_pre_hook(
        lambda _, args: weighted.append(args[0].clone().unflatten(-1, (-1, rank)))
    ):
        full, gated, restored = toggle(wrapper, wrapper, a, lambda: wrapper(h))
    if not torch.equal(full.view(torch.uint8), restored.view(torch.uint8)):
        raise RuntimeError("Full output changed after reopening")
    before, closed, _ = weighted
    expected = before.clone()
    expected[..., a, :] = 0
    torch.testing.assert_close(closed, expected, rtol=0, atol=0)

    def contribution(blocks, i):
        weight = interface.slot_up.weight[:, i * rank:(i + 1) * rank]
        return interface.config.scale * F.linear(blocks[..., i, :], weight).reshape_as(h)

    delta_a = contribution(before, a)
    delta_b = contribution(before, b)
    if not delta_a.any() or not delta_b.any():
        raise RuntimeError("Empty slot contribution")
    torch.testing.assert_close(full - gated, delta_a, rtol=0, atol=1e-5)
    torch.testing.assert_close(contribution(closed, b), delta_b, rtol=0, atol=0)
    print(f"PASS {backbone} d={d} Full max_diff={(full - restored).abs().max().item():.1f} "
          f"slot {a} error={(full - gated - delta_a).abs().max().item():.3e}, slot {b} unchanged")


def check_model(args):
    slots = read_slots(args.slot_map_json)
    if args.target_a not in slots:
        raise ValueError(f"Unmapped target: {args.target_a}")
    meta = torch.load(args.interface, map_location="cpu", weights_only=True)
    config = TwinGateConfig(**meta["config"])
    if (meta["slots"] != slots or meta["backbone"] != args.backbone
            or config.d != BACKBONES[args.backbone] or meta["source"] != source_signature(args)):
        raise ValueError("Backbone, slots, quantization and source must match training")
    interface = TwinGateInterface(config)
    interface.load_state_dict(meta["state_dict"])
    model, processor = load_frozen(args)
    wrapper = install_interface(model, args.backbone, interface)
    model.eval().requires_grad_(False)
    with Image.open(args.image) as image:
        batch = encode(processor, args.backbone, model.device, image.convert("RGB"), args.question)

    def generate():
        result = model.generate(**batch, max_new_tokens=64, do_sample=False, num_beams=1)
        suffix = result[0, batch["input_ids"].size(1):]
        return processor.tokenizer.decode(suffix, skip_special_tokens=True)

    full, gated, restored = toggle(model, wrapper, slots[args.target_a], generate)
    print(f"Full={full!r}\nGate({args.target_a})={gated!r}\nFull={restored!r}")
    if restored != full:
        raise RuntimeError("Full decoding changed after reopening")
    print("PASS identical Full decoding")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--backbone", choices=BACKBONES)
    p.add_argument("--model-path", type=Path)
    p.add_argument("--source-adapter", type=Path)
    p.add_argument("--no-4bit", action="store_true")
    p.add_argument("--interface", type=Path)
    p.add_argument("--slot-map-json", type=Path)
    p.add_argument("--image", type=Path)
    p.add_argument("--target-a")
    p.add_argument("--question")
    args = p.parse_args()
    if args.offline:
        start = perf_counter_ns()
        torch.set_num_threads(1)
        torch.manual_seed(42)
        for backbone, d in BACKBONES.items():
            offline(backbone, d)
        print(f"CPU checks: {(perf_counter_ns() - start) / 1e6:.1f} ms (excluding imports)")
    else:
        for key in ("backbone", "model_path", "interface", "slot_map_json", "image", "target_a", "question"):
            if not getattr(args, key):
                p.error(f"--{key.replace('_', '-')} required without --offline")
        check_model(args)


if __name__ == "__main__":
    main()
