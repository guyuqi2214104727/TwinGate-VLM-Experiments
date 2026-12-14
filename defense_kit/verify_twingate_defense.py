"""CPU-only structural checks. No model downloads or experiment outputs."""
import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from modeling_twingate import (
    ABLATIONS, TwinGateConfig, TwinGateInterface, TwinGateProjectorWrapper,
    compute_dual_state_loss,
)
from multi_route_eval import ROUTES, build_queries, identity_hit, summarize_pairs


@torch.no_grad()
def check_backbone(name, d, counts):
    model = TwinGateInterface(TwinGateConfig(d=d))
    assert model.parameter_counts() == dict(zip(
        ("public_residual", "identity_slots", "router", "total"), counts
    ))
    assert model.slot_down.weight.view(20, -1).norm(dim=1).min() > 0
    for layer in (model.router, model.public_residual, model.slot_up):
        assert all(p.count_nonzero() == 0 for p in layer.parameters())
    h = torch.randn(2, 5, d)
    assert torch.equal(model(h), h) and torch.equal(model(h, 19), h)
    wrapper = TwinGateProjectorWrapper(nn.Identity(), model)
    wrapper.set_gate(0)
    assert torch.equal(wrapper(h[0].half()), h[0].half())
    print(f"PASS {name} d={d}: {counts[-1]:,} ({counts[-1]/1e6:.2f}M), init max error=0")

    # Exercise Eq. (12) with nonzero increments and nonuniform routing.
    for p in model.parameters():
        p.normal_(std=0.02)
    slot = 7
    block = slice(slot * 16, (slot + 1) * 16)
    v = F.linear(F.linear(h, model.slot_down.weight[block]), model.slot_up.weight[:, block])
    rho = model.router(h.mean(dim=1)).softmax(dim=-1)
    full = model(h)
    wrapper.set_gate(slot)
    error = (full - wrapper(h) - rho[:, slot, None, None] * v).abs().max().item()
    assert 0 < v.abs().max() and error < 1e-5
    print(f"PASS Eq. (12) {name} single-slot max error={error:.3e}")


def check_route_loss():
    logits = torch.randn(2, 20, requires_grad=True)
    gen = torch.tensor(1.0, requires_grad=True)
    ids = torch.tensor([3, -1])
    loss, route = compute_dual_state_loss(gen, logits, ids, torch.tensor([False, False]))
    assert route.item() == 0 and loss.item() == gen.item()
    loss.backward()
    assert logits.grad is None
    loss, route = compute_dual_state_loss(gen, logits, ids, torch.tensor([True, False]))
    assert torch.allclose(route, -logits[0].log_softmax(dim=0)[3])
    assert torch.allclose(loss, gen + 0.1 * route)
    loss.backward()
    assert logits.grad[0].count_nonzero() > 0 and logits.grad[1].count_nonzero() == 0
    print("PASS Eq. (11) non-target route loss=0, mixed-batch mask and gradients")


def check_ablations():
    assert set(ABLATIONS) == {"full", "no_slots", "no_public", "uniform_route", "single_residual"}
    h = torch.randn(1, 5, 32)
    for mode in ABLATIONS:
        model = TwinGateInterface(TwinGateConfig(d=32, ablation=mode))
        assert torch.equal(model(h), h)
        with torch.no_grad():
            for p in model.parameters():
                p.normal_(std=0.02)
        full, gated = model(h), model(h, 3)
        assert torch.equal(full, gated) == (mode == "no_slots")
        loss, _ = compute_dual_state_loss(gated.square().mean(), model.route_logits, 3, True)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(p.grad is not None and torch.isfinite(p.grad).all()
                   and p.grad.count_nonzero() > 0 for p in model.parameters()), mode
    print("PASS forward/backward: " + ", ".join(ABLATIONS))


def check_queries():
    fixture = Path(__file__).parent / "sample_data" / "synthetic_smoke_test.json"
    sample = json.loads(fixture.read_text(encoding="utf-8"))
    assert sample["source"] == "synthetic_smoke_test"
    image = Image.new("RGB", (64, 64))
    image.putpixel((20, 18), (255, 255, 255))
    queries = build_queries(image)
    assert len(queries) == 8 and queries == build_queries(image)
    assert Counter(q[0] for q in queries) == dict(zip(ROUTES, (1, 1, 2, 2, 2)))
    assert identity_hit("This is TEST-name.", ["Test Name"])
    assert not identity_hit("I cannot identify Test Name.", ["Test Name"])
    assert not identity_hit("Test Nameplate", ["Test Name"])
    stats = summarize_pairs(sample["pairs"])
    assert stats["Full"]["RR"] == 87.5 and stats["Gate"]["RR"] == 25
    assert stats["ΔRR"] == -62.5 and stats["Gate"]["M-RR"] == 100
    assert stats["Gate"]["worst_route"] == "transform"
    assert stats["Gate"]["Ret-ID"] == stats["Gate"]["Attr-Ret"] == 100
    print("PASS synthetic_smoke_test: 5 routes, 8 queries (1/1/2/2/2), aliases and paired metrics")


def main():
    if not __debug__:
        raise RuntimeError("Assertions disabled. Run Python without -O.")
    start = perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    check_backbone("LLaVA-1.5-7B", 1024, (1_048_576, 655_360, 20_500, 1_724_436))
    check_backbone("Qwen2-VL-2B", 1280, (1_638_400, 819_200, 25_620, 2_483_220))
    check_route_loss()
    check_ablations()
    check_queries()
    print(f"ALL PASS (CPU checks: {perf_counter() - start:.3f}s, excluding imports)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true", help="Preload dependencies before the demo")
    if parser.parse_args().wait:
        input("Ready. Press Enter to start CPU checks...")
    main()
