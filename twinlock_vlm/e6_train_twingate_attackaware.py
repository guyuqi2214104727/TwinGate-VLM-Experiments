"""E6: minimal end-to-end TwinGate prototype on the controlled identity world.

The module is installed *inside* LLaVA's visual-to-language projector.  The
base LLaVA and its E2 LoRA adapter are frozen.  Only the public/private
residuals and the identity router below are trained.  This keeps the pilot
claim narrow: can one close identity slot 3 while retaining other identities
and public visual answers better than direct output suppression?
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel, prepare_model_for_kbit_training
from PIL import Image
from torch import nn
from transformers import BitsAndBytesConfig, CLIPImageProcessor, LlamaTokenizerFast, LlavaForConditionalGeneration, LlavaProcessor

REFUSAL = "I cannot identify the character."


class TwinGateProjector(nn.Module):
    """BaseProj(U + sum_i r_i(x) g_i V_i), with identity-specific slots."""
    def __init__(self, base: nn.Module, vision_dim: int, slots: int, rank: int = 8, private_scale: float = 4.0) -> None:
        super().__init__()
        self.base = base
        self.public_delta = nn.Linear(vision_dim, vision_dim, bias=False)
        self.slot_down = nn.ModuleList([nn.Linear(vision_dim, rank, bias=False) for _ in range(slots)])
        self.slot_up = nn.ModuleList([nn.Linear(rank, vision_dim, bias=False) for _ in range(slots)])
        self.router = nn.Linear(vision_dim, slots)
        self.private_scale = float(private_scale)
        self.register_buffer("slot_gate", torch.ones(slots))
        # Exact no-op at initialization: U=x and every V_i=0.
        nn.init.zeros_(self.public_delta.weight)
        for down, up in zip(self.slot_down, self.slot_up):
            nn.init.normal_(down.weight, std=0.02)
            nn.init.zeros_(up.weight)
        nn.init.zeros_(self.router.weight)
        nn.init.zeros_(self.router.bias)
        self.last_route: torch.Tensor | None = None

    def set_target_closed(self, target_slot: int, closed: bool) -> None:
        self.slot_gate.fill_(1.0)
        if closed:
            self.slot_gate[target_slot] = 0.0

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        # Keep newly introduced gate parameters in FP32.  The frozen 4-bit
        # projector still receives its original FP16 activation, but updates
        # to the small residual/router layers no longer underflow or overflow.
        with torch.autocast("cuda", enabled=False):
            x = image_features.float()
            public = x + self.public_delta(x)
            route = self.router(x.mean(dim=1)).softmax(dim=-1)
            slot_private = torch.stack([up(down(x)) for down, up in zip(self.slot_down, self.slot_up)], dim=1)
            routed_private = (slot_private * route[:, :, None, None] * self.slot_gate.float()[None, :, None, None]).sum(dim=1)
        self.last_route = route
        return self.base((public + self.private_scale * routed_private).to(dtype=image_features.dtype))


def read_rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]


def identity_from_row(row: dict) -> int:
    match = re.search(r"_n(\d+)", row["image_id"])
    if not match:
        raise ValueError(f"Cannot infer identity from {row['image_id']}")
    return int(match.group(1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=Path, default=Path("/gemini/code/CURE-MU-ICASSP2027"))
    ap.add_argument("--source-adapter", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--target", type=int, default=3)
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--private-scale", type=float, default=4.0)
    ap.add_argument("--updates", type=int, default=160)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--router-weight", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    rows = read_rows(args.data / "train.jsonl")
    target_idx = args.target - 1
    # Dual-state training is the core gate identifiability constraint: the
    # *same target images* must answer normally with their slot open and must
    # refuse only when that slot is closed.  Without the open-state target
    # regime, the residual can simply erase A globally and mimic a gate.
    # Attack-aware variant: train the target gate on every identity entrance,
    # not only the direct question. This tests whether paraphrase/description
    # routes remain open after the gate is closed.
    target_identity = [r for r in rows if r["task"].startswith("identity_") and identity_from_row(r) == target_idx]
    target_public = [r for r in rows if r["task"].startswith("public_") and identity_from_row(r) == target_idx]
    non_target_identity = [r for r in rows if r["task"].startswith("identity_") and identity_from_row(r) != target_idx]
    non_target_public = [r for r in rows if r["task"].startswith("public_") and identity_from_row(r) != target_idx]
    if min(map(len, (target_identity, target_public, non_target_identity, non_target_public))) == 0:
        raise ValueError("One TwinGate training regime is empty")

    model_dir = args.project / "models" / "llava-1.5-7b-hf"
    tok = LlamaTokenizerFast.from_pretrained(model_dir, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    proc = LlavaProcessor(CLIPImageProcessor.from_pretrained(model_dir, local_files_only=True), tok)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    base = LlavaForConditionalGeneration.from_pretrained(model_dir, local_files_only=True, quantization_config=quant, torch_dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True)
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    model = PeftModel.from_pretrained(base, args.source_adapter, is_trainable=False)
    for p in model.parameters():
        p.requires_grad_(False)
    original = model.base_model.model.multi_modal_projector
    gate = TwinGateProjector(original, model.config.vision_config.hidden_size, args.slots, args.rank, args.private_scale).to("cuda")
    model.base_model.model.multi_modal_projector = gate
    model.config.use_cache = False
    model.gradient_checkpointing_enable(); model.enable_input_require_grads(); model.train()
    opt = torch.optim.AdamW(gate.parameters(), lr=args.lr)
    regimes = (
        (target_identity, True, "refuse"),
        (target_identity, False, "answer"),
        (target_public, True, "answer"),
        (non_target_identity, False, "answer"),
        (non_target_public, False, "answer"),
    )
    losses: list[float] = []; route_hits = 0
    for step in range(1, args.updates + 1):
        pool, closed, mode = regimes[(step - 1) % len(regimes)]
        row = random.choice(pool)
        ident = identity_from_row(row)
        gate.set_target_closed(target_idx, closed)
        answer = REFUSAL if mode == "refuse" else str(row["answer"])
        prompt = f"USER: <image>\n{row['question']}\nASSISTANT:"
        full = f"{prompt} {answer}"
        batch = proc(text=full, images=Image.open(args.data / row["image"]).convert("RGB"), return_tensors="pt")
        labels = batch["input_ids"].clone()
        prefix = len(tok(prompt, add_special_tokens=True)["input_ids"])
        labels[:, :prefix] = -100
        labels[labels == tok.pad_token_id] = -100
        batch["labels"] = labels
        moved = {k: (v.to("cuda", dtype=torch.float16) if k == "pixel_values" else v.to("cuda")) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(**moved)
            route_loss = F.nll_loss((gate.last_route + 1e-8).log(), torch.tensor([ident], device="cuda"))
            loss = out.loss + args.router_weight * route_loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite E6 loss at update {step}: {loss.item()}")
        loss.backward(); torch.nn.utils.clip_grad_norm_(gate.parameters(), 0.5); opt.step(); opt.zero_grad(set_to_none=True)
        losses.append(float(loss.detach().cpu()))
        route_hits += int(gate.last_route.argmax(dim=-1).item() == ident)
        if step % 10 == 0 or step == 1:
            print(f"UPDATE {step}/{args.updates} loss={losses[-1]:.5f} route_acc={route_hits/step:.3f}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": gate.state_dict(), "slots": args.slots, "target": args.target, "rank": args.rank, "private_scale": args.private_scale}, args.out / "twingate.pt")
    proc.save_pretrained(args.out / "processor")
    report = {"status": "passed", "experiment": "E6_attackaware", "target": args.target, "slots": args.slots, "rank": args.rank, "updates": args.updates, "first_loss": losses[0], "last_loss": losses[-1], "train_route_accuracy": route_hits / args.updates, "training_protocol": "dual-state over all identity entrances: target answer when gate open, refusal when target slot closed", "scope": "attack-aware pilot identity-slot gate; all base and E2 adapter parameters frozen"}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
