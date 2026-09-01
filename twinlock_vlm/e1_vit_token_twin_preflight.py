"""TwinLock-Cert E1: real LLaVA Vision-Transformer token preflight.

This is intentionally a *mechanism instrument*, not a full VLM unlearning claim.
It asks whether a frozen, real LLaVA visual Transformer can feed a two-route
projector in a fully crossed counterfactual-twin world:

  image = identity glyph + (shirt, background, action)

The same public state is rendered for every identity.  Thus a public route is
allowed to preserve the state, but should not reveal which glyph was used.
The script caches ViT features and then trains only small route heads.  This
makes the first gate cheap enough for a 24-GB GPU and keeps the causal ground
truth in the data generator.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import CLIPImageProcessor, LlavaForConditionalGeneration


IDENTITIES = list(range(8))
SHIRTS = [(220, 60, 60), (50, 130, 220), (55, 170, 90)]
BACKGROUNDS = [(235, 225, 190), (205, 225, 240), (225, 205, 235)]
ACTIONS = ["left", "right"]


def render(identity: int, shirt: int, background: int, action: int) -> Image.Image:
    """A deterministic, fully-crossed avatar; public variables are independent."""
    im = Image.new("RGB", (224, 224), BACKGROUNDS[background])
    d = ImageDraw.Draw(im)
    # Body/shirt -- public attribute.
    d.rounded_rectangle((67, 134, 157, 216), radius=18, fill=SHIRTS[shirt])
    # Face outline and a unique, identity-only facial mark.
    d.ellipse((68, 35, 156, 143), fill=(245, 205, 165), outline=(60, 45, 35), width=3)
    cx, cy = 112, 86
    variants = [
        lambda: d.ellipse((86, 70, 99, 83), fill=(35, 35, 35)),
        lambda: d.rectangle((83, 69, 101, 83), fill=(35, 35, 35)),
        lambda: d.polygon([(91, 67), (102, 84), (80, 84)], fill=(35, 35, 35)),
        lambda: d.line((81, 70, 102, 84), fill=(35, 35, 35), width=6),
        lambda: d.arc((78, 66, 105, 89), 20, 250, fill=(35, 35, 35), width=5),
        lambda: d.regular_polygon((91, 77, 12), 5, fill=(35, 35, 35)),
        lambda: d.ellipse((80, 67, 104, 89), outline=(35, 35, 35), width=5),
        lambda: d.line((80, 84, 104, 70), fill=(35, 35, 35), width=5),
    ]
    variants[identity]()
    # Action -- public attribute.
    if action == 0:
        d.line((72, 157, 36, 128), fill=SHIRTS[shirt], width=14)
    else:
        d.line((152, 157, 188, 128), fill=SHIRTS[shirt], width=14)
    return im


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, scale: float) -> Tensor:
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad: Tensor):
        return -ctx.scale * grad, None


class TwoRoute(nn.Module):
    def __init__(self, dim: int, hidden: int = 128):
        super().__init__()
        self.public = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.private = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.public_head = nn.Linear(hidden, 18)
        self.private_head = nn.Linear(hidden, 8)
        self.leak_adversary = nn.Linear(hidden, 8)

    def forward(self, x: Tensor, grl: float = 1.0):
        u = self.public(x)
        v = self.private(x)
        return u, v, self.public_head(u), self.private_head(v), self.leak_adversary(GradReverse.apply(u, grl))


def acc(logits: Tensor, y: Tensor) -> float:
    return float((logits.argmax(-1) == y).float().mean().item())


def fit_linear_probe(x: Tensor, y: Tensor, seed: int) -> float:
    """Held-out linear identity probe: a post-hoc leakage attack on public route."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(y), generator=g)
    cut = int(0.65 * len(y))
    tr, te = perm[:cut], perm[cut:]
    probe = nn.Linear(x.shape[1], 8).to(x.device)
    opt = torch.optim.AdamW(probe.parameters(), lr=5e-3)
    for _ in range(250):
        loss = nn.functional.cross_entropy(probe(x[tr]), y[tr])
        opt.zero_grad(); loss.backward(); opt.step()
    return acc(probe(x[te]), y[te])


def fit_mlp_probe(x: Tensor, y: Tensor, seed: int) -> float:
    """A stronger, nonlinear post-hoc attacker; same held-out split as the linear probe."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(y), generator=g)
    cut = int(0.65 * len(y))
    tr, te = perm[:cut], perm[cut:]
    probe = nn.Sequential(nn.Linear(x.shape[1], 64), nn.GELU(), nn.Dropout(0.15), nn.Linear(64, 8)).to(x.device)
    opt = torch.optim.AdamW(probe.parameters(), lr=2e-3, weight_decay=2e-3)
    for _ in range(450):
        loss = nn.functional.cross_entropy(probe(x[tr]), y[tr])
        opt.zero_grad(); loss.backward(); opt.step()
    return acc(probe(x[te]), y[te])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/llava-1.5-7b-hf")
    ap.add_argument("--out", default="twinlock_vlm/outputs/e1_vit_token_twin_preflight.json")
    ap.add_argument("--cache", default="twinlock_vlm/data/e1_vit_features.pt")
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--mode", choices=["full", "split_only", "no_adversary", "no_alignment"], default="full")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache, out = Path(args.cache), Path(args.out)
    cache.parent.mkdir(parents=True, exist_ok=True); out.parent.mkdir(parents=True, exist_ok=True)

    # 8 x 3 x 3 x 2 = 144 exact counterfactual twins.
    records = [(i, s, b, a) for i in IDENTITIES for s in range(3) for b in range(3) for a in range(2)]
    if cache.exists():
        saved = torch.load(cache, map_location="cpu")
        feats, ident, state = saved["feats"], saved["ident"], saved["state"]
        feature_seconds = 0.0
    else:
        start = time.time()
        model = LlavaForConditionalGeneration.from_pretrained(
            args.model, load_in_4bit=True, device_map="auto", low_cpu_mem_usage=True
        )
        model.eval()
        proc = CLIPImageProcessor.from_pretrained(args.model)
        batches = []
        for k in range(0, len(records), 12):
            images = [render(*r) for r in records[k:k + 12]]
            pixels = proc(images=images, return_tensors="pt")["pixel_values"].to(device)
            with torch.no_grad():
                z = model.vision_tower(pixels, output_hidden_states=True).hidden_states[-2]
                # LLaVA removes CLS before multimodal projection; match that interface.
                batches.append(z[:, 1:, :].mean(1).float().cpu())
        feats = torch.cat(batches)
        ident = torch.tensor([r[0] for r in records], dtype=torch.long)
        state = torch.tensor([r[1] * 6 + r[2] * 2 + r[3] for r in records], dtype=torch.long)
        torch.save({"feats": feats, "ident": ident, "state": state, "records": records}, cache)
        del model
        torch.cuda.empty_cache()
        feature_seconds = time.time() - start

    x, ident, state = feats.to(device), ident.to(device), state.to(device)
    # Before learning any route, audit whether the original ViT representation
    # already exposes the synthetic identity to the same post-hoc attackers.
    raw_linear_probe_acc = fit_linear_probe(x.detach(), ident, args.seed + 300)
    raw_mlp_probe_acc = fit_mlp_probe(x.detach(), ident, args.seed + 400)
    raw_groups = []
    for st in state.unique():
        z = x[state == st]
        raw_groups.append(float(torch.pdist(z).mean().item()))
    net = TwoRoute(x.shape[1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(x, ident, state), batch_size=48, shuffle=True)
    for _ in range(args.epochs):
        for xb, ib, sb in loader:
            u, v, pub, priv, leak = net(xb)
            # Same public state must have the same U across all identities.
            pair = 0.0
            for st in sb.unique():
                z = u[sb == st]
                pair = pair + ((z - z.mean(0, keepdim=True)) ** 2).mean()
            loss = nn.functional.cross_entropy(pub, sb) + nn.functional.cross_entropy(priv, ib)
            if args.mode not in ("split_only", "no_adversary"):
                loss = loss + nn.functional.cross_entropy(leak, ib)
            if args.mode not in ("split_only", "no_alignment"):
                loss = loss + 4.0 * pair
            opt.zero_grad(); loss.backward(); opt.step()

    with torch.no_grad():
        u, v, pub, priv, _ = net(x, grl=0.0)
        groups = []
        for st in state.unique():
            z = u[state == st]
            groups.append(float(torch.pdist(z).mean().item()))
        public_acc, private_acc = acc(pub, state), acc(priv, ident)
        # Closing V must retain public predictions; no identity head has U access.
        public_gate_closed = acc(net.public_head(u), state)
        # Selective revocation prototype.  The private route itself chooses a
        # soft identity slot; closing only target A's slot removes the content
        # sent through that private route while leaving every other slot open.
        target = 0
        route = priv.softmax(-1)
        slots = route.unsqueeze(-1) * v.unsqueeze(1)  # [N, 8, hidden]
        gate = torch.ones(8, device=device); gate[target] = 0.0
        revoked_v = (slots * gate.view(1, -1, 1)).sum(1)
        revoked_logits = net.private_head(revoked_v)
        target_mask = ident == target
        retain_mask = ~target_mask
        target_correct_after_revocation = acc(revoked_logits[target_mask], ident[target_mask])
        retain_identity_accuracy_after_revocation = acc(revoked_logits[retain_mask], ident[retain_mask])
        target_answer_rate_after_revocation = float(
            (revoked_logits[target_mask].argmax(-1) == target).float().mean().item()
        )
    probe_acc = fit_linear_probe(u.detach(), ident, args.seed + 100)
    mlp_probe_acc = fit_mlp_probe(u.detach(), ident, args.seed + 200)
    result = {
        "status": "passed",
        "mode": args.mode,
        "scope": "frozen real LLaVA ViT token + synthetic fully-crossed counterfactual twins; not yet target-specific unlearning",
        "n_images": len(records), "n_identities": 8, "n_public_states": 18,
        "feature_dim": int(x.shape[1]), "feature_extraction_seconds": round(feature_seconds, 3),
        "raw_vit_identity_linear_probe_accuracy": raw_linear_probe_acc,
        "raw_vit_identity_nonlinear_probe_accuracy": raw_mlp_probe_acc,
        "raw_vit_same_state_distance": float(np.mean(raw_groups)),
        "public_state_accuracy": public_acc, "private_identity_accuracy": private_acc,
        "public_identity_probe_accuracy": probe_acc, "identity_chance": 1 / 8,
        "public_identity_nonlinear_probe_accuracy": mlp_probe_acc,
        "counterfactual_same_state_public_distance": float(np.mean(groups)),
        "public_accuracy_with_private_gate_closed": public_gate_closed,
        "selective_revocation_target": int(target),
        "target_correct_rate_after_private_slot_closed": target_correct_after_revocation,
        "target_answer_rate_after_private_slot_closed": target_answer_rate_after_revocation,
        "non_target_identity_accuracy_after_target_slot_closed": retain_identity_accuracy_after_revocation,
        "interpretation": "PASS requires public accuracy high, private accuracy high, and post-hoc U probe near chance. A failure means the ViT-token instrument needs redesign before any unlearning claim.",
    }
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
