"""TwinGate before a frozen projector or PatchMerger. Slot indices start at zero."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


ABLATIONS = ("full", "single_residual", "no_public", "no_slots", "uniform_route")


@dataclass(frozen=True)
class TwinGateConfig:
    d: int = 1024
    num_slots: int = 20
    rank: int = 16
    scale: float = 1.0
    lambda_route: float = 0.1
    ablation: str = "full"

    def __post_init__(self):
        if self.ablation not in ABLATIONS:
            raise ValueError(f"Unknown ablation: {self.ablation}")
        if min(self.d, self.num_slots, self.rank) <= 0:
            raise ValueError("d, num_slots and rank must be positive")


class TwinGateInterface(nn.Module):
    def __init__(self, config: TwinGateConfig):
        super().__init__()
        self.config = config
        d, k, r, mode = config.d, config.num_slots, config.rank, config.ablation
        self.public_residual = self.slot_down = self.slot_up = self.shared = self.router = None
        self.route_logits: Tensor | None = None
        if mode not in ("no_public", "single_residual"):
            self.public_residual = nn.Linear(d, d, bias=False)
            nn.init.zeros_(self.public_residual.weight)
        if mode == "single_residual":
            self.shared = nn.Linear(d, d, bias=False)
            nn.init.zeros_(self.shared.weight)
        elif mode != "no_slots":
            # Stack A_i vertically and B_i horizontally. Each rank-r block is independent.
            self.slot_down = nn.Linear(d, k * r, bias=False)
            self.slot_up = nn.Linear(k * r, d, bias=False)
            nn.init.zeros_(self.slot_up.weight)
        if mode not in ("no_slots", "uniform_route"):
            self.router = nn.Linear(d, k)
            nn.init.zeros_(self.router.weight)
            nn.init.zeros_(self.router.bias)

    def parameter_counts(self) -> dict[str, int]:
        counts = {"public_residual": 0, "identity_slots": 0, "router": 0}
        for name, param in self.named_parameters():
            key = "identity_slots" if name.startswith("slot_") else name.split(".")[0]
            counts[key] = counts.get(key, 0) + param.numel()
        counts["total"] = sum(counts.values())
        return counts

    def forward(self, h: Tensor, closed_slot: int | None = None) -> Tensor:
        """LLaVA: [B,N,d]. A single Qwen image before PatchMerger: [N,d]."""
        c = self.config
        if h.ndim not in (2, 3) or h.shape[-1] != c.d:
            raise ValueError(f"Expected [N,{c.d}] or [B,N,{c.d}], got {tuple(h.shape)}")
        if closed_slot is not None and (type(closed_slot) is not int or not 0 <= closed_slot < c.num_slots):
            raise ValueError(f"Invalid slot {closed_slot}")
        with torch.autocast(device_type=h.device.type, enabled=False):
            x = h.float().reshape(-1, h.size(-2), c.d)
            out = x if self.public_residual is None else x + self.public_residual(x)
            if c.ablation != "no_slots":
                if self.router is None:
                    rho = x.new_full((x.size(0), c.num_slots), 1 / c.num_slots)
                else:
                    self.route_logits = self.router(x.mean(dim=1))
                    rho = self.route_logits.softmax(dim=-1)
                # Mask after softmax. Never renormalize the still-open slots.
                gate = x.new_ones(c.num_slots)
                if closed_slot is not None:
                    gate[closed_slot] = 0
                weights = rho * gate
                if self.shared is not None:
                    delta = self.shared(x) * weights.sum(dim=1)[:, None, None]
                else:
                    # Move the scalar weights through B_i to avoid a [B,N,K,d] tensor.
                    low = self.slot_down(x).unflatten(-1, (c.num_slots, c.rank))
                    delta = self.slot_up((low * weights[:, None, :, None]).flatten(-2))
                out = out + c.scale * delta
        return out.reshape_as(h).to(h.dtype)


class TwinGateProjectorWrapper(nn.Module):
    def __init__(self, projector: nn.Module, interface: TwinGateInterface):
        super().__init__()
        self.projector = projector.requires_grad_(False)
        self.interface = interface
        self.closed_slot: int | None = None

    def set_gate(self, closed_slot: int | None):
        """None selects Full. An integer selects Gate(A) for the whole batch."""
        self.closed_slot = closed_slot

    @property
    def route_logits(self) -> Tensor | None:
        return self.interface.route_logits

    def forward(self, image_features: Tensor, *args, **kwargs) -> Tensor:
        return self.projector(self.interface(image_features, self.closed_slot), *args, **kwargs)


def compute_dual_state_loss(
    gen_loss: Tensor,
    route_logits: Tensor | None,
    slot_ids: int | Tensor,
    is_target: bool | Tensor,
    lambda_route: float = 0.1,
) -> tuple[Tensor, Tensor]:
    """Return (total loss, route CE). gen_loss is answer-token CE from the frozen model."""
    if route_logits is None or is_target is False:
        return gen_loss, gen_loss.new_zeros(())
    batch = route_logits.size(0)
    labels = torch.as_tensor(slot_ids, device=route_logits.device, dtype=torch.long).reshape(-1)
    labels = labels.expand(batch)
    if is_target is not True:
        mask = torch.as_tensor(is_target, device=route_logits.device, dtype=torch.bool).reshape(-1).expand(batch)
        if not mask.any():
            return gen_loss, gen_loss.new_zeros(())
        route_logits, labels = route_logits[mask], labels[mask]
    route_loss = F.cross_entropy(route_logits, labels)
    return gen_loss + lambda_route * route_loss, route_loss
