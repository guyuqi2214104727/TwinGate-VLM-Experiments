"""TwinGate's only visual-to-language interface.

The wrapper is intentionally conservative: at initialization it is exactly the
base projector.  The language model receives only BaseProj(U + gated(V)); it
never receives a second raw visual-feature input from this module.
"""
from __future__ import annotations

import torch
from torch import nn


class TwinGateProjector(nn.Module):
    def __init__(self, base: nn.Module, vision_dim: int, slots: int = 8) -> None:
        super().__init__()
        self.base = base
        self.public_delta = nn.Linear(vision_dim, vision_dim, bias=False)
        self.private_delta = nn.Linear(vision_dim, vision_dim, bias=False)
        self.router = nn.Linear(vision_dim, slots)
        self.register_buffer("slot_gate", torch.ones(slots))
        for layer in (self.public_delta, self.private_delta, self.router):
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        self.last_public: torch.Tensor | None = None
        self.last_private: torch.Tensor | None = None
        self.last_route: torch.Tensor | None = None

    def set_slot_gate(self, index: int, value: float) -> None:
        self.slot_gate[index] = float(value)

    def reset_gates(self) -> None:
        self.slot_gate.fill_(1.0)

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        # U starts as the original visual representation, V starts at zero.
        # Thus the installed module cannot manufacture a forgetting effect.
        u = image_features + self.public_delta(image_features)
        v = self.private_delta(image_features)
        route = self.router(image_features.mean(dim=1)).softmax(dim=-1)
        gate = (route * self.slot_gate).sum(dim=-1).view(-1, 1, 1)
        self.last_public, self.last_private, self.last_route = u, v, route
        return self.base(u + gate * v)
