"""PI0.5 adapter for the canonical OpenVLA-OFT Gate implementation.

The only architecture-specific adaptation is zero-padding PI0.5's seven
robot-state values to OpenVLA-OFT's eight-value proprio input.  The Gate MLP,
ranking loss, checkpoint layout, and overlap metric are imported directly from
the OpenVLA-OFT implementation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
OPENVLA_OFT = ROOT / "openvla-oft"
if str(OPENVLA_OFT) not in sys.path:
    sys.path.insert(0, str(OPENVLA_OFT))

from causal_pruning.common.gate import GateConfig, GateMLP, gate_loss, overlap_at_keep, save_checkpoint, write_json


class Pi05Gate(nn.Module):
    """Canonical GateMLP with the PI0.5 state-layout adapter."""

    def __init__(self, model: GateMLP):
        super().__init__()
        self.model = model
        self.config = model.config

    def forward(self, token_feat, pos, cam_id, instr_embed, state=None):
        if state is not None:
            state = state.float()
            if state.shape[-1] < self.config.proprio_dim:
                state = torch.nn.functional.pad(state, (0, self.config.proprio_dim - state.shape[-1]))
            else:
                state = state[..., : self.config.proprio_dim]
        return self.model(token_feat, pos, cam_id, instr_embed, state)


def make_pi05_gate(*, token_dim: int, hidden_dim: int, dropout: float, num_cameras: int = 3) -> Pi05Gate:
    model = GateMLP(
        GateConfig(
            token_dim=int(token_dim),
            hidden_dim=int(hidden_dim),
            dropout=float(dropout),
            num_cameras=int(num_cameras),
            proprio_dim=8,
            model_type="OpenVLAGateMLP_PI05StatePadded",
        )
    )
    return Pi05Gate(model)


def load_pi05_gate_checkpoint(path: str | Path, device: str | torch.device = "cuda") -> tuple[Pi05Gate, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = GateConfig(**ckpt["config"])
    model = Pi05Gate(GateMLP(cfg)).to(device)
    model.model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt
