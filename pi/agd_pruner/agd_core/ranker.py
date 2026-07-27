"""Lightweight token ranker used by AGD-Pruner."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class RankerConfig:
    token_dim: int
    text_dim: int | None = None
    state_dim: int = 8
    hidden_dim: int = 512
    pos_dim: int = 32
    camera_dim: int = 16
    text_proj_dim: int = 128
    state_proj_dim: int = 32
    num_cameras: int = 3
    dropout: float = 0.1
    use_camera: bool = True
    use_state: bool = True
    model_type: str = "AGDTokenRanker"


class AGDTokenRanker(nn.Module):
    """MLP ranker that predicts one importance logit per visual token.

    The ranker does not predict robot actions.  It learns the relative token
    ordering induced by offline Self-Action and Expert-Residual sensitivities.
    """

    def __init__(self, config: RankerConfig):
        super().__init__()
        self.config = config
        text_dim = int(config.text_dim or config.token_dim)

        self.token_norm = nn.LayerNorm(config.token_dim)
        self.pos_proj = nn.Sequential(
            nn.Linear(2, config.pos_dim),
            nn.GELU(),
            nn.LayerNorm(config.pos_dim),
        )
        self.text_proj = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, config.text_proj_dim),
            nn.GELU(),
            nn.LayerNorm(config.text_proj_dim),
        )
        if config.use_camera:
            self.camera_emb = nn.Embedding(config.num_cameras, config.camera_dim)
        else:
            self.camera_emb = None
        if config.use_state:
            self.state_proj = nn.Sequential(
                nn.LayerNorm(config.state_dim),
                nn.Linear(config.state_dim, config.state_proj_dim),
                nn.GELU(),
                nn.LayerNorm(config.state_proj_dim),
            )
        else:
            self.state_proj = None

        in_dim = config.token_dim + config.pos_dim + config.text_proj_dim
        if config.use_camera:
            in_dim += config.camera_dim
        if config.use_state:
            in_dim += config.state_proj_dim

        self.score_net = nn.Sequential(
            nn.Linear(in_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, 1),
        )

    def forward(
        self,
        token_features: torch.Tensor,
        positions: torch.Tensor,
        camera_ids: torch.Tensor | None,
        text_features: torch.Tensor,
        state_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return ranker predictions with shape `[B, N]`."""

        if token_features.ndim != 3:
            raise ValueError("token_features must have shape [B, N, D]")
        batch, num_tokens, _ = token_features.shape

        token = self.token_norm(token_features.float())
        pos = self.pos_proj(positions.float())
        text = self.text_proj(text_features.float()).unsqueeze(1).expand(batch, num_tokens, -1)
        pieces = [token, pos, text]

        if self.config.use_camera:
            if camera_ids is None:
                camera_ids = torch.zeros(batch, num_tokens, device=token.device, dtype=torch.long)
            cam = camera_ids.long().clamp(0, self.config.num_cameras - 1)
            pieces.append(self.camera_emb(cam))

        if self.config.use_state:
            if state_features is None:
                state_features = token_features.new_zeros(batch, self.config.state_dim)
            state = state_features.float()
            if state.shape[-1] < self.config.state_dim:
                state = F.pad(state, (0, self.config.state_dim - state.shape[-1]))
            state = state[..., : self.config.state_dim]
            state = self.state_proj(state).unsqueeze(1).expand(batch, num_tokens, -1)
            pieces.append(state)

        return self.score_net(torch.cat(pieces, dim=-1)).squeeze(-1)


def _state_dict_from_checkpoint(obj: dict[str, Any]) -> dict[str, torch.Tensor]:
    for key in ("model_state", "model_state_dict", "state_dict", "model"):
        value = obj.get(key)
        if isinstance(value, dict):
            return value
    return obj


def save_ranker_checkpoint(path: str | Path, model: AGDTokenRanker, extra: dict[str, Any] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "config": asdict(model.config),
        "model_state": model.state_dict(),
    }
    if extra:
        payload["extra"] = dict(extra)
    torch.save(payload, path)


def load_ranker_checkpoint(
    path: str | Path,
    config: RankerConfig | None = None,
    device: str | torch.device = "cpu",
    strict: bool = True,
) -> AGDTokenRanker:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if config is None:
        if isinstance(ckpt, dict) and isinstance(ckpt.get("config"), dict):
            config = RankerConfig(**ckpt["config"])
        else:
            raise ValueError("Checkpoint has no config. Pass RankerConfig explicitly.")
    model = AGDTokenRanker(config).to(device)
    state = _state_dict_from_checkpoint(ckpt if isinstance(ckpt, dict) else {"model": ckpt})
    missing, unexpected = model.load_state_dict(state, strict=strict)
    if not strict and (missing or unexpected):
        print(f"[AGD] non-strict load: missing={len(missing)} unexpected={len(unexpected)}")
    model.eval()
    return model
