"""PI0.5/OpenPI adapter skeleton."""

from __future__ import annotations

import torch


class PI05Adapter:
    def __init__(self, checkpoint: str, data_root: str, device: torch.device | str = "cuda"):
        self.checkpoint = checkpoint
        self.data_root = data_root
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.policy = None

    def iter_samples(self, num_frames: int):
        raise NotImplementedError("Connect this method to the LIBERO demonstration sampler.")

    def forward_with_tokens(self, sample: dict) -> dict:
        raise NotImplementedError("Return OpenPI prefix visual tokens and action chunk.")

    def action_loss_self(self, output: dict) -> torch.Tensor:
        return output["action_pred"].float().pow(2).mean()

    def action_loss_residual(self, output: dict, sample: dict) -> torch.Tensor:
        return (output["action_pred"].float() - sample["expert_action"].float()).pow(2).mean()

    def materialize_record(self, sample, output, self_scores, residual_scores, fused_scores) -> dict:
        return {
            "token_features": output["visual_tokens"].detach().cpu(),
            "positions": output["positions"].detach().cpu(),
            "camera_ids": output["camera_ids"].detach().cpu(),
            "text_features": output["text_features"].detach().cpu(),
            "state_features": output["state_features"].detach().cpu(),
            "valid_mask": output.get("valid_mask", torch.ones_like(fused_scores, dtype=torch.bool)).detach().cpu(),
            "self_scores": self_scores.detach().cpu(),
            "residual_scores": residual_scores.detach().cpu(),
            "fused_scores": fused_scores.detach().cpu(),
        }
