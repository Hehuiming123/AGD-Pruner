#!/usr/bin/env python3
"""CogACT SIMPLER online Gate pruning utilities.

The Gate is scored at the intended insertion point: after the vision encoder
and projector produce 256 visual tokens, and before the LLM/cognition pass.
Its conditioning vector is a prompt/text embedding from the LLM embedding table,
which is available without running the full VLM. Selected visual tokens are
then physically gathered for one pruned cognition/action pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from code_for_analysis.cogact_pruning.cogact_full_action_utils import (
    prepare_inputs,
    prompt_text_embedding,
    token_positions_16x16,
)
from code_for_analysis.cogact_pruning.train_cogact_gate_from_cache_singleview import CogACTSingleViewGate


@dataclass
class GatePruneStats:
    gate_ms: list[float] = field(default_factory=list)
    pruned_vlm_ms: list[float] = field(default_factory=list)
    action_head_ms: list[float] = field(default_factory=list)
    total_predict_ms: list[float] = field(default_factory=list)
    keep_tokens: list[int] = field(default_factory=list)


def load_gate(path: str, device: torch.device) -> CogACTSingleViewGate:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    args = ckpt.get("args", {})
    gate = CogACTSingleViewGate(
        token_dim=int(args.get("token_dim", 4096)),
        hidden_dim=int(args.get("hidden_dim", 512)),
        dropout=float(args.get("dropout", 0.1)),
    ).to(device)
    gate.load_state_dict(ckpt["model_state_dict"], strict=True)
    gate.eval()
    return gate


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _vision_project(vlm, pixel_values):
    if isinstance(pixel_values, dict):
        patch_features = vlm.vision_backbone(pixel_values)
    else:
        patch_features = vlm.vision_backbone(pixel_values)
    return vlm.projector(patch_features)


def _llm_cognition_from_projected(
    vlm,
    input_ids: torch.Tensor,
    projected: torch.Tensor,
    *,
    keep_idx: torch.Tensor | None = None,
    full_visual_tokens: int | None = None,
):
    input_embeddings = vlm.llm_backbone.embed_input_ids(input_ids)
    fused = torch.cat([input_embeddings[:, :1, :], projected, input_embeddings[:, 1:, :]], dim=1)
    attention_mask = torch.ones(fused.shape[:2], dtype=torch.bool, device=fused.device)
    position_ids = None
    if keep_idx is not None and full_visual_tokens is not None:
        keep_pos = keep_idx.to(device=fused.device, dtype=torch.long).view(1, -1) + 1
        text_len = int(input_embeddings.shape[1] - 1)
        text_pos = torch.arange(
            int(full_visual_tokens) + 1,
            int(full_visual_tokens) + 1 + text_len,
            device=fused.device,
            dtype=torch.long,
        ).view(1, -1)
        position_ids = torch.cat(
            [
                torch.zeros((1, 1), device=fused.device, dtype=torch.long),
                keep_pos,
                text_pos,
            ],
            dim=1,
        )
    output = vlm.llm_backbone(
        input_ids=None,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=None,
        inputs_embeds=fused,
        labels=None,
        use_cache=None,
        output_attentions=False,
        output_hidden_states=True,
        return_dict=True,
    )
    return output.hidden_states[-1][:, -1, :].unsqueeze(1)


def _normalize01(scores: torch.Tensor) -> torch.Tensor:
    return (scores - scores.min(dim=-1, keepdim=True).values) / torch.clamp(
        scores.max(dim=-1, keepdim=True).values - scores.min(dim=-1, keepdim=True).values,
        min=1e-6,
    )


def spatial_diverse_keep_indices(
    token_features: torch.Tensor,
    scores: torch.Tensor,
    keep_count: int,
    *,
    lambda_redundancy: float = 0.04,
    candidate_ratio: float = 2.0,
) -> torch.Tensor:
    """Select a single-view Global Top-K set with lightweight MMR redundancy control."""
    if token_features.ndim == 2:
        token_features = token_features.unsqueeze(0)
    if scores.ndim == 1:
        scores = scores.unsqueeze(0)
    n = int(scores.shape[-1])
    k = max(1, min(n, int(keep_count)))
    base = _normalize01(scores.detach().float())
    if k >= n or float(lambda_redundancy) <= 0:
        return torch.topk(base, k=k, dim=-1).indices.squeeze(0).sort().values

    cand_k = max(k, min(n, int(round(k * float(candidate_ratio)))))
    cand = torch.topk(base, k=cand_k, dim=-1).indices.squeeze(0)
    feat = F.normalize(token_features.detach().float()[0, cand], dim=-1)
    sim = feat @ feat.T
    cand_base = base[0, cand]

    selected: list[int] = []
    available = torch.ones(cand_k, dtype=torch.bool, device=cand.device)
    for _ in range(k):
        if not selected:
            local = int(torch.argmax(cand_base).item())
        else:
            sel = torch.as_tensor(selected, device=cand.device, dtype=torch.long)
            redundancy = sim[:, sel].max(dim=1).values
            mmr = cand_base - float(lambda_redundancy) * redundancy
            mmr = mmr.masked_fill(~available, -torch.inf)
            local = int(torch.argmax(mmr).item())
        selected.append(local)
        available[local] = False

    return cand[torch.as_tensor(selected, device=cand.device, dtype=torch.long)].sort().values


def spatial_diverse_keep_mask(
    token_features: torch.Tensor,
    scores: torch.Tensor,
    keep_count: int,
    *,
    lambda_redundancy: float = 0.04,
    candidate_ratio: float = 2.0,
) -> np.ndarray:
    keep_idx = spatial_diverse_keep_indices(
        token_features,
        scores,
        keep_count,
        lambda_redundancy=lambda_redundancy,
        candidate_ratio=candidate_ratio,
    )
    n = int(scores.shape[-1])
    mask = np.zeros(n, dtype=bool)
    mask[keep_idx.detach().cpu().numpy().astype(np.int64)] = True
    return mask


@torch.no_grad()
def select_keep_indices(
    vla,
    gate: CogACTSingleViewGate,
    image: Image.Image,
    instruction: str,
    prune_rate: float,
    *,
    lambda_redundancy: float = 0.04,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    input_ids, pixel_values = prepare_inputs(vla, image, instruction)
    autocast_dtype = vla.vlm.llm_backbone.half_precision_dtype
    with torch.autocast("cuda", dtype=autocast_dtype, enabled=vla.vlm.enable_mixed_precision_training):
        projected = _vision_project(vla.vlm, pixel_values)

    token = projected.detach().float()
    instr = prompt_text_embedding(vla, instruction).detach().float().unsqueeze(0)
    n = int(token.shape[1])
    pos = torch.as_tensor(token_positions_16x16(n), device=next(gate.parameters()).device, dtype=torch.float32).unsqueeze(0)
    scores = gate(
        token.to(next(gate.parameters()).device),
        pos,
        instr.to(next(gate.parameters()).device),
    ).detach().float()
    keep_count = max(1, min(n, int(np.floor((1.0 - float(prune_rate)) * n))))
    keep_idx = spatial_diverse_keep_indices(
        token.to(next(gate.parameters()).device),
        scores,
        keep_count,
        lambda_redundancy=float(lambda_redundancy),
    ).to(projected.device)
    meta = {
        "num_visual_tokens": n,
        "keep_tokens": int(keep_count),
        "prune_rate": float(prune_rate),
        "lambda_redundancy": float(lambda_redundancy),
        "selection_policy": "single_view_global_topk_mmr",
    }
    return input_ids, pixel_values, projected, keep_idx, meta


@torch.no_grad()
def predict_action_pruned(
    vla,
    gate: CogACTSingleViewGate,
    image: Image.Image,
    instruction: str,
    *,
    unnorm_key: str,
    cfg_scale: float,
    use_ddim: bool,
    num_ddim_steps: int,
    prune_rate: float,
    lambda_redundancy: float,
    stats: GatePruneStats | None = None,
):
    _sync()
    t0 = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
    t1 = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
    if t0 is not None:
        t0.record()
    input_ids, _pixel_values, projected_full, keep_idx, meta = select_keep_indices(
        vla, gate, image, instruction, prune_rate, lambda_redundancy=lambda_redundancy
    )
    if t1 is not None:
        t1.record(); _sync(); gate_ms = float(t0.elapsed_time(t1))
    else:
        gate_ms = 0.0

    event_a = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
    event_b = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
    if event_a is not None:
        event_a.record()
    projected_pruned = projected_full[:, keep_idx, :]
    autocast_dtype = vla.vlm.llm_backbone.half_precision_dtype
    with torch.autocast("cuda", dtype=autocast_dtype, enabled=vla.vlm.enable_mixed_precision_training):
        cognition = _llm_cognition_from_projected(
            vla.vlm,
            input_ids,
            projected_pruned,
            keep_idx=keep_idx,
            full_visual_tokens=int(projected_full.shape[1]),
        )
    if event_b is not None:
        event_b.record(); _sync(); pruned_vlm_ms = float(event_a.elapsed_time(event_b))
    else:
        pruned_vlm_ms = 0.0

    event_c = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
    event_d = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
    if event_c is not None:
        event_c.record()
    using_cfg = cfg_scale > 1.0
    model_dtype = next(vla.action_model.net.parameters()).dtype
    cognition = cognition.to(model_dtype)
    noise = torch.randn(
        cognition.shape[0],
        vla.future_action_window_size + 1,
        vla.action_model.in_channels,
        device=cognition.device,
        dtype=model_dtype,
    )
    if using_cfg:
        noise = torch.cat([noise, noise], 0)
        uncondition = vla.action_model.net.z_embedder.uncondition.unsqueeze(0).expand(cognition.shape[0], 1, -1)
        z = torch.cat([cognition, uncondition.to(cognition.dtype)], 0)
        model_kwargs = dict(z=z, cfg_scale=float(cfg_scale))
        sample_fn = vla.action_model.net.forward_with_cfg
    else:
        model_kwargs = dict(z=cognition)
        sample_fn = vla.action_model.net.forward
    if use_ddim and num_ddim_steps is not None:
        if vla.action_model.ddim_diffusion is None:
            vla.action_model.create_ddim(ddim_step=int(num_ddim_steps))
        samples = vla.action_model.ddim_diffusion.ddim_sample_loop(
            sample_fn,
            noise.shape,
            noise,
            clip_denoised=False,
            model_kwargs=model_kwargs,
            progress=False,
            device=cognition.device,
            eta=0.0,
        )
    else:
        samples = vla.action_model.diffusion.p_sample_loop(
            sample_fn,
            noise.shape,
            noise,
            clip_denoised=False,
            model_kwargs=model_kwargs,
            progress=False,
            device=cognition.device,
        )
    if using_cfg:
        samples, _ = samples.chunk(2, dim=0)
    if event_d is not None:
        event_d.record(); _sync(); action_head_ms = float(event_c.elapsed_time(event_d))
    else:
        action_head_ms = 0.0

    normalized_actions = samples[0].float().cpu().numpy()
    action_norm_stats = vla.get_action_stats(unnorm_key)
    mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["q01"], dtype=bool))
    action_high, action_low = np.array(action_norm_stats["q99"]), np.array(action_norm_stats["q01"])
    normalized_actions = np.clip(normalized_actions, -1, 1)
    normalized_actions[:, 6] = np.where(normalized_actions[:, 6] < 0.5, 0, 1)
    actions = np.where(
        mask,
        0.5 * (normalized_actions + 1) * (action_high - action_low) + action_low,
        normalized_actions,
    )
    if stats is not None:
        stats.gate_ms.append(gate_ms)
        stats.pruned_vlm_ms.append(pruned_vlm_ms)
        stats.action_head_ms.append(action_head_ms)
        stats.total_predict_ms.append(gate_ms + pruned_vlm_ms + action_head_ms)
        stats.keep_tokens.append(int(meta["keep_tokens"]))
    return actions, normalized_actions


def attach_pruned_predict(policy, gate_checkpoint: str, *, prune_rate: float, lambda_redundancy: float = 0.04):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gate = load_gate(gate_checkpoint, device)
    stats = GatePruneStats()
    original = policy.vla.predict_action

    def _predict_action(image, instruction, unnorm_key=None, cfg_scale=1.5, use_ddim=False, num_ddim_steps=5, **kwargs):
        return predict_action_pruned(
            policy.vla,
            gate,
            image,
            instruction,
            unnorm_key=unnorm_key or policy.unnorm_key,
            cfg_scale=float(cfg_scale),
            use_ddim=bool(use_ddim),
            num_ddim_steps=int(num_ddim_steps),
            prune_rate=float(prune_rate),
            lambda_redundancy=float(lambda_redundancy),
            stats=stats,
        )

    policy.vla.predict_action = _predict_action
    policy._starvla_original_predict_action = original
    policy._starvla_gate_prune_stats = stats
    return policy
