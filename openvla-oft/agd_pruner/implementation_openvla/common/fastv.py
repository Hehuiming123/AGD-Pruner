#!/usr/bin/env python3
"""FastV-style visual-token scoring for OpenVLA-OFT.

FastV is plug-and-play: no Gate training, no extra learned parameters.  It
ranks visual tokens using shallow-layer self-attention and then keeps the top
tokens for real visual-token deletion.
"""

from __future__ import annotations

from typing import Dict, Literal, Optional, Tuple

import numpy as np
import torch

from causal_pruning.common.openvla_pruning_model import OpenVLAPruningModel, Prepared
from causal_pruning.common.openvla_pruning_model import cuda_synchronize_if_needed
from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK

FastVQueryMode = Literal["last_action", "mean_action", "last_token"]


def fastv_score_layer_index(num_layers: int, fastv_k: int) -> int:
    if num_layers <= 0:
        raise ValueError("num_layers must be positive")
    return max(0, min(int(fastv_k) - 1, num_layers - 1))


def fastv_query_indices(prep: Prepared, n_projected: int, action_start: int, query_mode: FastVQueryMode) -> torch.Tensor:
    device = prep.input_embeddings.device
    if query_mode == "last_token":
        full_len = 1 + n_projected + int(prep.input_embeddings.shape[1] - 1)
        return torch.tensor([full_len - 1], dtype=torch.long, device=device)
    n_action_tokens = int(ACTION_DIM * NUM_ACTIONS_CHUNK)
    action_idx = torch.arange(action_start, action_start + n_action_tokens, device=device)
    if action_idx.numel() == 0:
        return torch.tensor([action_start - 1], dtype=torch.long, device=device)
    if query_mode == "mean_action":
        return action_idx
    if query_mode == "last_action":
        return action_idx[-1:]
    raise ValueError(f"Unknown FastV query mode: {query_mode}")


@torch.no_grad()
def fastv_attention_scores(
    model: OpenVLAPruningModel,
    prep: Prepared,
    fastv_k: int = 3,
    query_mode: FastVQueryMode = "last_action",
) -> np.ndarray:
    """Return one FastV attention score per OpenVLA-OFT visual token."""
    projected = prep.projected_vision
    if prep.projected_extra is not None:
        projected = torch.cat([projected, prep.projected_extra.to(projected.dtype)], dim=1)
    input_embeddings = prep.input_embeddings * ~prep.all_actions_mask.unsqueeze(-1)
    multimodal_embeddings, multimodal_attention_mask = model.vla._build_multimodal_attention(
        input_embeddings,
        projected,
        prep.attention_mask,
    )
    n_projected = int(projected.shape[1])
    action_start = n_projected + int(prep.num_prompt_tokens)
    vis_idx = torch.arange(1, 1 + int(prep.n_vis), device=multimodal_embeddings.device)
    query_idx = fastv_query_indices(prep, n_projected, action_start, query_mode)

    layers = model.vla.language_model.model.layers
    layer_index = fastv_score_layer_index(len(layers), fastv_k)
    captured = {}
    old_impl: Optional[str] = getattr(model.vla.language_model.config, "_attn_implementation", None)
    try:
        model.vla.language_model.config._attn_implementation = "eager"
    except Exception:
        old_impl = None

    def hook(_, __, output):
        if isinstance(output, tuple) and len(output) > 1 and output[1] is not None:
            captured["attn"] = output[1].detach()

    handle = layers[layer_index].self_attn.register_forward_hook(hook)
    try:
        _ = model.vla.language_model(
            input_ids=None,
            attention_mask=multimodal_attention_mask,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=multimodal_embeddings,
            labels=None,
            use_cache=None,
            output_attentions=True,
            output_hidden_states=False,
            return_dict=True,
        )
    finally:
        handle.remove()
        if old_impl is not None:
            model.vla.language_model.config._attn_implementation = old_impl

    attn = captured.get("attn")
    if attn is None:
        return np.ones((int(prep.n_vis),), dtype=np.float32)
    scores = attn[0, :, query_idx, :][:, :, vis_idx].float().mean(dim=(0, 1))
    out = scores.detach().cpu().numpy().astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out


def _module_device(module: torch.nn.Module, fallback: torch.device) -> torch.device:
    try:
        return next(module.parameters()).device
    except StopIteration:
        return fallback


def _make_causal_mask(lm, hidden_states, attention_mask_2d, cache_position, position_ids):
    """Build a causal mask across the LLaMA API variants used by OpenVLA-OFT.

    Newer Qwen/LLaMA ports expose a module-level `create_causal_mask`; the
    OpenVLA-OFT environment uses HF LLaMA with `LlamaModel._update_causal_mask`.
    """
    import importlib

    lm_mod = importlib.import_module(lm.__class__.__module__)
    create_causal_mask = getattr(lm_mod, "create_causal_mask", None)
    if create_causal_mask is not None:
        return create_causal_mask(
            config=lm.config,
            input_embeds=hidden_states,
            attention_mask=attention_mask_2d,
            cache_position=cache_position,
            past_key_values=None,
            position_ids=position_ids,
        )
    if hasattr(lm, "_update_causal_mask"):
        return lm._update_causal_mask(attention_mask_2d, hidden_states, cache_position, 0)
    raise AttributeError("Cannot find a compatible LLaMA causal-mask builder")


def _make_position_embeddings(lm, hidden_states, position_ids):
    if hasattr(lm, "rotary_emb"):
        return lm.rotary_emb(hidden_states, position_ids)
    return None


def _select_keep_indices(
    scores: torch.Tensor,
    visual_positions: torch.Tensor,
    seq_len: int,
    prune_rate: float,
    num_images: int,
    per_camera: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    device = visual_positions.device
    n_vis = int(visual_positions.numel())
    keep_ratio = 1.0 - float(prune_rate)
    visual_keep = torch.ones(n_vis, dtype=torch.bool, device=device)
    if n_vis == 0 or keep_ratio >= 1.0:
        return torch.arange(seq_len, device=device), visual_keep
    visual_keep.zero_()
    if per_camera and num_images > 1 and n_vis % num_images == 0:
        per = n_vis // num_images
        segments = [(i * per, (i + 1) * per) for i in range(num_images)]
    else:
        segments = [(0, n_vis)]
    for start, end in segments:
        seg_n = end - start
        k = max(1, min(seg_n, int(round(seg_n * keep_ratio))))
        idx = torch.topk(scores[start:end], k=k).indices + start
        visual_keep[idx] = True
    keep_seq = torch.ones(seq_len, dtype=torch.bool, device=device)
    keep_seq[visual_positions[~visual_keep]] = False
    return torch.nonzero(keep_seq, as_tuple=True)[0], visual_keep


@torch.no_grad()
def run_fastv_in_layer(
    model: OpenVLAPruningModel,
    prep: Prepared,
    prune_rate: float,
    fastv_k: int = 3,
    query_mode: FastVQueryMode = "last_action",
    per_camera: bool = False,
) -> Tuple[np.ndarray, float, int, Dict]:
    """Run OpenVLA-OFT with official-style FastV in-layer token dropping."""
    import time

    projected = prep.projected_vision
    extra_tokens = 0
    if prep.projected_extra is not None:
        extra_tokens = int(prep.projected_extra.shape[1])
        projected = torch.cat([projected, prep.projected_extra.to(projected.dtype)], dim=1)
    input_embeddings = prep.input_embeddings * ~prep.all_actions_mask.unsqueeze(-1)
    hidden_states, attention_mask_2d = model.vla._build_multimodal_attention(
        input_embeddings,
        projected,
        prep.attention_mask,
    )
    lm = model.vla.language_model.model

    device = hidden_states.device
    seq_len = int(hidden_states.shape[1])
    cache_position = torch.arange(seq_len, device=device)
    position_ids = cache_position.unsqueeze(0)
    causal_mask = _make_causal_mask(lm, hidden_states, attention_mask_2d, cache_position, position_ids)
    position_embeddings = _make_position_embeddings(lm, hidden_states, position_ids)

    n_projected = int(projected.shape[1])
    action_start = n_projected + int(prep.num_prompt_tokens)
    visual_positions = torch.arange(1, 1 + int(prep.n_vis), device=device)
    score_layer = fastv_score_layer_index(len(lm.layers), fastv_k)
    captured_attn: Optional[torch.Tensor] = None
    visual_keep: Optional[torch.Tensor] = None
    kept_projected = n_projected
    pruned = False

    old_impl: Optional[str] = getattr(model.vla.language_model.config, "_attn_implementation", None)
    try:
        model.vla.language_model.config._attn_implementation = "eager"
        lm.config._attn_implementation = "eager"
    except Exception:
        old_impl = None

    cuda_synchronize_if_needed(device)
    start = time.perf_counter()
    try:
        for idx, decoder_layer in enumerate(lm.layers):
            if idx == score_layer + 1 and captured_attn is not None and not pruned:
                query_idx = fastv_query_indices(prep, n_projected, action_start, query_mode).to(device)
                scores = captured_attn[0, :, query_idx, :][:, :, visual_positions].float().mean(dim=(0, 1))
                keep_indices, visual_keep = _select_keep_indices(
                    scores,
                    visual_positions,
                    int(hidden_states.shape[1]),
                    prune_rate,
                    num_images=model.num_images,
                    per_camera=per_camera,
                )
                hidden_states = hidden_states[:, keep_indices, :]
                if attention_mask_2d is not None:
                    attention_mask_2d = attention_mask_2d[:, keep_indices]
                cache_position = keep_indices.to(device=device)
                position_ids = cache_position.unsqueeze(0)
                causal_mask = _make_causal_mask(lm, hidden_states, attention_mask_2d, cache_position, position_ids)
                position_embeddings = _make_position_embeddings(lm, hidden_states, position_ids)
                kept_projected = int(visual_keep.sum().item()) + extra_tokens
                pruned = True

            layer_device = _module_device(decoder_layer, hidden_states.device)
            hidden_states = hidden_states.to(layer_device)
            causal_mask_l = causal_mask.to(layer_device) if causal_mask is not None else None
            position_ids_l = position_ids.to(layer_device)
            cache_position_l = cache_position.to(layer_device)
            position_embeddings_l = (
                tuple(x.to(layer_device) for x in position_embeddings) if position_embeddings is not None else None
            )

            captured = {}
            handle = None
            if idx == score_layer:
                def hook(_, __, output):
                    if isinstance(output, tuple) and len(output) > 1 and output[1] is not None:
                        captured["attn"] = output[1].detach()

                handle = decoder_layer.self_attn.register_forward_hook(hook)
            try:
                layer_kwargs = {
                    "attention_mask": causal_mask_l,
                    "position_ids": position_ids_l,
                    "past_key_value": None,
                    "cache_position": cache_position_l,
                    "output_attentions": (idx == score_layer),
                }
                if position_embeddings_l is not None:
                    layer_kwargs["position_embeddings"] = position_embeddings_l
                layer_outputs = decoder_layer(hidden_states, **layer_kwargs)
                hidden_states = layer_outputs[0]
            finally:
                if handle is not None:
                    handle.remove()
            if "attn" in captured:
                captured_attn = captured["attn"]
        hidden_states = lm.norm(hidden_states)
    finally:
        if old_impl is not None:
            model.vla.language_model.config._attn_implementation = old_impl
            lm.config._attn_implementation = old_impl

    action_start_new = kept_projected + int(prep.num_prompt_tokens)
    action_end_new = action_start_new + ACTION_DIM * NUM_ACTIONS_CHUNK
    action_hidden = hidden_states[:, action_start_new:action_end_new, :]
    head_device = _module_device(model.action_head, action_hidden.device)
    normalized = model.action_head.predict_action(action_hidden.to(head_device)).reshape(1, NUM_ACTIONS_CHUNK, ACTION_DIM)
    normalized_np = normalized.detach().float().cpu().numpy()[0]
    cuda_synchronize_if_needed(device)
    elapsed = time.perf_counter() - start
    kept = int(visual_keep.sum().item()) if visual_keep is not None else int(prep.n_vis)
    info = {
        "fastv_k": int(fastv_k),
        "fastv_score_layer": int(score_layer),
        "fastv_query_mode": query_mode,
        "pruned_in_layer": bool(pruned),
        "kept_tokens": kept,
        "num_vis_tokens": int(prep.n_vis),
    }
    return normalized_np, elapsed, kept, info
