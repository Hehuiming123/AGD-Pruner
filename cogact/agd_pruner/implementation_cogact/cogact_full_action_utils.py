#!/usr/bin/env python3
"""Shared CogACT utilities for final-action visual-token gradients."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageEnhance
from transformers import LlamaTokenizerFast


SIMPLER_OBJECTS = (
    "blue plastic bottle",
    "pepsi can",
    "orange",
    "7up can",
    "apple",
    "sponge",
    "coke can",
    "redbull can",
)

OBJECT_ALIASES = {
    "7 up can": "7up can",
    "seven up can": "7up can",
    "red bull can": "redbull can",
    "coca cola can": "coke can",
    "coca-cola can": "coke can",
    "coca-cola": "coke can",
}


TASK_QUOTAS = {
    "pick_coke_can": 60,
    "move_near": 100,
    "drawer_open_top": 20,
    "drawer_open_middle": 20,
    "drawer_open_bottom": 20,
    "drawer_close_top": 20,
    "drawer_close_middle": 20,
    "drawer_close_bottom": 20,
    "apple_open_top": 60,
    "apple_place_apple_top": 60,
}


def stable_int_hash(text: str, modulo: int = 2**31 - 1) -> int:
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:12], 16) % modulo


def image_sha1(image: np.ndarray | Image.Image) -> str:
    arr = np.asarray(image)
    return hashlib.sha1(arr.tobytes()).hexdigest()


def normalize_instruction(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def canonical_simpler_object(text: str) -> str | None:
    text = normalize_instruction(text)
    text = re.sub(r"^(the|a|an) ", "", text)
    text = OBJECT_ALIASES.get(text, text)
    return text if text in SIMPLER_OBJECTS else None


def parse_move_near(instruction: str) -> tuple[str, str] | None:
    ins = normalize_instruction(instruction)
    match = re.fullmatch(r"move (?:the )?(.+?) near (?:the )?(.+)", ins)
    if not match:
        return None
    src = canonical_simpler_object(match.group(1))
    dst = canonical_simpler_object(match.group(2))
    if src is None or dst is None or src == dst:
        return None
    return src, dst


def task_candidates(instruction: str) -> list[str]:
    ins = normalize_instruction(instruction)
    out: list[str] = []
    if re.fullmatch(r"(pick|pick up|grab|grasp|lift) (?:the )?coke can", ins):
        out.append("pick_coke_can")
    if parse_move_near(ins) is not None:
        out.append("move_near")
    for level in ("top", "middle", "bottom"):
        if f"open {level} drawer" in ins or f"open the {level} drawer" in ins:
            if level == "top":
                out.append("drawer_open_top")
                out.append("apple_open_top")
            else:
                out.append(f"drawer_open_{level}")
        if f"close {level} drawer" in ins or f"close the {level} drawer" in ins:
            out.append(f"drawer_close_{level}")
    if "apple" in ins and ("top drawer" in ins) and ("place" in ins or "put" in ins) and ("in" in ins or "into" in ins):
        out.append("apple_place_apple_top")
    return out


def choose_task_group(candidates: list[str], counts: dict[str, int], quotas: dict[str, int] | None = None) -> str | None:
    quotas = quotas or TASK_QUOTAS
    valid = [g for g in candidates if counts.get(g, 0) < quotas.get(g, 0)]
    if not valid:
        return None
    # Fill narrower drawer quotas before the larger apple_open_top bucket.
    valid.sort(key=lambda g: (counts.get(g, 0) / max(quotas.get(g, 1), 1), quotas.get(g, 0), g))
    return valid[0]


def step_action(step: dict[str, Any]) -> np.ndarray:
    act = step["action"]
    gripper = act.get("gripper_closedness_action", np.zeros((1,), dtype=np.float32))
    return np.concatenate(
        [
            np.asarray(act["world_vector"], dtype=np.float32),
            np.asarray(act["rotation_delta"], dtype=np.float32),
            np.asarray(gripper, dtype=np.float32),
        ],
        axis=0,
    ).astype(np.float32)


def expert_chunk(steps: list[dict[str, Any]], start: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    chunk = []
    valid = []
    for i in range(horizon):
        idx = min(start + i, len(steps) - 1)
        chunk.append(step_action(steps[idx]))
        valid.append(float(start + i < len(steps)))
    return np.stack(chunk, axis=0).astype(np.float32), np.asarray(valid, dtype=np.float32)


def normalize_actions(actions: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    q01 = np.asarray(stats["q01"], dtype=np.float32)
    q99 = np.asarray(stats["q99"], dtype=np.float32)
    mask = np.asarray(stats.get("mask", np.ones_like(q01, dtype=bool)), dtype=bool)
    denom = np.maximum(q99 - q01, 1e-6)
    norm = 2.0 * (actions - q01) / denom - 1.0
    norm = np.where(mask, norm, actions)
    return np.clip(norm, -1.0, 1.0).astype(np.float32)


def rank_norm_np(scores: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    x = np.asarray(scores, dtype=np.float32).reshape(-1)
    if valid is None:
        valid = np.isfinite(x)
    valid = np.asarray(valid, dtype=bool).reshape(-1)
    out = np.zeros_like(x, dtype=np.float32)
    idx = np.where(valid)[0]
    if idx.size <= 1:
        return out
    vals = np.nan_to_num(x[idx].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    order = np.argsort(np.argsort(vals, kind="stable"), kind="stable").astype(np.float32)
    out[idx] = order / max(float(idx.size - 1), 1.0)
    return out


def normalize_scores(scores: np.ndarray, valid: np.ndarray) -> dict[str, np.ndarray]:
    values = np.asarray(scores, dtype=np.float32).reshape(-1).copy()
    valid = np.asarray(valid, dtype=bool).reshape(-1)
    values[~valid] = 0.0
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    values = np.maximum(values, 0.0)
    total = float(values.sum())
    maximum = float(values.max()) if values.size else 0.0
    log_values = np.log1p(values)
    return {
        "raw": values.astype(np.float32),
        "sum_norm": (values / max(total, 1e-12)).astype(np.float32),
        "max_norm": (values / max(maximum, 1e-12)).astype(np.float32),
        "log1p_sum_norm": (log_values / max(float(log_values.sum()), 1e-12)).astype(np.float32),
    }


def token_positions_16x16(num_tokens: int) -> np.ndarray:
    side = int(round(math.sqrt(num_tokens)))
    if side * side != num_tokens:
        xs = np.linspace(0.0, 1.0, num_tokens, dtype=np.float32)
        return np.stack([xs, np.zeros_like(xs)], axis=-1)
    yy, xx = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
    pos = np.stack([xx.reshape(-1), yy.reshape(-1)], axis=-1).astype(np.float32)
    return pos / max(side - 1, 1)


def maybe_va_augment(image: Image.Image, seed: int, strength: float = 0.2) -> Image.Image:
    rng = np.random.default_rng(int(seed))
    img = image.convert("RGB")
    img = ImageEnhance.Brightness(img).enhance(float(rng.uniform(1.0 - strength, 1.0 + strength)))
    img = ImageEnhance.Contrast(img).enhance(float(rng.uniform(1.0 - strength, 1.0 + strength)))
    if rng.random() < 0.35:
        arr = np.asarray(img).copy()
        h, w = arr.shape[:2]
        box_w = int(rng.integers(max(4, w // 18), max(5, w // 8)))
        box_h = int(rng.integers(max(4, h // 18), max(5, h // 8)))
        x0 = int(rng.integers(0, max(1, w - box_w)))
        y0 = int(rng.integers(0, max(1, h - box_h)))
        color = rng.integers(0, 255, size=(3,), dtype=np.uint8)
        arr[y0 : y0 + box_h, x0 : x0 + box_w] = color
        img = Image.fromarray(arr)
    return img


class ProjectorHook:
    def __init__(self, module: torch.nn.Module):
        self.tensor: torch.Tensor | None = None
        self.keep_mask: torch.Tensor | None = None
        self.handle = module.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        tensor = output.detach()
        if self.keep_mask is not None:
            mask = self.keep_mask.to(device=tensor.device, dtype=tensor.dtype).view(1, -1, 1)
            tensor = tensor * mask
        tensor = tensor.detach().requires_grad_(True)
        if torch.is_grad_enabled():
            tensor.retain_grad()
        self.tensor = tensor
        return tensor

    def close(self):
        self.handle.remove()


def prepare_prompt_input_ids(vla, instruction: str):
    tokenizer = vla.vlm.llm_backbone.tokenizer
    prompt_builder = vla.vlm.get_prompt_builder()
    prompt_builder.add_turn(role="human", message=f"What action should the robot take to {instruction.lower()}?")
    prompt_text = prompt_builder.get_prompt()
    input_ids = tokenizer(prompt_text, truncation=True, return_tensors="pt").input_ids.to(vla.vlm.device)
    if not isinstance(tokenizer, LlamaTokenizerFast):
        raise ValueError(f"Unsupported tokenizer type: {type(tokenizer)}")
    suffix = torch.tensor([[29871, 2]], dtype=torch.long, device=vla.vlm.device)
    input_ids = torch.cat((input_ids, suffix), dim=1)
    return input_ids


def prompt_text_embedding(vla, instruction: str) -> torch.Tensor:
    input_ids = prepare_prompt_input_ids(vla, instruction)
    with torch.no_grad():
        embeds = vla.vlm.llm_backbone.embed_input_ids(input_ids).float()
        # Exclude BOS and the final cognition-token suffix. This is available
        # before the visual tokens enter the LLM, so it is valid for online Gate scoring.
        if embeds.shape[1] > 3:
            pooled = embeds[:, 1:-1, :].mean(dim=1)
        else:
            pooled = embeds.mean(dim=1)
    return pooled.squeeze(0)


def prepare_inputs(vla, image: Image.Image, instruction: str):
    image_transform = vla.vlm.vision_backbone.image_transform
    input_ids = prepare_prompt_input_ids(vla, instruction)
    pixel_values = image_transform(image)
    if isinstance(pixel_values, torch.Tensor):
        pixel_values = pixel_values[None, ...].to(vla.vlm.device)
    else:
        pixel_values = {k: v[None, ...].to(vla.vlm.device) for k, v in pixel_values.items()}
    return input_ids, pixel_values


def encode_cognition(vla, hook: ProjectorHook, image: Image.Image, instruction: str):
    hook.tensor = None
    input_ids, pixel_values = prepare_inputs(vla, image, instruction)
    autocast_dtype = vla.vlm.llm_backbone.half_precision_dtype
    with torch.autocast("cuda", dtype=autocast_dtype, enabled=vla.vlm.enable_mixed_precision_training):
        output = vla.vlm(
            input_ids=input_ids,
            pixel_values=pixel_values,
            output_hidden_states=True,
            return_dict=True,
        )
        cognition = output.hidden_states[-1][:, -1, :].unsqueeze(1)
    if hook.tensor is None:
        raise RuntimeError("projector hook did not capture visual tokens")
    return cognition


def _make_cfg(vla, cognition: torch.Tensor, base_noise: torch.Tensor, cfg_scale: float):
    if cfg_scale <= 1.0:
        return base_noise, vla.action_model.net.forward, {"z": cognition}
    uncond = vla.action_model.net.z_embedder.uncondition
    uncond = uncond.unsqueeze(0).expand(cognition.shape[0], 1, -1).to(cognition.dtype)
    noise = torch.cat([base_noise, base_noise], dim=0)
    z = torch.cat([cognition, uncond], dim=0)
    return noise, vla.action_model.net.forward_with_cfg, {"z": z, "cfg_scale": float(cfg_scale)}


def ddim_final_action(vla, cognition: torch.Tensor, noise: torch.Tensor, *, ddim_steps: int = 10, cfg_scale: float = 1.5) -> torch.Tensor:
    if vla.action_model.ddim_diffusion is None or len(vla.action_model.ddim_diffusion.timestep_map) != int(ddim_steps):
        vla.action_model.create_ddim(ddim_step=int(ddim_steps))
    model_dtype = next(vla.action_model.net.parameters()).dtype
    cognition = cognition.to(model_dtype)
    base_noise = noise.to(device=cognition.device, dtype=model_dtype)
    img, sample_fn, kwargs = _make_cfg(vla, cognition, base_noise, cfg_scale)
    ddim = vla.action_model.ddim_diffusion
    for i in range(ddim.num_timesteps - 1, -1, -1):
        t = torch.full((img.shape[0],), int(i), device=img.device, dtype=torch.long)
        out = ddim.ddim_sample(sample_fn, img, t, clip_denoised=False, model_kwargs=kwargs, eta=0.0)
        img = out["sample"]
    if cfg_scale > 1.0:
        img, _ = img.chunk(2, dim=0)
    return img


@dataclass
class FullActionScore:
    action: np.ndarray
    visual_features: np.ndarray
    instr_embed: np.ndarray
    v1: np.ndarray
    v2: np.ndarray
    v3mix: np.ndarray
    self_loss: float
    residual_loss: float
    grad_self_sum: float
    grad_residual_sum: float


def full_action_scores(
    vla,
    hook: ProjectorHook,
    image: Image.Image,
    instruction: str,
    expert_norm: np.ndarray,
    expert_valid: np.ndarray,
    *,
    ddim_steps: int,
    cfg_scale: float,
    seed: int,
) -> FullActionScore:
    vla.zero_grad(set_to_none=True)
    hook.keep_mask = None
    cognition = encode_cognition(vla, hook, image, instruction)
    projected = hook.tensor
    assert projected is not None
    model_dtype = next(vla.action_model.net.parameters()).dtype
    generator = torch.Generator(device=cognition.device)
    generator.manual_seed(int(seed))
    noise = torch.randn(
        cognition.shape[0],
        vla.future_action_window_size + 1,
        vla.action_model.in_channels,
        device=cognition.device,
        dtype=model_dtype,
        generator=generator,
    )
    action = ddim_final_action(vla, cognition, noise, ddim_steps=ddim_steps, cfg_scale=cfg_scale)
    expert_t = torch.as_tensor(expert_norm, device=action.device, dtype=action.dtype).unsqueeze(0)
    valid_t = torch.as_tensor(expert_valid, device=action.device, dtype=action.dtype).view(1, -1, 1)
    expert_t = expert_t[:, : action.shape[1], :]
    valid_t = valid_t[:, : action.shape[1], :]
    self_loss = action.square().mean()
    denom = torch.clamp(valid_t.sum() * action.shape[-1], min=1.0)
    residual_loss = (((action - expert_t) ** 2) * valid_t).sum() / denom
    grad_self = torch.autograd.grad(self_loss, projected, retain_graph=True)[0]
    grad_res = torch.autograd.grad(residual_loss, projected, retain_graph=False)[0]
    s1 = grad_self.detach().float().square().sum(dim=-1).squeeze(0).cpu().numpy().astype(np.float32)
    s2 = grad_res.detach().float().square().sum(dim=-1).squeeze(0).cpu().numpy().astype(np.float32)
    valid = np.ones_like(s1, dtype=bool)
    v3 = 0.5 * rank_norm_np(s1, valid) + 0.5 * rank_norm_np(s2, valid)
    return FullActionScore(
        action=action.detach().float().cpu().numpy().astype(np.float32),
        visual_features=projected.detach().float().cpu().numpy().astype(np.float16),
        instr_embed=prompt_text_embedding(vla, instruction).detach().cpu().numpy().astype(np.float16),
        v1=s1,
        v2=s2,
        v3mix=v3.astype(np.float32),
        self_loss=float(self_loss.detach().float().cpu()),
        residual_loss=float(residual_loss.detach().float().cpu()),
        grad_self_sum=float(np.sum(s1)),
        grad_residual_sum=float(np.sum(s2)),
    )


def record_label(meta: dict[str, Any], scores: np.ndarray, valid: np.ndarray, *, version: str, objective: str, objective_value: float, expert_raw, expert_norm, expert_valid) -> dict[str, Any]:
    norms = normalize_scores(scores, valid)
    return {
        **meta,
        "schema_version": f"cogact_final_action_gradient_{version}_v1",
        "label_version": version,
        "label_type": "cogact_final_action_full_ddim_visual_gradient",
        "objective": objective,
        "objective_value": float(objective_value),
        "causal_scores_raw": norms["raw"],
        "causal_scores": norms["raw"],
        "causal_scores_sum_norm": norms["sum_norm"],
        "causal_scores_max_norm": norms["max_norm"],
        "causal_scores_log1p_sum_norm": norms["log1p_sum_norm"],
        "num_vis_tokens": int(scores.size),
        "num_visual_tokens": int(scores.size),
        "gradient_target": objective,
        "hidden_alignment": "cogact_projected_single_view_visual_tokens_before_llm",
        "expert_action_raw": expert_raw,
        "expert_action_norm": expert_norm,
        "expert_action_valid_mask": expert_valid,
        "created_at_unix": time.time(),
    }


def make_label_rows(meta: dict[str, Any], score: FullActionScore, expert_raw, expert_norm, expert_valid) -> dict[str, dict[str, Any]]:
    valid = np.ones(score.v1.shape[0], dtype=bool)
    v1 = record_label(meta, score.v1, valid, version="v1_self_action", objective="final_action_self_energy", objective_value=score.self_loss, expert_raw=expert_raw, expert_norm=expert_norm, expert_valid=expert_valid)
    v2 = record_label(meta, score.v2, valid, version="v2_expert_residual", objective="final_action_expert_residual_l2_mean", objective_value=score.residual_loss, expert_raw=expert_raw, expert_norm=expert_norm, expert_valid=expert_valid)
    norms = normalize_scores(score.v3mix, valid)
    v3 = {
        **meta,
        "schema_version": "cogact_final_action_gradient_v3mix_v1",
        "label_version": "v3mix_ranknorm",
        "label_type": "cogact_rank_normalized_blend_self_action_and_expert_residual",
        "objective": "v3mix_0p5_ranknorm_v1_plus_0p5_ranknorm_v2",
        "objective_value": float(score.self_loss),
        "residual_objective_value": float(score.residual_loss),
        "residual_error": float(score.residual_loss),
        "causal_scores_raw": norms["raw"],
        "causal_scores": norms["raw"],
        "causal_scores_sum_norm": norms["sum_norm"],
        "causal_scores_max_norm": norms["max_norm"],
        "causal_scores_log1p_sum_norm": norms["log1p_sum_norm"],
        "causal_scores_self_raw": score.v1.astype(np.float32),
        "causal_scores_residual_raw": score.v2.astype(np.float32),
        "num_vis_tokens": int(score.v3mix.size),
        "num_visual_tokens": int(score.v3mix.size),
        "gradient_target": "v3mix_ranknorm",
        "hidden_alignment": "cogact_projected_single_view_visual_tokens_before_llm",
        "expert_action_raw": expert_raw,
        "expert_action_norm": expert_norm,
        "expert_action_valid_mask": expert_valid,
        "created_at_unix": time.time(),
    }
    return {"v1": v1, "v2": v2, "v3mix": v3}
