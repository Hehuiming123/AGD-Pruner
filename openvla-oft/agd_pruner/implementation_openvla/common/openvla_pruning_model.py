#!/usr/bin/env python3
"""OpenVLA-OFT adapter for gradient labels and real visual-token deletion.

The pruning point matches OpenVLA-OFT's architecture: visual patch embeddings
after `vision_backbone + projector`, before they are inserted into the LLM
sequence. Proprio tokens are kept and are not counted as visual tokens.
"""

from __future__ import annotations

import sys
import time
import os
from dataclasses import dataclass
from types import SimpleNamespace
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.robot.openvla_utils import (
    get_action_head,
    get_processor,
    get_proprio_projector,
    get_vla,
    normalize_proprio,
    prepare_images_for_vla,
)
from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK, PROPRIO_DIM


DEFAULT_CHECKPOINT = "moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10"
SUITE_CHECKPOINTS = {
    "libero_spatial": "checkpoints/openvla_oft/libero_spatial",
    "libero_object": "checkpoints/openvla_oft/libero_object",
    "libero_goal": "checkpoints/openvla_oft/libero_goal",
    "libero_10": "checkpoints/openvla_oft/libero_10",
}


def checkpoint_for_suite(suite: str, checkpoint: str | None = None) -> str:
    """Use suite-specific OpenVLA-OFT weights unless a checkpoint is explicit."""
    return checkpoint or SUITE_CHECKPOINTS.get(suite, DEFAULT_CHECKPOINT)


@dataclass
class Prepared:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    pixel_values: torch.Tensor
    labels: torch.Tensor
    input_embeddings: torch.Tensor
    all_actions_mask: torch.Tensor
    projected_vision: torch.Tensor
    projected_extra: Optional[torch.Tensor]
    num_prompt_tokens: int
    n_vis: int
    instr_embed: torch.Tensor
    proprio: Optional[np.ndarray]


def torch_dtype(name: str):
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def cuda_synchronize_if_needed(device: torch.device | str | None = None) -> None:
    """Make wall-clock timing meaningful for CUDA's asynchronous execution."""
    if not torch.cuda.is_available():
        return
    try:
        torch.cuda.synchronize(device)
    except Exception:
        torch.cuda.synchronize()


class OpenVLAPruningModel:
    def __init__(
        self,
        pretrained_checkpoint: str = DEFAULT_CHECKPOINT,
        suite: str = "libero_spatial",
        device: str = "cuda",
        dtype: str | torch.dtype = "bf16",
        num_images_in_input: int = 2,
        use_proprio: bool = True,
        center_crop: bool = True,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dtype = torch_dtype(dtype) if isinstance(dtype, str) else dtype
        self.cfg = SimpleNamespace(
            model_family="openvla",
            pretrained_checkpoint=pretrained_checkpoint,
            task_suite_name=suite,
            use_l1_regression=True,
            use_diffusion=False,
            use_film=False,
            num_images_in_input=num_images_in_input,
            use_proprio=use_proprio,
            center_crop=center_crop,
            num_open_loop_steps=NUM_ACTIONS_CHUNK,
            num_diffusion_steps_train=50,
            num_diffusion_steps_inference=50,
            load_in_8bit=False,
            load_in_4bit=False,
            lora_rank=32,
            unnorm_key="",
        )
        self.vla = get_vla(self.cfg)
        # Split LLM across GPUs if multiple devices are visible.  Gradient-label
        # generation can exceed plain checkpoint size because it keeps the
        # action-loss autograd graph.  For isolated single-GPU runs, set
        # OPENVLA_DISABLE_LLM_SHARD=1 and expose only one CUDA device.
        n_dev = torch.cuda.device_count()
        self._device_map = None
        disable_shard = os.environ.get("OPENVLA_DISABLE_LLM_SHARD", "0") == "1"
        if n_dev >= 2 and not disable_shard:
            from accelerate import dispatch_model, infer_auto_device_map
            lm = self.vla.language_model
            shard_max_memory = os.environ.get("OPENVLA_LLM_SHARD_MAX_MEMORY", "7GiB")
            device_map = infer_auto_device_map(
                lm, max_memory={i: shard_max_memory for i in range(n_dev)},
                no_split_module_classes=["LlamaDecoderLayer"],
            )
            self._device_map = device_map
            print(f"[OpenVLAPruningModel] Splitting LLM across {n_dev} GPUs: "
                  f"max_memory={shard_max_memory}, "
                  f"{dict((v, sum(1 for kk in device_map if device_map[kk]==v)) for v in sorted(set(device_map.values())))}")
            self.vla.language_model = dispatch_model(
                lm, device_map, offload_dir=None, offload_buffers=False
            )
        if hasattr(self.vla.language_model, 'gradient_checkpointing_enable'):
            self.vla.language_model.gradient_checkpointing_enable()
        # Keep eval mode for inference; gradient_scores() temporarily switches to train
        self.processor = get_processor(self.cfg)
        self._check_unnorm_key()
        self.action_head = get_action_head(self.cfg, llm_dim=self.vla.llm_dim)
        # If model is split across GPUs, align action_head with the LLM output device
        if self._device_map is not None:
            action_head_device = max(self._device_map.values())
            self.action_head = self.action_head.to(f"cuda:{action_head_device}")
        self.proprio_projector = (
            get_proprio_projector(self.cfg, llm_dim=self.vla.llm_dim, proprio_dim=PROPRIO_DIM)
            if use_proprio
            else None
        )
        # Label generation only needs gradients with respect to the projected
        # visual tokens.  Freezing model weights avoids allocating 7B-scale
        # parameter gradients while still allowing backward to flow to the
        # projected_vision leaf tensor.
        for module in [self.vla, self.action_head, self.proprio_projector]:
            if module is None:
                continue
            for param in module.parameters():
                param.requires_grad_(False)
        self.num_images = int(num_images_in_input)
        self.patch_tokens_per_image = int(self.vla.vision_backbone.get_num_patches())
        self.chunk_len = int(NUM_ACTIONS_CHUNK)
        self.action_dim = int(ACTION_DIM)

    def _check_unnorm_key(self) -> None:
        key = self.cfg.task_suite_name
        if key not in self.vla.norm_stats and f"{key}_no_noops" in self.vla.norm_stats:
            key = f"{key}_no_noops"
        if key not in self.vla.norm_stats:
            raise KeyError(f"Action unnorm key {key} not found in norm_stats: {list(self.vla.norm_stats)}")
        self.cfg.unnorm_key = key

    def zero_grad(self, set_to_none: bool = True):
        self.vla.zero_grad(set_to_none=set_to_none)
        self.action_head.zero_grad(set_to_none=set_to_none)
        if self.proprio_projector is not None:
            self.proprio_projector.zero_grad(set_to_none=set_to_none)

    def prepare(self, images: Sequence[np.ndarray], instruction: str, state: Optional[np.ndarray] = None) -> Prepared:
        all_images = prepare_images_for_vla(list(images), self.cfg)
        primary = all_images[0]
        prompt = f"In: What action should the robot take to {instruction.lower()}?\nOut:"
        inputs = self.processor(prompt, primary).to(self.device, dtype=self.dtype)
        if len(all_images) > 1:
            wrist_inputs = [self.processor(prompt, img).to(self.device, dtype=self.dtype) for img in all_images[1:]]
            inputs["pixel_values"] = torch.cat(
                [inputs["pixel_values"]] + [wi["pixel_values"] for wi in wrist_inputs], dim=1
            )
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        if not torch.all(input_ids[:, -1] == 29871):
            input_ids = torch.cat(
                (input_ids, torch.tensor([[29871]], dtype=input_ids.dtype, device=input_ids.device)), dim=1
            )
            attention_mask = torch.cat(
                (attention_mask, torch.ones((attention_mask.shape[0], 1), dtype=attention_mask.dtype, device=self.device)),
                dim=1,
            )

        labels = input_ids.clone()
        labels[:] = -100
        num_prompt_tokens = input_ids.shape[-1] - 1
        input_ids, attention_mask = self.vla._prepare_input_for_action_prediction(input_ids, attention_mask)
        labels = self.vla._prepare_labels_for_action_prediction(labels, input_ids)
        input_embeddings = self.vla.get_input_embeddings()(input_ids)
        all_actions_mask = self.vla._process_action_masks(labels)
        language_embeddings = input_embeddings[~all_actions_mask].reshape(
            input_embeddings.shape[0], -1, input_embeddings.shape[2]
        )
        projected_vision = self.vla._process_vision_features(inputs["pixel_values"], language_embeddings, False)
        n_vis = int(self.patch_tokens_per_image * self.num_images)
        if projected_vision.shape[1] != n_vis:
            n_vis = int(projected_vision.shape[1])

        proprio_norm = None
        projected_extra = None
        if self.proprio_projector is not None and state is not None:
            state = np.asarray(state, dtype=np.float32).reshape(-1)
            if state.size < PROPRIO_DIM:
                state = np.pad(state, (0, PROPRIO_DIM - state.size))
            state = state[:PROPRIO_DIM]
            proprio_stats = self.vla.norm_stats[self.cfg.unnorm_key]["proprio"]
            proprio_norm = normalize_proprio(state, proprio_stats)
            proprio_t = torch.tensor(proprio_norm, dtype=projected_vision.dtype, device=self.device).reshape(1, -1)
            projected_extra = self.proprio_projector(proprio_t).unsqueeze(1)

        instr_embed = language_embeddings.mean(dim=1).detach()
        return Prepared(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=inputs["pixel_values"],
            labels=labels,
            input_embeddings=input_embeddings,
            all_actions_mask=all_actions_mask,
            projected_vision=projected_vision,
            projected_extra=projected_extra,
            num_prompt_tokens=int(num_prompt_tokens),
            n_vis=n_vis,
            instr_embed=instr_embed,
            proprio=proprio_norm,
        )

    def _forward_from_projected(
        self,
        prep: Prepared,
        projected_vision: torch.Tensor,
        output_attentions: bool = False,
        return_full_hidden: bool = False,
        visual_keep_mask: Optional[torch.Tensor] = None,
    ) -> Dict:
        projected = projected_vision
        if prep.projected_extra is not None:
            projected = torch.cat([projected, prep.projected_extra.to(projected.dtype)], dim=1)
        action_mask = prep.all_actions_mask.unsqueeze(-1)
        input_embeddings = prep.input_embeddings * ~action_mask
        multimodal_embeddings, multimodal_attention_mask = self.vla._build_multimodal_attention(
            input_embeddings, projected, prep.attention_mask
        )
        position_ids = None
        if visual_keep_mask is not None:
            visual_keep_mask = visual_keep_mask.to(device=prep.input_embeddings.device, dtype=torch.bool).reshape(-1)
            full_projected_len = int(prep.projected_vision.shape[1])
            if prep.projected_extra is not None:
                extra_keep = torch.ones(
                    int(prep.projected_extra.shape[1]),
                    dtype=torch.bool,
                    device=visual_keep_mask.device,
                )
                full_projected_len += int(prep.projected_extra.shape[1])
                projected_keep = torch.cat([visual_keep_mask, extra_keep], dim=0)
            else:
                projected_keep = visual_keep_mask
            full_len = 1 + full_projected_len + int(prep.input_embeddings.shape[1] - 1)
            keep_seq = torch.ones(full_len, dtype=torch.bool, device=visual_keep_mask.device)
            keep_seq[1 : 1 + full_projected_len] = projected_keep
            position_ids = torch.arange(full_len, device=visual_keep_mask.device, dtype=torch.long)[keep_seq].unsqueeze(0)
        # OpenVLA-OFT's action head is trained on language_model_output.hidden_states[-1],
        # i.e. the final post-norm hidden state.  Capture the same tensor with a hook
        # instead of output_hidden_states=True, because the latter can break accelerate
        # model dispatch across 24GB GPUs.
        last_hidden = {}

        def _hook(module, args, output):
            last_hidden["value"] = output

        hook_handle = self.vla.language_model.model.norm.register_forward_hook(_hook)
        try:
            out = self.vla.language_model(
                input_ids=None,
                attention_mask=multimodal_attention_mask,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=multimodal_embeddings,
                labels=None,
                use_cache=None,
                output_attentions=output_attentions,
                output_hidden_states=False,
                return_dict=True,
            )
        finally:
            hook_handle.remove()
        n_projected = int(projected.shape[1])
        action_start = n_projected + prep.num_prompt_tokens
        action_end = action_start + ACTION_DIM * NUM_ACTIONS_CHUNK
        action_hidden = last_hidden["value"][:, action_start:action_end, :]
        normalized = self.action_head.predict_action(action_hidden).reshape(1, NUM_ACTIONS_CHUNK, ACTION_DIM)
        result = {
            "normalized_action": normalized,
            "action_hidden": action_hidden,
            "attentions": out.attentions,
            "n_projected": n_projected,
            "action_start": action_start,
            "action_end": action_end,
        }
        if return_full_hidden:
            result["full_last_hidden"] = last_hidden["value"]
        return result

    @torch.no_grad()
    def predict_full(self, images: Sequence[np.ndarray], instruction: str, state: Optional[np.ndarray] = None) -> Dict:
        prep = self.prepare(images, instruction, state)
        cuda_synchronize_if_needed(self.device)
        t0 = time.perf_counter()
        out = self._forward_from_projected(prep, prep.projected_vision, output_attentions=False)
        norm = out["normalized_action"].detach().float().cpu().numpy()[0]
        cuda_synchronize_if_needed(self.device)
        elapsed = time.perf_counter() - t0
        return {"normalized_action": norm, "elapsed_s": elapsed, "prep": prep}

    def gradient_scores(
        self,
        images: Sequence[np.ndarray],
        instruction: str,
        state: Optional[np.ndarray],
        objective: str = "self_l2_sum",
        expert_action_norm: Optional[np.ndarray] = None,
        expert_valid_mask: Optional[np.ndarray] = None,
        compute_attention: bool = True,
    ) -> Dict:
        import gc

        prep = None
        projected = None
        out = None
        action = None
        loss = None
        scores = None
        act_np = None
        obj_val = None
        self.zero_grad(set_to_none=True)
        prep = self.prepare(images, instruction, state)
        projected = prep.projected_vision.detach().clone().requires_grad_(True)
        # Must be in train mode for gradient_checkpointing to activate on 7B LLaMA
        was_training = self.vla.language_model.training
        self.vla.language_model.train()
        try:
            with torch.enable_grad():
                out = self._forward_from_projected(prep, projected, output_attentions=False)
                action = out["normalized_action"].float()
                if objective.startswith("expert_residual"):
                    if expert_action_norm is None:
                        raise ValueError("expert_action_norm is required for expert_residual objectives")
                    target = torch.tensor(expert_action_norm, dtype=action.dtype, device=action.device).reshape_as(action)
                    diff = action - target
                    if expert_valid_mask is not None:
                        valid = torch.tensor(expert_valid_mask, dtype=action.dtype, device=action.device).reshape(1, -1, 1)
                        diff = diff * valid
                    loss = diff.pow(2).mean() if objective.endswith("_mean") else diff.pow(2).sum()
                else:
                    loss = action.pow(2).mean() if objective.endswith("_mean") else action.pow(2).sum()
            gc.collect()
            torch.cuda.empty_cache()
            loss.backward()
            scores = projected.grad.detach().float().pow(2).sum(dim=-1)[0, : prep.n_vis]
            obj_val = float(loss.detach().cpu())
            act_np = action.detach().cpu().numpy()[0].astype(np.float32)
            self.zero_grad(set_to_none=True)
        finally:
            if not was_training:
                self.vla.language_model.eval()
            # OOM during backward can otherwise leave a partially-built graph
            # referenced by local variables until Python unwinds much later.
            # This function is called tens of thousands of times during label
            # generation, so aggressive cleanup is important for 24GB GPUs.
            self.zero_grad(set_to_none=True)
            try:
                del out
            except Exception:
                pass
            try:
                del action
            except Exception:
                pass
            try:
                del loss
            except Exception:
                pass
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        # Phase 2: attention scores + VL-semantic prior computed WITHOUT grad
        attn_scores = {}
        if compute_attention:
            try:
                with torch.no_grad():
                    attn_out = self._forward_from_projected(
                        prep, prep.projected_vision, output_attentions=True, return_full_hidden=True)
                    attn_scores = self.attention_scores(attn_out["attentions"], prep, attn_out["n_projected"], attn_out["action_start"])
                    # VL-Semantic prior from hidden states (cosine similarity, AGD-Pruner method)
                    if "full_last_hidden" in attn_out:
                        vl_prior = self.vl_semantic_prior(
                            attn_out["full_last_hidden"], attn_out["n_projected"], attn_out["action_start"])
                        attn_scores["vl_semantic_attention_scores"] = vl_prior.astype(np.float32)
            except (torch.cuda.OutOfMemoryError, RuntimeError):
                z = np.zeros((prep.n_vis,), dtype=np.float32)
                attn_scores = {"action_attention_scores": z, "text_attention_scores": z, "vl_semantic_attention_scores": z}
        else:
            z = np.zeros((prep.n_vis,), dtype=np.float32)
            attn_scores = {"action_attention_scores": z, "text_attention_scores": z, "vl_semantic_attention_scores": z}
        return {
            "causal_scores": scores.cpu().numpy().astype(np.float32),
            "normalized_action": act_np,
            "objective_value": obj_val,
            "num_vis_tokens": int(prep.n_vis),
            "gate_token_features": prep.projected_vision[0, : prep.n_vis].detach().float().cpu(),
            "instr_embed": prep.instr_embed.detach().float().cpu().numpy()[0].astype(np.float32),
            "gate_instr_embed": prep.instr_embed[0].detach().float().cpu(),
            "gate_state": torch.tensor(
                prep.proprio if prep.proprio is not None else np.asarray(state if state is not None else np.zeros(8), dtype=np.float32),
                dtype=torch.float32,
            )[:8],
            **attn_scores,
        }

    def attention_scores(self, attentions, prep: Prepared, n_projected: int, action_start: int) -> Dict:
        if attentions is None:
            z = np.zeros((prep.n_vis,), dtype=np.float32)
            return {"action_attention_scores": z, "text_attention_scores": z, "vl_semantic_attention_scores": z}
        attn = attentions[-1].detach().float()[0].mean(dim=0)
        vis_idx = torch.arange(1, 1 + prep.n_vis, device=attn.device)
        action_idx = torch.arange(action_start, action_start + ACTION_DIM * NUM_ACTIONS_CHUNK, device=attn.device)
        text_start = n_projected + 1
        text_end = max(text_start, action_start)
        text_idx = torch.arange(text_start, text_end, device=attn.device)
        action_scores = attn[action_idx][:, vis_idx].mean(dim=0)
        text_scores = attn[text_idx][:, vis_idx].mean(dim=0) if text_idx.numel() else action_scores * 0
        # VL-Semantic: instruction-only positions (after visual tokens, before action suffix)
        instr_start = n_projected
        instr_end = max(instr_start + 1, action_start - ACTION_DIM * NUM_ACTIONS_CHUNK)
        instr_idx = torch.arange(instr_start, min(instr_end, action_start), device=attn.device)
        instr_scores = attn[instr_idx][:, vis_idx].mean(dim=0) if instr_idx.numel() > 0 else text_scores
        return {
            "action_attention_scores": action_scores.cpu().numpy().astype(np.float32),
            "text_attention_scores": text_scores.cpu().numpy().astype(np.float32),
            "vl_semantic_attention_scores": instr_scores.cpu().numpy().astype(np.float32),
        }

    def vl_semantic_prior(self, last_hidden: torch.Tensor, n_projected: int, action_start: int) -> np.ndarray:
        """Cosine-similarity semantic prior between visual and instruction hidden states (AGD-Pruner eq)."""
        import torch.nn.functional as F
        hidden = last_hidden[0].float()
        vis_pos = torch.arange(1, 1 + n_projected - 1, device=hidden.device)  # visual tokens (skip position 0)
        lang_pos = torch.arange(n_projected, action_start, device=hidden.device)  # instruction tokens
        if len(vis_pos) == 0 or len(lang_pos) == 0:
            return np.ones((n_projected - 1,), dtype=np.float32)
        vis = F.normalize(hidden[vis_pos], dim=-1)
        lang = F.normalize(hidden[lang_pos], dim=-1)
        sim = vis @ lang.T
        mean_affinity = torch.softmax(sim, dim=0).mean(dim=1)
        max_affinity = sim.max(dim=1).values
        max_affinity = (max_affinity - max_affinity.min()) / (max_affinity.max() - max_affinity.min() + 1e-6)
        scores = 0.5 * mean_affinity + 0.5 * max_affinity
        return scores.detach().cpu().numpy().astype(np.float32)

    def _official_vlapruner_redundancy_minimization(
        self,
        visual_feature_vectors: torch.Tensor,
        num_keep: int,
    ) -> torch.Tensor:
        """Exact greedy diversity routine from the official VLA-Pruner OpenVLA-OFT branch."""
        if num_keep <= 0:
            return torch.empty(0, dtype=torch.long, device=visual_feature_vectors.device)
        num_keep = min(int(num_keep), int(visual_feature_vectors.shape[0]))
        norm_matrix = visual_feature_vectors.float()
        norm_matrix = norm_matrix / norm_matrix.norm(dim=1, keepdim=True).clamp_min(1e-6)
        cosine_matrix = 1.0 - torch.mm(norm_matrix, norm_matrix.t())

        selected = torch.empty(num_keep, dtype=torch.long, device=visual_feature_vectors.device)
        for i in range(num_keep):
            if i == 0:
                distances = cosine_matrix
            else:
                chosen = torch.index_select(
                    selected,
                    0,
                    torch.arange(0, i, device=cosine_matrix.device),
                )
                distances = torch.index_select(cosine_matrix, 0, chosen)
            if i == 0:
                scores = torch.topk(distances, 2, dim=0, largest=False).values[1, :]
            else:
                scores = torch.min(distances, dim=0).values
            selected[i] = torch.argmax(scores)
        return selected

    def _official_vlapruner_action_scores(
        self,
        attentions,
        prep: Prepared,
        n_projected: int,
        action_start: int,
        action_end: int,
        *,
        layer_id: int = 15,
        action_horizon: int = 0,
    ) -> np.ndarray:
        """Action-token attention over full visual tokens, used for official temporal guidance."""
        if attentions is None:
            return np.zeros((prep.n_vis,), dtype=np.float32)
        layer_id = max(0, min(int(layer_id), len(attentions) - 1))
        attn = attentions[layer_id].detach().float().mean(dim=1)[0]
        if action_horizon > 0:
            action_end = min(action_end, action_start + int(action_horizon) * ACTION_DIM)
        visual_start = 1
        visual_end = visual_start + int(prep.n_vis)
        action_start = max(0, min(int(action_start), int(attn.shape[0])))
        action_end = max(action_start, min(int(action_end), int(attn.shape[0])))
        if action_end <= action_start:
            return np.zeros((prep.n_vis,), dtype=np.float32)
        scores = attn[action_start:action_end, visual_start:visual_end].mean(dim=0)
        out = torch.zeros((prep.n_vis,), dtype=torch.float32, device=scores.device)
        out[: min(prep.n_vis, scores.numel())] = scores[: prep.n_vis]
        return out.detach().cpu().numpy().astype(np.float32)

    def _official_vlapruner_mask_from_attention(
        self,
        prep: Prepared,
        projected_vision: torch.Tensor,
        attentions,
        n_projected: int,
        action_start: int,
        action_end: int,
        *,
        prune_ratio: float,
        fastv_k: int = 3,
        semantic_weight: float = 0.5,
        action_weight: float = 0.5,
        action_horizon: int = 0,
        historical_action_scores: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict]:
        """Official VLA-Pruner OpenVLA-OFT selection rule, adapted to return a pre-LLM mask.

        The official branch prunes after LLaMA layer ``fastv_k``.  We reuse the
        same attention scorer, per-image span budget, semantic/action union and
        greedy redundancy minimization, then apply the selected mask before the
        LLM so it can run inside our common server-client evaluation harness.
        """
        if attentions is None:
            return np.ones(prep.n_vis, dtype=bool), {"mode": "official_vla_pruner_no_attn"}
        fastv_k = max(0, min(int(fastv_k), len(attentions) - 1))
        attn = attentions[fastv_k].detach().float().mean(dim=1)[0]
        seq_len = int(attn.shape[0])
        keep_ratio = max(0.0, min(1.0, 1.0 - float(prune_ratio)))
        visual_start = 1
        patches = int(self.patch_tokens_per_image)
        num_images = max(1, int(self.num_images))
        mask = np.zeros(prep.n_vis, dtype=bool)
        span_keeps = []
        mode = "semantic_action"

        action_start = max(0, min(int(action_start), seq_len))
        action_end = max(action_start, min(int(action_end), seq_len))
        if int(action_horizon) > 0:
            action_end = min(action_end, action_start + int(action_horizon) * ACTION_DIM)

        hist_t = None
        if historical_action_scores is not None:
            hist = np.asarray(historical_action_scores, dtype=np.float32).reshape(-1)
            if hist.size >= prep.n_vis:
                hist_t = torch.as_tensor(hist[: prep.n_vis], device=attn.device, dtype=attn.dtype)

        for image_idx in range(num_images):
            rel_start = image_idx * patches
            rel_end = min(rel_start + patches, prep.n_vis)
            if rel_end <= rel_start:
                continue
            span_start = visual_start + rel_start
            span_end = visual_start + rel_end
            span_len = int(rel_end - rel_start)
            span_keep = max(0, min(span_len, int(round(span_len * keep_ratio))))
            span_keeps.append(span_keep)
            if span_keep <= 0:
                continue
            if span_keep >= span_len:
                mask[rel_start:rel_end] = True
                continue

            prefill_end = action_start
            if prefill_end > 0:
                prefill_scores = attn[0:prefill_end, span_start:span_end].mean(dim=0)
            else:
                prefill_scores = torch.zeros(span_len, dtype=attn.dtype, device=attn.device)

            if hist_t is not None:
                action_scores = hist_t[rel_start:rel_end].to(device=attn.device, dtype=attn.dtype)
            elif action_end > action_start:
                action_scores = attn[action_start:action_end, span_start:span_end].mean(dim=0)
            else:
                action_scores = torch.zeros(span_len, dtype=attn.dtype, device=attn.device)

            total_weight = max(float(semantic_weight) + float(action_weight), 1e-8)
            if float(semantic_weight) <= 0:
                candidate_indices = action_scores.topk(span_keep).indices
                mode = "action"
            elif float(action_weight) <= 0:
                candidate_indices = prefill_scores.topk(span_keep).indices
                mode = "semantic"
            else:
                prefill_topk = prefill_scores.topk(span_keep).indices
                action_topk = action_scores.topk(span_keep).indices
                candidate_indices = torch.unique(torch.cat([prefill_topk, action_topk])).sort().values
                # Keep the official union + redundancy-minimization rule.  The
                # weighted fused score is only logged for diagnostics; official
                # add-oft does not rank the union by weighted score.
                _ = (float(semantic_weight) * prefill_scores + float(action_weight) * action_scores) / total_weight

            if candidate_indices.numel() > span_keep:
                visual_features = projected_vision[0, rel_start:rel_end]
                selected_features = visual_features.index_select(0, candidate_indices)
                final_local = self._official_vlapruner_redundancy_minimization(selected_features, span_keep)
                candidate_indices = candidate_indices.index_select(0, final_local).sort().values

            chosen = candidate_indices.detach().long().cpu().numpy()
            mask[rel_start + chosen] = True

        return mask, {
            "mode": f"official_vla_pruner_{mode}",
            "fastv_k": int(fastv_k),
            "history_layer": int(min(max(0, 15), max(0, len(attentions) - 1))),
            "span_keeps": span_keeps,
            "kept_tokens": int(mask.sum()),
            "target_keep_tokens": int(round(prep.n_vis * keep_ratio)),
            "used_historical_action": bool(hist_t is not None),
            "semantic_weight": float(semantic_weight),
            "action_weight": float(action_weight),
        }

    @torch.no_grad()
    def run_official_vla_pruner(
        self,
        prep: Prepared,
        prune_ratio: float,
        *,
        historical_action_scores: Optional[np.ndarray] = None,
        fastv_k: int = 3,
        history_layer: int = 15,
        semantic_weight: float = 0.5,
        action_weight: float = 0.5,
        action_horizon: int = 0,
        temporal_ready: bool = True,
    ) -> Tuple[np.ndarray, float, int, Dict, np.ndarray]:
        """Run official VLA-Pruner selection inside our evaluation harness."""
        cuda_synchronize_if_needed(self.device)
        t0 = time.perf_counter()
        full_out = self._forward_from_projected(prep, prep.projected_vision, output_attentions=True)
        current_action_scores = self._official_vlapruner_action_scores(
            full_out["attentions"],
            prep,
            full_out["n_projected"],
            full_out["action_start"],
            full_out["action_end"],
            layer_id=int(history_layer),
            action_horizon=int(action_horizon),
        )
        if not temporal_ready:
            action = full_out["normalized_action"].detach().float().cpu().numpy()[0]
            cuda_synchronize_if_needed(self.device)
            return (
                action,
                time.perf_counter() - t0,
                int(prep.n_vis),
                {
                    "mode": "official_vla_pruner_warmup_full",
                    "kept_tokens": int(prep.n_vis),
                    "target_keep_tokens": int(prep.n_vis),
                    "used_historical_action": False,
                },
                current_action_scores,
            )

        mask, info = self._official_vlapruner_mask_from_attention(
            prep,
            prep.projected_vision,
            full_out["attentions"],
            full_out["n_projected"],
            full_out["action_start"],
            full_out["action_end"],
            prune_ratio=float(prune_ratio),
            fastv_k=int(fastv_k),
            semantic_weight=float(semantic_weight),
            action_weight=float(action_weight),
            action_horizon=int(action_horizon),
            historical_action_scores=historical_action_scores,
        )
        pruned = prep.projected_vision[:, torch.as_tensor(mask, device=self.device, dtype=torch.bool), :]
        pruned_out = self._forward_from_projected(prep, pruned, output_attentions=False, visual_keep_mask=torch.as_tensor(mask, device=self.device, dtype=torch.bool))
        action = pruned_out["normalized_action"].detach().float().cpu().numpy()[0]
        cuda_synchronize_if_needed(self.device)
        return action, time.perf_counter() - t0, int(mask.sum()), info, current_action_scores

    @torch.no_grad()
    def run_pruned(self, prep: Prepared, keep_mask: np.ndarray) -> Tuple[np.ndarray, float, int]:
        mask = torch.tensor(keep_mask, dtype=torch.bool, device=self.device).reshape(-1)
        cuda_synchronize_if_needed(self.device)
        t0 = time.perf_counter()
        pruned = prep.projected_vision[:, mask, :]
        out = self._forward_from_projected(prep, pruned, output_attentions=False, visual_keep_mask=mask)
        action = out["normalized_action"].detach().float().cpu().numpy()[0]
        cuda_synchronize_if_needed(self.device)
        elapsed = time.perf_counter() - t0
        return action, elapsed, int(mask.sum().item())

    @torch.no_grad()
    def run_pruned_with_hidden(self, prep: Prepared, keep_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, int]:
        mask = torch.tensor(keep_mask, dtype=torch.bool, device=self.device).reshape(-1)
        cuda_synchronize_if_needed(self.device)
        t0 = time.perf_counter()
        pruned = prep.projected_vision[:, mask, :]
        out = self._forward_from_projected(prep, pruned, output_attentions=False, visual_keep_mask=mask)
        action = out["normalized_action"].detach().float().cpu().numpy()[0]
        hidden = out["action_hidden"].detach().float().cpu().numpy()[0]
        cuda_synchronize_if_needed(self.device)
        elapsed = time.perf_counter() - t0
        return action, hidden, elapsed, int(mask.sum().item())

    def unnormalize(self, normalized_action: np.ndarray) -> np.ndarray:
        return self.vla._unnormalize_actions(np.asarray(normalized_action, dtype=np.float32), self.cfg.unnorm_key)
