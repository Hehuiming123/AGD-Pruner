#!/usr/bin/env python3
"""Small HTTP server for OpenVLA-OFT full/Gate/online-oracle pruning."""

from __future__ import annotations

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.gate import load_checkpoint, make_gate_metadata
from causal_pruning.common.fastv import fastv_attention_scores
from causal_pruning.common.anchors import (
    AnchorState,
    causal_anchor_boosted_scores,
    causal_anchor_mask,
    geometric_anchor_scores,
    motion_anchor_scores,
    semantic_anchor_scores,
)
from causal_pruning.common.complementary_selector import (
    ComplementarySelectorConfig,
    ComplementarySelectorState,
    complementary_select_mask,
)
from causal_pruning.common.conditional_safeguards import (
    ConditionalSafeguardConfig,
    conditional_safeguard_mask,
)
from causal_pruning.common.guarded_selector import (
    GuardedSelectorConfig,
    guarded_select_mask,
)
from causal_pruning.common.vla_iap_selector import (
    VLAIAPConfig,
    VLAIAPState,
    vla_iap_select_mask,
)
from causal_pruning.common.training_free_selectors import (
    SpecPruneConfig,
    SpecPruneState,
    VLAADPConfig,
    VLAADPState,
    VLACacheConfig,
    VLACacheState,
    VLAPrunerConfig,
    VLAPrunerState,
    specprune_select_mask,
    vla_adp_select_mask,
    vla_cache_prune_select_mask,
    vla_pruner_select_mask,
)
from causal_pruning.common.risk import EvidenceRiskConfig, load_risk_head, risk_feature_dict, risk_feature_vector
from causal_pruning.common.safeguard import load_safeguard_head
from causal_pruning.common.masks import (
    TemporalMaskState,
    causal_mass_adaptive_mask,
    global_topk_mask,
    local_mean_scores,
    per_view_adaptive_mask,
    random_mask,
    spatial_coherent_mask,
    temporal_only_mask,
    temporal_spatial_mask,
    topk_mask,
    view_adaptive_mask,
)
from causal_pruning.common.openvla_pruning_model import (
    checkpoint_for_suite,
    cuda_synchronize_if_needed,
    OpenVLAPruningModel,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pretrained_checkpoint", default=None)
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument(
        "--method",
        choices=[
            "full",
            "gradient",
            "action_attention",
            "text_attention",
            "vl_semantic_attention",
            "random",
            "gate",
            "vla_iap",
            "vla_pruner",
            "vla_cache_prune",
            "vla_adp",
            "specprune_vla",
            "fastv",
        ],
        default="full",
    )
    p.add_argument("--prune_rate", type=float, default=0.5)
    p.add_argument("--gate_checkpoint", default=None)
    p.add_argument(
        "--selection_policy",
        choices=[
            "topk",
            "global_topk",
            "view_adaptive",
            "per_view_adaptive",
            "causal_mass_adaptive",
            "spatial_v11",
            "temporal_only",
            "temporal_v12",
            "switch",
            "complementary",
            "conditional",
            "guarded",
            "vla_iap",
            "official_vla_pruner",
            "vla_pruner",
            "vla_cache_prune",
            "vla_adp",
            "specprune_vla",
            "fastv",
        ],
        default="topk",
    )
    p.add_argument("--enable_spatial", action="store_true")
    p.add_argument("--enable_temporal", action="store_true")
    p.add_argument("--enable_semantic_anchor", action="store_true")
    p.add_argument("--enable_motion_anchor", action="store_true")
    p.add_argument("--enable_geometric_anchor", action="store_true")
    p.add_argument("--spatial_alpha", type=float, default=0.8)
    p.add_argument("--local_window", type=int, default=3)
    p.add_argument("--seed_ratio", type=float, default=0.7)
    p.add_argument("--ema_beta", type=float, default=0.7)
    p.add_argument("--persist_ratio", type=float, default=0.1)
    p.add_argument("--semantic_anchor_ratio", type=float, default=0.0)
    p.add_argument("--motion_anchor_ratio", type=float, default=0.0)
    p.add_argument("--geometric_anchor_ratio", type=float, default=0.0)
    p.add_argument("--semantic_iou_threshold", type=float, default=-1.0)
    p.add_argument("--causal_seed_ratio", type=float, default=-1.0)
    p.add_argument("--view_min_budget_share", type=float, default=0.35)
    p.add_argument("--view_max_budget_share", type=float, default=0.65)
    p.add_argument("--causal_mass_tau", type=float, default=0.90)
    p.add_argument("--causal_mass_mode", choices=["bucket", "continuous"], default="bucket")
    p.add_argument("--causal_mass_buckets", type=str, default="0.05,0.10,0.15,0.20")
    p.add_argument("--causal_mass_score_mode", choices=["shift", "softmax", "relu"], default="shift")
    p.add_argument("--causal_mass_temperature", type=float, default=1.0)
    p.add_argument("--enable_redundancy", action="store_true")
    p.add_argument("--enable_view_complement", action="store_true")
    p.add_argument("--enable_causal_memory", action="store_true")
    p.add_argument("--candidate_ratio", type=float, default=2.0)
    p.add_argument("--redundancy_mode", default="greedy", choices=["greedy", "density", "spatial_nms", "spatial_stratified", "gridmax"])
    p.add_argument("--lambda_redundancy", type=float, default=0.10)
    p.add_argument("--density_top_r", type=int, default=8)
    p.add_argument("--spatial_sigma", type=float, default=0.10)
    p.add_argument("--lambda_view", type=float, default=0.05)
    p.add_argument("--lambda_memory", type=float, default=0.10)
    p.add_argument("--memory_decay", type=float, default=0.80)
    p.add_argument("--memory_neighbor_radius", type=float, default=0.08)
    p.add_argument("--min_tokens_per_view", type=int, default=-1)
    p.add_argument("--min_view_budget_share", type=float, default=0.20)
    p.add_argument("--conditional_spatial_threshold", type=float, default=0.35)
    p.add_argument("--conditional_view_low", type=float, default=0.25)
    p.add_argument("--conditional_view_high", type=float, default=0.75)
    p.add_argument("--conditional_min_prune_for_safeguard", type=float, default=0.50)
    p.add_argument("--conditional_min_prune_for_semantic", type=float, default=0.90)
    p.add_argument("--guarded_feature_similarity_threshold", type=float, default=0.35)
    p.add_argument("--guarded_temporal_iou_threshold", type=float, default=0.55)
    p.add_argument(
        "--guarded_base_budget_policy",
        choices=["per_camera", "view_adaptive", "per_view_adaptive"],
        default="per_camera",
        help=(
            "Base budget before guarded repairs. per_camera is fixed per-view; "
            "view_adaptive uses raw sensitivity mass; per_view_adaptive ranks each "
            "view first and only then makes bounded cross-view budget shifts."
        ),
    )
    p.add_argument(
        "--risk_mode",
        choices=["prune_rate", "evidence", "evidence_soft", "evidence_continuous", "learned"],
        default="prune_rate",
    )
    p.add_argument("--risk_head_checkpoint", default=None)
    p.add_argument("--safeguard_head_checkpoint", default=None)
    p.add_argument("--enable_learned_safeguard", action="store_true")
    p.add_argument("--safeguard_min_wrist_share", type=float, default=0.40)
    p.add_argument("--safeguard_max_wrist_share", type=float, default=0.60)
    p.add_argument("--safeguard_max_repair_ratio", type=float, default=0.18)
    p.add_argument("--risk_active_threshold", type=float, default=0.50)
    p.add_argument("--risk_score_margin_threshold", type=float, default=0.08)
    p.add_argument("--risk_weight_concentration", type=float, default=1.0)
    p.add_argument("--risk_weight_view", type=float, default=1.0)
    p.add_argument("--risk_weight_semantic", type=float, default=1.0)
    p.add_argument("--risk_weight_uncertainty", type=float, default=0.5)
    p.add_argument("--risk_weight_similarity", type=float, default=0.5)
    p.add_argument("--risk_bias", type=float, default=-0.8)
    p.add_argument("--risk_temperature", type=float, default=4.0)
    p.add_argument("--risk_scale_by_prune", action="store_true")
    p.add_argument("--risk_prune_reference", type=float, default=0.70)
    p.add_argument("--risk_prune_power", type=float, default=2.0)
    p.add_argument("--risk_module_active_threshold", type=float, default=0.20)
    p.add_argument("--guarded_tail_repair", action="store_true")
    p.add_argument("--tail_seed_ratio_low", type=float, default=0.95)
    p.add_argument("--tail_seed_ratio_high", type=float, default=0.70)
    p.add_argument("--tail_max_replace_low", type=float, default=0.02)
    p.add_argument("--tail_max_replace_high", type=float, default=0.15)
    p.add_argument("--hybrid_tail_repair", action="store_true")
    p.add_argument("--hybrid_tail_seed_ratio_low", type=float, default=0.98)
    p.add_argument("--hybrid_tail_seed_ratio_high", type=float, default=0.82)
    p.add_argument("--hybrid_tail_max_replace_low", type=float, default=0.01)
    p.add_argument("--hybrid_tail_max_replace_high", type=float, default=0.10)
    p.add_argument("--enable_structure_repair", action="store_true")
    p.add_argument("--structure_min_prune_rate", type=float, default=0.85)
    p.add_argument("--structure_seed_ratio_low", type=float, default=0.92)
    p.add_argument("--structure_seed_ratio_high", type=float, default=0.74)
    p.add_argument("--structure_max_replace_low", type=float, default=0.04)
    p.add_argument("--structure_max_replace_high", type=float, default=0.18)
    p.add_argument("--structure_neighbor_radius", type=int, default=1)
    p.add_argument("--structure_seed_top_ratio", type=float, default=0.45)
    p.add_argument("--structure_context_weight", type=float, default=0.55)
    p.add_argument("--structure_score_weight", type=float, default=0.45)
    p.add_argument("--enable_phase_confidence_repair", action="store_true")
    p.add_argument("--phase_min_prune_rate", type=float, default=0.85)
    p.add_argument("--phase_conf_low_threshold", type=float, default=0.42)
    p.add_argument("--phase_conf_high_threshold", type=float, default=0.62)
    p.add_argument("--phase_diversity_grid", type=int, default=4)
    p.add_argument("--phase_candidate_pool_ratio", type=float, default=3.0)
    p.add_argument("--phase_diversity_replace_low", type=float, default=0.04)
    p.add_argument("--phase_diversity_replace_high", type=float, default=0.18)
    p.add_argument("--phase_wrist_cam_id", type=int, default=-1)
    p.add_argument("--phase_wrist_min_approach", type=float, default=0.40)
    p.add_argument("--phase_wrist_min_grasp", type=float, default=0.55)
    p.add_argument("--phase_wrist_min_transport", type=float, default=0.48)
    p.add_argument("--phase_wrist_min_place", type=float, default=0.46)
    p.add_argument("--phase_wrist_max", type=float, default=0.68)
    p.add_argument("--phase_progress_denominator", type=float, default=55.0)
    p.add_argument("--phase_gripper_delta_threshold", type=float, default=0.025)
    p.add_argument("--phase_eef_speed_threshold", type=float, default=0.015)
    p.add_argument(
        "--phase_enable_instruction_profile",
        action="store_true",
        help="Diagnostic only: use task text to adjust phase repair. Disabled by default for a fixed policy.",
    )
    p.add_argument("--iap_semantic_top_ratio", type=float, default=0.35)
    p.add_argument("--iap_motion_top_ratio", type=float, default=0.35)
    p.add_argument("--iap_geometric_top_ratio", type=float, default=0.20)
    p.add_argument("--iap_iou_threshold", type=float, default=0.20)
    p.add_argument("--iap_motion_decay", type=float, default=0.80)
    p.add_argument("--iap_min_view_share", type=float, default=0.15)
    p.add_argument("--iap_max_view_share", type=float, default=0.85)
    p.add_argument("--tf_temporal_gamma", type=float, default=0.80)
    p.add_argument("--tf_semantic_weight", type=float, default=0.55)
    p.add_argument("--tf_action_weight", type=float, default=0.45)
    p.add_argument("--tf_fastv_k", type=int, default=3)
    p.add_argument("--tf_vla_pruner_layer", type=int, default=15)
    p.add_argument("--tf_av_hist_w", type=int, default=3)
    p.add_argument("--tf_lambda_redundancy", type=float, default=0.05)
    p.add_argument("--tf_candidate_ratio", type=float, default=2.0)
    p.add_argument("--tf_static_similarity_threshold", type=float, default=0.85)
    p.add_argument("--tf_task_top_ratio", type=float, default=0.30)
    p.add_argument("--tf_dynamic_weight", type=float, default=0.35)
    p.add_argument("--tf_global_gamma", type=float, default=0.85)
    p.add_argument("--tf_global_weight", type=float, default=0.45)
    p.add_argument("--tf_local_weight", type=float, default=0.40)
    p.add_argument("--tf_geometry_weight", type=float, default=0.05)
    p.add_argument("--tf_speed_threshold", type=float, default=0.03)
    p.add_argument("--tf_speed_scale", type=float, default=20.0)
    p.add_argument("--tf_min_view_share", type=float, default=0.0)
    p.add_argument("--tf_max_view_share", type=float, default=1.0)
    p.add_argument("--port", type=int, default=18080)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bf16")
    return p.parse_args()


class Policy:
    def __init__(self, args):
        self.args = args
        ckpt = checkpoint_for_suite(args.suite, args.pretrained_checkpoint)
        self.model = OpenVLAPruningModel(ckpt, suite=args.suite, device=args.device, dtype=args.dtype)
        self.gate = None
        if args.gate_checkpoint:
            self.gate, _ = load_checkpoint(args.gate_checkpoint, device=args.device)
        self.risk_head = None
        if args.risk_head_checkpoint:
            self.risk_head, _ = load_risk_head(args.risk_head_checkpoint, device=args.device)
        self.safeguard_head = None
        if args.safeguard_head_checkpoint:
            self.safeguard_head, _ = load_safeguard_head(args.safeguard_head_checkpoint, device=args.device)
        self.rng = np.random.default_rng(0)
        self.temporal_states: dict[str, TemporalMaskState] = {}
        self.complementary_states: dict[str, ComplementarySelectorState] = {}
        self.anchor_states: dict[str, AnchorState] = {}
        self.iap_states: dict[str, VLAIAPState] = {}
        self.vla_pruner_states: dict[str, VLAPrunerState] = {}
        self.vla_cache_states: dict[str, VLACacheState] = {}
        self.vla_adp_states: dict[str, VLAADPState] = {}
        self.specprune_states: dict[str, SpecPruneState] = {}
        self.phase_states: dict[str, dict] = {}

    def _temporal_state(self, payload):
        stream_id = str(payload.get("stream_id") or payload.get("episode_uid") or "default")
        if stream_id not in self.temporal_states:
            self.temporal_states[stream_id] = TemporalMaskState()
        return self.temporal_states[stream_id], stream_id

    def _anchor_state(self, stream_id: str):
        if stream_id not in self.anchor_states:
            self.anchor_states[stream_id] = AnchorState()
        return self.anchor_states[stream_id]

    def _complementary_state(self, stream_id: str):
        if stream_id not in self.complementary_states:
            self.complementary_states[stream_id] = ComplementarySelectorState()
        return self.complementary_states[stream_id]

    def _apply_learned_safeguard(
        self,
        guard_cfg: GuardedSelectorConfig,
        *,
        scores: np.ndarray,
        base_mask: np.ndarray,
        cam_ids: np.ndarray,
        positions: torch.Tensor,
        prep,
        keep: float,
        semantic_scores: np.ndarray | None,
    ) -> tuple[GuardedSelectorConfig, dict]:
        if self.safeguard_head is None or not bool(self.args.enable_learned_safeguard):
            return guard_cfg, {"learned_safeguard": False}
        try:
            pos_np = positions.detach().float().cpu().numpy()
            feat = prep.projected_vision[:, : prep.n_vis]
            features = risk_feature_dict(
                scores,
                base_mask,
                cam_ids,
                pos_np,
                semantic_scores=semantic_scores,
                token_features=feat[0].detach().float(),
                config=EvidenceRiskConfig(active_threshold=0.0),
            )
            state = np.asarray(prep.proprio if prep.proprio is not None else np.zeros(8), dtype=np.float32).reshape(-1)
            if state.size < 8:
                state = np.pad(state, (0, 8 - state.size))
            state = np.tanh(state[:8]).astype(np.float32)
            x = torch.cat(
                [
                    risk_feature_vector(features),
                    torch.tensor([float(keep), 1.0 - float(keep)], dtype=torch.float32),
                    torch.tensor(state, dtype=torch.float32),
                ],
                dim=0,
            ).to(device=feat.device).unsqueeze(0)
            with torch.no_grad():
                pred = self.safeguard_head(x)[0].detach().float().cpu().numpy()
            wrist = float(
                np.clip(
                    pred[0],
                    float(self.args.safeguard_min_wrist_share),
                    float(self.args.safeguard_max_wrist_share),
                )
            )
            repair = float(np.clip(pred[1], 0.0, 1.0) * float(self.args.safeguard_max_repair_ratio))
            diversity = float(np.clip(pred[2], 0.0, 1.0))
            # Map the learned continuous controller to the existing
            # low-latency selector knobs.  Total K is unchanged.
            guard_cfg.phase_wrist_min_approach = wrist
            guard_cfg.phase_wrist_min_grasp = wrist
            guard_cfg.phase_wrist_min_transport = wrist
            guard_cfg.phase_wrist_min_place = wrist
            guard_cfg.phase_wrist_max = max(wrist, float(self.args.safeguard_max_wrist_share))
            guard_cfg.structure_max_replace_low = max(0.0, min(float(guard_cfg.structure_max_replace_low), repair))
            guard_cfg.structure_max_replace_high = max(repair, float(guard_cfg.structure_max_replace_high) * max(0.5, pred[1]))
            guard_cfg.phase_diversity_replace_low = min(float(guard_cfg.phase_diversity_replace_low), 0.02 + 0.04 * diversity)
            guard_cfg.phase_diversity_replace_high = max(float(guard_cfg.phase_diversity_replace_high), repair * max(0.5, diversity))
            return guard_cfg, {
                "learned_safeguard": True,
                "safeguard_wrist_share": wrist,
                "safeguard_repair_ratio": repair,
                "safeguard_diversity_strength": diversity,
                "safeguard_raw": [float(x) for x in pred.tolist()],
            }
        except Exception as exc:
            return guard_cfg, {"learned_safeguard": False, "learned_safeguard_error": str(exc)}

    def _iap_state(self, stream_id: str):
        if stream_id not in self.iap_states:
            self.iap_states[stream_id] = VLAIAPState()
        return self.iap_states[stream_id]

    def _vla_pruner_state(self, stream_id: str):
        if stream_id not in self.vla_pruner_states:
            self.vla_pruner_states[stream_id] = VLAPrunerState()
        return self.vla_pruner_states[stream_id]

    def _vla_cache_state(self, stream_id: str):
        if stream_id not in self.vla_cache_states:
            self.vla_cache_states[stream_id] = VLACacheState()
        return self.vla_cache_states[stream_id]

    def _vla_adp_state(self, stream_id: str):
        if stream_id not in self.vla_adp_states:
            self.vla_adp_states[stream_id] = VLAADPState()
        return self.vla_adp_states[stream_id]

    def _specprune_state(self, stream_id: str):
        if stream_id not in self.specprune_states:
            self.specprune_states[stream_id] = SpecPruneState()
        return self.specprune_states[stream_id]

    def _phase_info(self, payload, proprio: np.ndarray, stream_id: str, reset: bool) -> dict:
        """Infer a coarse manipulation phase from cheap per-stream state deltas."""
        sid = str(stream_id or payload.get("stream_id") or payload.get("episode_uid") or "default")
        if reset or sid not in self.phase_states:
            self.phase_states[sid] = {"step": 0, "prev": None}
        st = self.phase_states[sid]
        cur = np.asarray(proprio if proprio is not None else payload.get("state", np.zeros(8)), dtype=np.float32).reshape(-1)
        prev = st.get("prev")
        step = int(st.get("step", 0))
        denom = max(1.0, float(self.args.phase_progress_denominator))
        progress = float(np.clip(step / denom, 0.0, 1.0))
        eef_speed = 0.0
        grip_delta = 0.0
        if prev is not None:
            prev_np = np.asarray(prev, dtype=np.float32).reshape(-1)
            m = min(3, cur.size, prev_np.size)
            if m > 0:
                eef_speed = float(np.linalg.norm(cur[:m] - prev_np[:m]))
            if cur.size > 0 and prev_np.size > 0:
                grip_delta = float(abs(cur[-1] - prev_np[-1]))
        grip_thr = float(self.args.phase_gripper_delta_threshold)
        speed_thr = float(self.args.phase_eef_speed_threshold)
        if progress < 0.22:
            phase = "approach"
        elif grip_delta >= grip_thr or (progress < 0.48 and eef_speed <= speed_thr):
            phase = "grasp"
        elif progress >= 0.68 or (progress >= 0.55 and grip_delta >= 0.5 * grip_thr):
            phase = "place"
        else:
            phase = "transport"
        semantic_profile = "neutral"
        if bool(getattr(self.args, "phase_enable_instruction_profile", False)):
            instruction = str(payload.get("instruction", "") or "").lower()
            paired_plate_terms = ("left plate", "right plate", "yellow and white mug")
            conservative_terms = ("basket", "both", "two ", "two_")
            structure_terms = ("microwave", "stove", "drawer", "cabinet", "door", "handle")
            if any(term in instruction for term in paired_plate_terms):
                semantic_profile = "paired_placement_conservative"
            elif any(term in instruction for term in conservative_terms):
                semantic_profile = "multi_object_conservative"
            elif any(term in instruction for term in structure_terms):
                semantic_profile = "structure_fixture"
        st["prev"] = cur.copy()
        st["step"] = step + 1
        return {
            "phase": phase,
            "phase_step": step,
            "phase_progress": progress,
            "phase_eef_speed": eef_speed,
            "phase_gripper_delta": grip_delta,
            "semantic_profile": semantic_profile,
        }

    def _selection_switches(self):
        policy = self.args.selection_policy
        enable_spatial = bool(self.args.enable_spatial or policy in {"spatial_v11", "temporal_v12"})
        enable_temporal = bool(self.args.enable_temporal or policy in {"temporal_only", "temporal_v12"})
        enable_sem = bool(self.args.enable_semantic_anchor or self.args.semantic_anchor_ratio > 0)
        enable_motion = bool(self.args.enable_motion_anchor or self.args.motion_anchor_ratio > 0)
        enable_geo = bool(self.args.enable_geometric_anchor or self.args.geometric_anchor_ratio > 0)
        return enable_spatial, enable_temporal, enable_sem, enable_motion, enable_geo

    def act(self, payload):
        images = [np.asarray(x, dtype=np.uint8) for x in payload["images"]]
        instruction = payload["instruction"]
        state = np.asarray(payload.get("state", np.zeros(8)), dtype=np.float32)
        t0 = time.perf_counter()
        prepare_t0 = time.perf_counter()
        prep = self.model.prepare(images, instruction, state)
        cuda_synchronize_if_needed(self.model.device)
        prepare_ms = (time.perf_counter() - prepare_t0) * 1000.0
        reset_temporal = bool(payload.get("reset_temporal", False))
        extra_tokens = int(prep.projected_extra.shape[1]) if prep.projected_extra is not None else 0
        full_seq_tokens = int(prep.n_vis + extra_tokens + prep.input_embeddings.shape[1])
        score_ms = 0.0
        selection_ms = 0.0
        anchor_ms = 0.0
        anchor_counts = {"semantic": 0, "motion": 0, "geometric": 0}
        temporal_iou = -1.0
        stream_id = ""
        if self.args.method == "full" or self.args.prune_rate <= 0:
            norm, pruned_s, kept = self.model.run_pruned(prep, np.ones(prep.n_vis, dtype=bool))
        elif self.args.method == "vla_pruner" and self.args.selection_policy == "official_vla_pruner":
            # Official VLA-Pruner OpenVLA-OFT branch compatibility path.
            #
            # The public implementation prunes after LLaMA layer fastv_k using
            # that layer's attention: semantic/prefill top-k, action-slot top-k,
            # their union, then greedy redundancy minimization per image span.
            # It also warms up an action-attention history before pruning.
            #
            # We keep the same selector semantics and run it inside our common
            # LIBERO HTTP evaluation harness.  Because the current environment
            # does not install the vendored transformers fastv_forward, this path
            # computes the official attention mask and applies real token deletion
            # before the LLM for an apples-to-apples server-client benchmark.
            _, stream_id = self._temporal_state(payload)
            tf_state = self._vla_pruner_state(stream_id)
            if reset_temporal:
                tf_state.reset()
            hist = tf_state.official_historical_scores(
                decay=float(self.args.tf_temporal_gamma),
                maxlen=int(self.args.tf_av_hist_w),
            )
            temporal_ready = hist is not None
            sel0 = time.perf_counter()
            norm, pruned_s, kept, complementary_info, current_action_scores = self.model.run_official_vla_pruner(
                prep,
                prune_ratio=float(self.args.prune_rate),
                historical_action_scores=hist,
                fastv_k=int(self.args.tf_fastv_k),
                history_layer=int(self.args.tf_vla_pruner_layer),
                semantic_weight=float(self.args.tf_semantic_weight),
                action_weight=float(self.args.tf_action_weight),
                action_horizon=0,
                temporal_ready=temporal_ready,
            )
            tf_state.update_official_history(current_action_scores, maxlen=int(self.args.tf_av_hist_w))
            selection_ms = (time.perf_counter() - sel0) * 1000.0
            score_ms = 0.0
            anchor_ms = 0.0
            temporal_iou = -1.0
            anchor_counts = {"semantic": 0, "motion": 0, "geometric": 0}
        else:
            keep = 1.0 - float(self.args.prune_rate)
            pos, cam = make_gate_metadata(prep.n_vis, self.model.num_images, prep.projected_vision.device)
            cam_np = cam.cpu().numpy()
            s0 = time.perf_counter()
            score_tensor = None
            if self.args.method == "gate":
                if self.gate is None:
                    raise RuntimeError("--gate_checkpoint is required for method=gate")
                logits = self.gate(
                    prep.projected_vision[:, : prep.n_vis],
                    pos.unsqueeze(0),
                    cam.unsqueeze(0),
                    prep.instr_embed,
                    torch.tensor(prep.proprio, device=prep.projected_vision.device).reshape(1, -1)
                    if prep.proprio is not None
                    else None,
                )
                score_tensor = logits.detach().float()[0]
                pure_complementary = (
                    self.args.selection_policy == "complementary"
                    and not self.args.enable_spatial
                    and not self.args.enable_temporal
                    and not self.args.enable_semantic_anchor
                    and not self.args.enable_motion_anchor
                    and not self.args.enable_geometric_anchor
                    and float(self.args.semantic_anchor_ratio) <= 0.0
                    and float(self.args.motion_anchor_ratio) <= 0.0
                    and float(self.args.geometric_anchor_ratio) <= 0.0
                )
                if pure_complementary:
                    scores = None
                else:
                    scores = score_tensor.cpu().numpy()
            elif self.args.method == "random":
                mask = random_mask(prep.n_vis, keep, cam_np, self.rng)
                scores = None
            elif self.args.method in {"vla_iap", "vla_pruner", "vla_cache_prune", "vla_adp", "specprune_vla"}:
                # Training-free baselines must not run online gradients.
                # They use current features, lightweight priors and per-stream
                # histories inside their selector branches below.
                scores = None
            elif self.args.method == "fastv":
                # FastV-preLLM baseline: use shallow-layer attention scores as
                # the token saliency signal, then perform real visual-token
                # deletion before the LLM forward for the same evaluation
                # interface used by VLA-Pruner-preLLM.
                scores = fastv_attention_scores(
                    self.model,
                    prep,
                    fastv_k=int(self.args.tf_fastv_k),
                    query_mode="last_token",
                )
            else:
                grad = self.model.gradient_scores(images, instruction, state, objective="self_l2_sum")
                key = {
                    "gradient": "causal_scores",
                    "action_attention": "action_attention_scores",
                    "text_attention": "text_attention_scores",
                    "vl_semantic_attention": "vl_semantic_attention_scores",
                }[self.args.method]
                scores = grad[key]
            score_ms = (time.perf_counter() - s0) * 1000.0
            sel0 = time.perf_counter()
            complementary_info = {}
            if self.args.method != "random":
                enable_spatial, enable_temporal, enable_sem, enable_motion, enable_geo = self._selection_switches()
                enable_anchors = enable_sem or enable_motion or enable_geo
                if self.args.selection_policy == "fastv" or self.args.method == "fastv":
                    a0 = time.perf_counter()
                    mask = global_topk_mask(scores, keep, cam_np)
                    complementary_info = {
                        "mode": "fastv_prellm_global_topk",
                        "fastv_k": int(self.args.tf_fastv_k),
                        "fastv_query_mode": "last_token",
                    }
                    anchor_ms = (time.perf_counter() - a0) * 1000.0
                    temporal_iou = -1.0
                    anchor_counts = {"semantic": 0, "motion": 0, "geometric": 0}
                elif self.args.selection_policy == "vla_iap" or self.args.method == "vla_iap":
                    # Training-free VLA-IAP style selector:
                    # semantic prior + motion prior + geometric prior, then
                    # IoU-driven conservative/aggressive token selection.
                    if not stream_id:
                        _, stream_id = self._temporal_state(payload)
                    iap_state = self._iap_state(stream_id)
                    iap_cfg = VLAIAPConfig(
                        semantic_top_ratio=float(self.args.iap_semantic_top_ratio),
                        motion_top_ratio=float(self.args.iap_motion_top_ratio),
                        geometric_top_ratio=float(self.args.iap_geometric_top_ratio),
                        iou_threshold=float(self.args.iap_iou_threshold),
                        motion_decay=float(self.args.iap_motion_decay),
                        min_view_share=float(self.args.iap_min_view_share),
                        max_view_share=float(self.args.iap_max_view_share),
                    )
                    a0 = time.perf_counter()
                    mask, complementary_info = vla_iap_select_mask(
                        projected_vision=prep.projected_vision[:, : prep.n_vis],
                        instr_embed=prep.instr_embed,
                        images=images,
                        keep_ratio=keep,
                        cam_ids=cam_np,
                        state=iap_state,
                        reset=reset_temporal,
                        config=iap_cfg,
                    )
                    anchor_ms = (time.perf_counter() - a0) * 1000.0
                    temporal_iou = float(complementary_info.get("semantic_motion_iou", -1.0))
                    anchor_counts = {
                        "semantic": int(complementary_info.get("semantic_mask_tokens", 0)),
                        "motion": int(complementary_info.get("motion_mask_tokens", 0)),
                        "geometric": int(complementary_info.get("geometric_mask_tokens", 0)),
                    }
                elif self.args.selection_policy == "vla_pruner" or self.args.method == "vla_pruner":
                    if not stream_id:
                        _, stream_id = self._temporal_state(payload)
                    tf_state = self._vla_pruner_state(stream_id)
                    tf_cfg = VLAPrunerConfig(
                        temporal_gamma=float(self.args.tf_temporal_gamma),
                        semantic_weight=float(self.args.tf_semantic_weight),
                        action_weight=float(self.args.tf_action_weight),
                        candidate_ratio=float(self.args.tf_candidate_ratio),
                        lambda_redundancy=float(self.args.tf_lambda_redundancy),
                        min_view_share=float(self.args.tf_min_view_share),
                        max_view_share=float(self.args.tf_max_view_share),
                    )
                    a0 = time.perf_counter()
                    mask, complementary_info = vla_pruner_select_mask(
                        projected_vision=prep.projected_vision[:, : prep.n_vis],
                        instr_embed=prep.instr_embed,
                        keep_ratio=keep,
                        cam_ids=cam_np,
                        state=tf_state,
                        reset=reset_temporal,
                        config=tf_cfg,
                    )
                    anchor_ms = (time.perf_counter() - a0) * 1000.0
                    temporal_iou = -1.0
                    anchor_counts = {"semantic": 0, "motion": 0, "geometric": 0}
                elif self.args.selection_policy == "vla_cache_prune" or self.args.method == "vla_cache_prune":
                    if not stream_id:
                        _, stream_id = self._temporal_state(payload)
                    tf_state = self._vla_cache_state(stream_id)
                    tf_cfg = VLACacheConfig(
                        static_similarity_threshold=float(self.args.tf_static_similarity_threshold),
                        task_top_ratio=float(self.args.tf_task_top_ratio),
                        semantic_weight=float(self.args.tf_semantic_weight),
                        dynamic_weight=float(self.args.tf_dynamic_weight),
                        min_view_share=float(self.args.tf_min_view_share),
                        max_view_share=float(self.args.tf_max_view_share),
                    )
                    a0 = time.perf_counter()
                    mask, complementary_info = vla_cache_prune_select_mask(
                        projected_vision=prep.projected_vision[:, : prep.n_vis],
                        instr_embed=prep.instr_embed,
                        keep_ratio=keep,
                        cam_ids=cam_np,
                        state=tf_state,
                        reset=reset_temporal,
                        config=tf_cfg,
                    )
                    anchor_ms = (time.perf_counter() - a0) * 1000.0
                    temporal_iou = -1.0
                    anchor_counts = {"semantic": int(complementary_info.get("task_tokens", 0)), "motion": 0, "geometric": 0}
                elif self.args.selection_policy == "vla_adp" or self.args.method == "vla_adp":
                    if not stream_id:
                        _, stream_id = self._temporal_state(payload)
                    tf_state = self._vla_adp_state(stream_id)
                    tf_cfg = VLAADPConfig(
                        semantic_weight=float(self.args.tf_semantic_weight),
                        dynamic_weight=float(self.args.tf_dynamic_weight),
                        speed_threshold=float(self.args.tf_speed_threshold),
                        speed_scale=float(self.args.tf_speed_scale),
                        min_view_share=float(self.args.tf_min_view_share),
                        max_view_share=float(self.args.tf_max_view_share),
                    )
                    a0 = time.perf_counter()
                    mask, complementary_info = vla_adp_select_mask(
                        projected_vision=prep.projected_vision[:, : prep.n_vis],
                        instr_embed=prep.instr_embed,
                        proprio=prep.proprio,
                        keep_ratio=keep,
                        cam_ids=cam_np,
                        state=tf_state,
                        reset=reset_temporal,
                        config=tf_cfg,
                    )
                    anchor_ms = (time.perf_counter() - a0) * 1000.0
                    temporal_iou = -1.0
                    anchor_counts = {"semantic": 0, "motion": int(complementary_info.get("motion_state", 0.0) > 0.5), "geometric": 0}
                elif self.args.selection_policy == "specprune_vla" or self.args.method == "specprune_vla":
                    if not stream_id:
                        _, stream_id = self._temporal_state(payload)
                    tf_state = self._specprune_state(stream_id)
                    tf_cfg = SpecPruneConfig(
                        global_gamma=float(self.args.tf_global_gamma),
                        global_weight=float(self.args.tf_global_weight),
                        local_weight=float(self.args.tf_local_weight),
                        dynamic_weight=float(self.args.tf_dynamic_weight),
                        geometry_weight=float(self.args.tf_geometry_weight),
                        speed_threshold=float(self.args.tf_speed_threshold),
                        speed_scale=float(self.args.tf_speed_scale),
                        candidate_ratio=float(self.args.tf_candidate_ratio),
                        lambda_redundancy=float(self.args.tf_lambda_redundancy),
                        min_view_share=float(self.args.tf_min_view_share),
                        max_view_share=float(self.args.tf_max_view_share),
                    )
                    a0 = time.perf_counter()
                    mask, complementary_info = specprune_select_mask(
                        projected_vision=prep.projected_vision[:, : prep.n_vis],
                        instr_embed=prep.instr_embed,
                        images=images,
                        proprio=prep.proprio,
                        keep_ratio=keep,
                        cam_ids=cam_np,
                        state=tf_state,
                        reset=reset_temporal,
                        config=tf_cfg,
                    )
                    anchor_ms = (time.perf_counter() - a0) * 1000.0
                    temporal_iou = -1.0
                    anchor_counts = {"semantic": 0, "motion": 0, "geometric": 0}
                elif enable_anchors and self.args.selection_policy not in {"conditional", "guarded"}:
                    temporal_state = None
                    scores_for_selection = scores
                    if enable_temporal:
                        # 进入 anchor 分支前，如果打开 temporal/spatial，
                        # 先把原始 Gate 分数变成 temporal/spatial 处理后的分数。
                        # 注意这里仍然只是更新分数，不直接改变最终 token budget。
                        temporal_state, stream_id = self._temporal_state(payload)
                        if enable_spatial:
                            _, scores_for_selection, temporal_iou = temporal_spatial_mask(
                                scores,
                                keep,
                                cam_np,
                                state=temporal_state,
                                reset=reset_temporal,
                                per_camera=True,
                                alpha=float(self.args.spatial_alpha),
                                local_window=int(self.args.local_window),
                                seed_ratio=float(self.args.seed_ratio),
                                ema_beta=float(self.args.ema_beta),
                                persist_ratio=float(self.args.persist_ratio),
                            )
                        else:
                            _, scores_for_selection, temporal_iou = temporal_only_mask(
                                scores,
                                keep,
                                cam_np,
                                state=temporal_state,
                                reset=reset_temporal,
                                per_camera=True,
                                ema_beta=float(self.args.ema_beta),
                                persist_ratio=float(self.args.persist_ratio),
                            )
                    elif enable_spatial:
                        # 只有 V1.1 spatial 时，先做 LocalMean 得到更空间连贯的分数，
                        # 后续再交给 anchor mask 做固定预算选择。
                        scores_for_selection = local_mean_scores(
                            scores,
                            cam_np,
                            alpha=float(self.args.spatial_alpha),
                            local_window=int(self.args.local_window),
                            per_camera=True,
                        )

                    a0 = time.perf_counter()
                    # semantic/motion/geometric anchor 是保护性先验：
                    # 它们用当前 forward 已有的 token/图像信息生成轻量分数，
                    # 再在 causal_anchor_mask 中以小预算保护关键区域。
                    sem_scores = (
                        semantic_anchor_scores(prep.projected_vision, prep.instr_embed, prep.n_vis)
                        if enable_sem
                        else None
                    )
                    if enable_motion or reset_temporal:
                        if not stream_id:
                            _, stream_id = self._temporal_state(payload)
                        anchor_state = self._anchor_state(stream_id)
                        if reset_temporal:
                            anchor_state.reset()
                    motion_scores_np = (
                        motion_anchor_scores(images, self._anchor_state(stream_id), prep.n_vis)
                        if enable_motion
                        else None
                    )
                    geo_scores = geometric_anchor_scores(images, prep.n_vis) if enable_geo else None
                    if (
                        self.args.selection_policy == "complementary"
                        and (
                            self.args.enable_redundancy
                            or self.args.enable_view_complement
                            or self.args.enable_causal_memory
                        )
                    ):
                        # 组合版路径：
                        # semantic/motion/geometric 不直接产出最终 mask，而是先给
                        # Gate 分数加保护 bonus；随后继续交给 complementary selector
                        # 做 spatial_nms / density / MMR / view / memory。
                        # 这样可以真正实现：
                        #   Gate 主排序 + SemanticIoU 保护 + SpatialNMS 去冗余
                        # 且最终仍然通过 complementary_select_mask 保证 exact K。
                        base_scores = np.nan_to_num(
                            np.asarray(scores_for_selection, dtype=np.float32).reshape(-1),
                            nan=0.0,
                            posinf=0.0,
                            neginf=0.0,
                        )
                        lo = float(base_scores.min()) if base_scores.size else 0.0
                        hi = float(base_scores.max()) if base_scores.size else 0.0
                        if hi - lo > 1e-8:
                            base_for_bonus = (base_scores - lo) / (hi - lo)
                        else:
                            base_for_bonus = np.zeros_like(base_scores, dtype=np.float32)
                        boosted_scores, anchor_counts = causal_anchor_boosted_scores(
                            base_for_bonus,
                            keep,
                            cam_np,
                            semantic_scores=sem_scores,
                            motion_scores=motion_scores_np,
                            geometric_scores=geo_scores,
                            semantic_ratio=float(self.args.semantic_anchor_ratio) if enable_sem else 0.0,
                            motion_ratio=float(self.args.motion_anchor_ratio) if enable_motion else 0.0,
                            geometric_ratio=float(self.args.geometric_anchor_ratio) if enable_geo else 0.0,
                            semantic_iou_threshold=float(self.args.semantic_iou_threshold),
                            per_camera=True,
                        )
                        if not stream_id:
                            _, stream_id = self._temporal_state(payload)
                        comp_state = self._complementary_state(stream_id)
                        if reset_temporal:
                            comp_state.reset()
                        comp_cfg = ComplementarySelectorConfig(
                            enable_redundancy=bool(self.args.enable_redundancy),
                            enable_view_complement=bool(self.args.enable_view_complement),
                            enable_temporal_memory=bool(self.args.enable_causal_memory),
                            redundancy_mode=str(self.args.redundancy_mode),
                            candidate_ratio=float(self.args.candidate_ratio),
                            lambda_redundancy=float(self.args.lambda_redundancy),
                            density_top_r=int(self.args.density_top_r),
                            spatial_sigma=float(self.args.spatial_sigma),
                            lambda_view=float(self.args.lambda_view),
                            lambda_memory=float(self.args.lambda_memory),
                            memory_decay=float(self.args.memory_decay),
                            memory_neighbor_radius=float(self.args.memory_neighbor_radius),
                            min_tokens_per_view=int(self.args.min_tokens_per_view),
                            min_view_budget_share=float(self.args.min_view_budget_share),
                            normalize_scores=False,
                        )
                        score_for_comp = torch.as_tensor(
                            boosted_scores, device=prep.projected_vision.device, dtype=torch.float32
                        )
                        mask, complementary_info = complementary_select_mask(
                            prep.projected_vision[:, : prep.n_vis],
                            score_for_comp,
                            keep,
                            cam,
                            positions=pos,
                            state=comp_state if comp_cfg.enable_temporal_memory else None,
                            reset=reset_temporal,
                            config=comp_cfg,
                        )
                        temporal_iou = float(complementary_info.get("temporal_iou", temporal_iou))
                    else:
                        mask, anchor_counts = causal_anchor_mask(
                            scores_for_selection,
                            keep,
                            cam_np,
                            semantic_scores=sem_scores,
                            motion_scores=motion_scores_np,
                            geometric_scores=geo_scores,
                            semantic_ratio=float(self.args.semantic_anchor_ratio) if enable_sem else 0.0,
                            motion_ratio=float(self.args.motion_anchor_ratio) if enable_motion else 0.0,
                            geometric_ratio=float(self.args.geometric_anchor_ratio) if enable_geo else 0.0,
                            causal_seed_ratio=float(self.args.causal_seed_ratio) if self.args.causal_seed_ratio >= 0 else None,
                            semantic_iou_threshold=float(self.args.semantic_iou_threshold),
                            per_camera=True,
                        )
                    if temporal_state is not None:
                        # 如果 anchor 分支前用了 temporal/spatial 分数，这里同步更新 prev_mask，
                        # 让下一帧 persistence 能基于最终真实保留集合工作。
                        temporal_state.prev_mask = mask.copy()
                    anchor_ms = (time.perf_counter() - a0) * 1000.0
                elif enable_temporal and not enable_spatial:
                    # Temporal-only 消融：只用 EMA/Persistence，不用 LocalMean/LocalExpansion。
                    temporal_state, stream_id = self._temporal_state(payload)
                    mask, _, temporal_iou = temporal_only_mask(
                        scores,
                        keep,
                        cam_np,
                        state=temporal_state,
                        reset=reset_temporal,
                        per_camera=True,
                        ema_beta=float(self.args.ema_beta),
                        persist_ratio=float(self.args.persist_ratio),
                    )
                    anchor_ms = 0.0
                    anchor_counts = {"semantic": 0, "motion": 0, "geometric": 0}
                elif enable_temporal and enable_spatial:
                    # V1.2：Spatial-Coherent + Temporal EMA/Persistence。
                    temporal_state, stream_id = self._temporal_state(payload)
                    mask, _, temporal_iou = temporal_spatial_mask(
                        scores,
                        keep,
                        cam_np,
                        state=temporal_state,
                        reset=reset_temporal,
                        per_camera=True,
                        alpha=float(self.args.spatial_alpha),
                        local_window=int(self.args.local_window),
                        seed_ratio=float(self.args.seed_ratio),
                        ema_beta=float(self.args.ema_beta),
                        persist_ratio=float(self.args.persist_ratio),
                    )
                    anchor_ms = 0.0
                    anchor_counts = {"semantic": 0, "motion": 0, "geometric": 0}
                elif enable_spatial:
                    # V1.1：Spatial-Coherent Causal Selection。
                    # 在每个 camera 内保持相同 keep ratio，只改变保留 token 的空间分布。
                    mask = spatial_coherent_mask(
                        scores,
                        keep,
                        cam_np,
                        per_camera=True,
                        alpha=float(self.args.spatial_alpha),
                        local_window=int(self.args.local_window),
                        seed_ratio=float(self.args.seed_ratio),
                        local_expansion=True,
                    )
                    temporal_iou = -1.0
                    stream_id = ""
                    anchor_ms = 0.0
                    anchor_counts = {"semantic": 0, "motion": 0, "geometric": 0}
                elif self.args.selection_policy == "complementary":
                    # 固定预算 Causal Complementary Selector：
                    # 包括 MMR/density/spatial_nms 去冗余、view budget、temporal memory。
                    # 这些模块都在 complementary_select_mask 里保证 exact K。
                    if not stream_id:
                        _, stream_id = self._temporal_state(payload)
                    comp_state = self._complementary_state(stream_id)
                    if reset_temporal:
                        comp_state.reset()
                    score_for_comp = (
                        score_tensor
                        if score_tensor is not None
                        else torch.as_tensor(scores, device=prep.projected_vision.device, dtype=torch.float32)
                    )
                    comp_cfg = ComplementarySelectorConfig(
                        # 这里把命令行开关组装成 config，方便同一套 server 支持多种消融：
                        # gate、gate_mmr、gate_density、gate_spatial_nms、
                        # gate_view_floor、gate_mmr_view_mem 等。
                        enable_redundancy=bool(self.args.enable_redundancy),
                        enable_view_complement=bool(self.args.enable_view_complement),
                        enable_temporal_memory=bool(self.args.enable_causal_memory),
                        redundancy_mode=str(self.args.redundancy_mode),
                        candidate_ratio=float(self.args.candidate_ratio),
                        lambda_redundancy=float(self.args.lambda_redundancy),
                        density_top_r=int(self.args.density_top_r),
                        spatial_sigma=float(self.args.spatial_sigma),
                        lambda_view=float(self.args.lambda_view),
                        lambda_memory=float(self.args.lambda_memory),
                        memory_decay=float(self.args.memory_decay),
                        memory_neighbor_radius=float(self.args.memory_neighbor_radius),
                        min_tokens_per_view=int(self.args.min_tokens_per_view),
                        min_view_budget_share=float(self.args.min_view_budget_share),
                    )
                    mask, complementary_info = complementary_select_mask(
                        prep.projected_vision[:, : prep.n_vis],
                        score_for_comp,
                        keep,
                        cam,
                        positions=pos,
                        state=comp_state if comp_cfg.enable_temporal_memory else None,
                        reset=reset_temporal,
                        config=comp_cfg,
                    )
                    temporal_iou = float(complementary_info.get("temporal_iou", -1.0))
                    anchor_ms = 0.0
                    anchor_counts = {"semantic": 0, "motion": 0, "geometric": 0}
                elif self.args.selection_policy == "conditional":
                    # V2 Conditional Safeguards:
                    # 默认完全等价于 V1-new Gate per-camera top-k。
                    # 只有检测到局部过度集中、视角 sensitivity mass 失衡、或语义低覆盖时，
                    # 才启用对应的轻量 safeguard，并且最终仍严格保持同样 K。
                    sem_scores = semantic_anchor_scores(prep.projected_vision, prep.instr_embed, prep.n_vis)
                    if not stream_id:
                        _, stream_id = self._temporal_state(payload)
                    comp_state = self._complementary_state(stream_id)
                    if reset_temporal:
                        comp_state.reset()
                    cond_cfg = ConditionalSafeguardConfig(
                        enable_spatial_nms=bool(self.args.enable_redundancy),
                        enable_view_safeguard=bool(self.args.enable_view_complement),
                        enable_semantic_anchor=bool(self.args.enable_semantic_anchor or self.args.semantic_anchor_ratio > 0),
                        min_prune_rate_for_safeguard=float(self.args.conditional_min_prune_for_safeguard),
                        min_prune_rate_for_semantic=float(self.args.conditional_min_prune_for_semantic),
                        spatial_concentration_threshold=float(self.args.conditional_spatial_threshold),
                        view_mass_low=float(self.args.conditional_view_low),
                        view_mass_high=float(self.args.conditional_view_high),
                        min_view_budget_share=float(self.args.min_view_budget_share),
                        max_view_budget_share=float(self.args.view_max_budget_share),
                        semantic_anchor_ratio=float(self.args.semantic_anchor_ratio),
                        semantic_iou_threshold=float(self.args.semantic_iou_threshold),
                        semantic_bonus=0.03,
                        redundancy_mode=str(self.args.redundancy_mode),
                        lambda_redundancy=float(self.args.lambda_redundancy),
                        candidate_ratio=float(self.args.candidate_ratio),
                        density_top_r=int(self.args.density_top_r),
                        spatial_sigma=float(self.args.spatial_sigma),
                    )
                    score_for_cond = (
                        score_tensor
                        if score_tensor is not None
                        else torch.as_tensor(scores, device=prep.projected_vision.device, dtype=torch.float32)
                    )
                    mask, complementary_info = conditional_safeguard_mask(
                        prep.projected_vision[:, : prep.n_vis],
                        score_for_cond,
                        keep,
                        cam,
                        positions=pos,
                        semantic_scores=sem_scores,
                        state=comp_state,
                        reset=reset_temporal,
                        config=cond_cfg,
                    )
                    temporal_iou = -1.0
                    anchor_counts = complementary_info.get("anchor_counts", {"semantic": 0, "motion": 0, "geometric": 0})
                    anchor_ms = 0.0
                elif self.args.selection_policy == "guarded":
                    # V1.5 Guarded Causal Subset Selection:
                    #   1. V1-new Gate causal score remains the main signal.
                    #   2. Total K is exactly unchanged.
                    #   3. At high pruning, view budget can move within a safe
                    #      [min,max] range instead of fixed 50/50.
                    #   4. Spatial/density redundancy is enabled only when the
                    #      selected set is too concentrated.
                    #   5. Semantic anchors only add a tiny rescue bonus when
                    #      semantic-causal IoU is low.
                    a0 = time.perf_counter()
                    sem_scores = (
                        semantic_anchor_scores(prep.projected_vision, prep.instr_embed, prep.n_vis)
                        if bool(self.args.enable_semantic_anchor or self.args.semantic_anchor_ratio > 0)
                        else None
                    )
                    anchor_ms = (time.perf_counter() - a0) * 1000.0
                    guard_cfg = GuardedSelectorConfig(
                        min_prune_rate_for_guard=float(self.args.conditional_min_prune_for_safeguard),
                        min_prune_rate_for_semantic=float(self.args.conditional_min_prune_for_semantic),
                        enable_view_budget=bool(self.args.enable_view_complement),
                        view_min_budget_share=float(self.args.view_min_budget_share),
                        view_max_budget_share=float(self.args.view_max_budget_share),
                        enable_redundancy=bool(self.args.enable_redundancy),
                        spatial_concentration_threshold=float(self.args.conditional_spatial_threshold),
                        feature_similarity_threshold=float(self.args.guarded_feature_similarity_threshold),
                        redundancy_mode=str(self.args.redundancy_mode),
                        lambda_redundancy=float(self.args.lambda_redundancy),
                        candidate_ratio=float(self.args.candidate_ratio),
                        density_top_r=int(self.args.density_top_r),
                        spatial_sigma=float(self.args.spatial_sigma),
                        enable_semantic_rescue=bool(self.args.enable_semantic_anchor or self.args.semantic_anchor_ratio > 0),
                        semantic_anchor_ratio=float(self.args.semantic_anchor_ratio),
                        semantic_iou_threshold=float(self.args.semantic_iou_threshold),
                        semantic_bonus=0.02,
                        enable_temporal_memory=bool(self.args.enable_causal_memory),
                        temporal_iou_threshold=float(self.args.guarded_temporal_iou_threshold),
                        lambda_memory=float(self.args.lambda_memory),
                        memory_decay=float(self.args.memory_decay),
                        memory_neighbor_radius=float(self.args.memory_neighbor_radius),
                        base_budget_policy=str(self.args.guarded_base_budget_policy),
                        risk_mode=str(self.args.risk_mode),
                        risk_active_threshold=float(self.args.risk_active_threshold),
                        risk_score_margin_threshold=float(self.args.risk_score_margin_threshold),
                        risk_weight_concentration=float(self.args.risk_weight_concentration),
                        risk_weight_view=float(self.args.risk_weight_view),
                        risk_weight_semantic=float(self.args.risk_weight_semantic),
                        risk_weight_uncertainty=float(self.args.risk_weight_uncertainty),
                        risk_weight_similarity=float(self.args.risk_weight_similarity),
                        risk_bias=float(self.args.risk_bias),
                        risk_temperature=float(self.args.risk_temperature),
                        risk_scale_by_prune=bool(self.args.risk_scale_by_prune),
                        risk_prune_reference=float(self.args.risk_prune_reference),
                        risk_prune_power=float(self.args.risk_prune_power),
                        risk_module_active_threshold=float(self.args.risk_module_active_threshold),
                        enable_tail_repair=bool(self.args.guarded_tail_repair),
                        tail_seed_ratio_low=float(self.args.tail_seed_ratio_low),
                        tail_seed_ratio_high=float(self.args.tail_seed_ratio_high),
                        tail_max_replace_low=float(self.args.tail_max_replace_low),
                        tail_max_replace_high=float(self.args.tail_max_replace_high),
                        enable_hybrid_tail_repair=bool(self.args.hybrid_tail_repair),
                        hybrid_tail_seed_ratio_low=float(self.args.hybrid_tail_seed_ratio_low),
                        hybrid_tail_seed_ratio_high=float(self.args.hybrid_tail_seed_ratio_high),
                        hybrid_tail_max_replace_low=float(self.args.hybrid_tail_max_replace_low),
                        hybrid_tail_max_replace_high=float(self.args.hybrid_tail_max_replace_high),
                        enable_structure_repair=bool(self.args.enable_structure_repair),
                        structure_min_prune_rate=float(self.args.structure_min_prune_rate),
                        structure_seed_ratio_low=float(self.args.structure_seed_ratio_low),
                        structure_seed_ratio_high=float(self.args.structure_seed_ratio_high),
                        structure_max_replace_low=float(self.args.structure_max_replace_low),
                        structure_max_replace_high=float(self.args.structure_max_replace_high),
                        structure_neighbor_radius=int(self.args.structure_neighbor_radius),
                        structure_seed_top_ratio=float(self.args.structure_seed_top_ratio),
                        structure_context_weight=float(self.args.structure_context_weight),
                        structure_score_weight=float(self.args.structure_score_weight),
                        enable_phase_confidence_repair=bool(self.args.enable_phase_confidence_repair),
                        phase_min_prune_rate=float(self.args.phase_min_prune_rate),
                        phase_conf_low_threshold=float(self.args.phase_conf_low_threshold),
                        phase_conf_high_threshold=float(self.args.phase_conf_high_threshold),
                        phase_diversity_grid=int(self.args.phase_diversity_grid),
                        phase_candidate_pool_ratio=float(self.args.phase_candidate_pool_ratio),
                        phase_diversity_replace_low=float(self.args.phase_diversity_replace_low),
                        phase_diversity_replace_high=float(self.args.phase_diversity_replace_high),
                        phase_wrist_cam_id=int(self.args.phase_wrist_cam_id),
                        phase_wrist_min_approach=float(self.args.phase_wrist_min_approach),
                        phase_wrist_min_grasp=float(self.args.phase_wrist_min_grasp),
                        phase_wrist_min_transport=float(self.args.phase_wrist_min_transport),
                        phase_wrist_min_place=float(self.args.phase_wrist_min_place),
                        phase_wrist_max=float(self.args.phase_wrist_max),
                    )
                    score_for_guard = (
                        score_tensor
                        if score_tensor is not None
                        else torch.as_tensor(scores, device=prep.projected_vision.device, dtype=torch.float32)
                    )
                    if not stream_id:
                        _, stream_id = self._temporal_state(payload)
                    comp_state = self._complementary_state(stream_id)
                    if reset_temporal:
                        comp_state.reset()
                    phase_info = (
                        self._phase_info(payload, prep.proprio, stream_id, reset_temporal)
                        if bool(self.args.enable_phase_confidence_repair)
                        else None
                    )
                    learned_safeguard_info = {"learned_safeguard": False}
                    if self.safeguard_head is not None and bool(self.args.enable_learned_safeguard):
                        if str(guard_cfg.base_budget_policy) == "per_view_adaptive":
                            base_for_sg = per_view_adaptive_mask(
                                scores,
                                keep,
                                cam_np,
                                min_budget_share=float(guard_cfg.view_min_budget_share),
                                max_budget_share=float(guard_cfg.view_max_budget_share),
                            )
                        elif str(guard_cfg.base_budget_policy) == "view_adaptive":
                            base_for_sg = view_adaptive_mask(
                                scores,
                                keep,
                                cam_np,
                                min_budget_share=float(guard_cfg.view_min_budget_share),
                                max_budget_share=float(guard_cfg.view_max_budget_share),
                            )
                        elif str(guard_cfg.base_budget_policy) == "per_camera":
                            base_for_sg = topk_mask(scores, keep, cam_np, per_camera=True)
                        else:
                            base_for_sg = global_topk_mask(scores, keep, cam_np)
                        guard_cfg, learned_safeguard_info = self._apply_learned_safeguard(
                            guard_cfg,
                            scores=scores,
                            base_mask=base_for_sg,
                            cam_ids=cam_np,
                            positions=pos,
                            prep=prep,
                            keep=keep,
                            semantic_scores=sem_scores,
                        )
                    mask, complementary_info = guarded_select_mask(
                        prep.projected_vision[:, : prep.n_vis],
                        score_for_guard,
                        keep,
                        cam,
                        positions=pos,
                        semantic_scores=sem_scores,
                        state=comp_state if guard_cfg.enable_temporal_memory else None,
                        reset=reset_temporal,
                        config=guard_cfg,
                        risk_head=self.risk_head,
                        phase_info=phase_info,
                    )
                    complementary_info.update(learned_safeguard_info)
                    temporal_iou = float(complementary_info.get("temporal_iou", -1.0))
                    anchor_counts = complementary_info.get("anchor_counts", {"semantic": 0, "motion": 0, "geometric": 0})
                else:
                    # 最基础选择策略：
                    # global_topk: 两个视角共享总预算。
                    # view_adaptive: 总预算固定，视角预算带 min/max 保护。
                    # topk_mask: 默认 per-camera Gate top-k。
                    if self.args.selection_policy == "global_topk":
                        mask = global_topk_mask(scores, keep, cam_np)
                    elif self.args.selection_policy == "view_adaptive":
                        mask = view_adaptive_mask(
                            scores,
                            keep,
                            cam_np,
                            min_budget_share=float(self.args.view_min_budget_share),
                            max_budget_share=float(self.args.view_max_budget_share),
                        )
                    elif self.args.selection_policy == "per_view_adaptive":
                        mask = per_view_adaptive_mask(
                            scores,
                            keep,
                            cam_np,
                            min_budget_share=float(self.args.view_min_budget_share),
                            max_budget_share=float(self.args.view_max_budget_share),
                        )
                    elif self.args.selection_policy == "causal_mass_adaptive":
                        buckets = tuple(
                            float(x)
                            for x in str(self.args.causal_mass_buckets).replace(";", ",").split(",")
                            if x.strip()
                        )
                        mask, complementary_info = causal_mass_adaptive_mask(
                            scores,
                            float(self.args.causal_mass_tau),
                            cam_np,
                            mode=str(self.args.causal_mass_mode),
                            bucket_keep_ratios=buckets,
                            mass_mode=str(self.args.causal_mass_score_mode),
                            mass_temperature=float(self.args.causal_mass_temperature),
                        )
                    else:
                        mask = topk_mask(scores, keep, cam_np, per_camera=True)
                    temporal_iou = -1.0
                    stream_id = ""
                    anchor_ms = 0.0
                    anchor_counts = {"semantic": 0, "motion": 0, "geometric": 0}
            selection_ms = (time.perf_counter() - sel0) * 1000.0
            norm, pruned_s, kept = self.model.run_pruned(prep, mask)
        actions = self.model.unnormalize(norm)
        total_ms = (time.perf_counter() - t0) * 1000.0
        overhead_ms = total_ms - prepare_ms - score_ms - selection_ms - (pruned_s * 1000.0)
        pruned_seq_tokens = int(full_seq_tokens - (prep.n_vis - kept))
        return {
            "actions": np.asarray(actions, dtype=np.float32).tolist(),
            "normalized_actions": np.asarray(norm, dtype=np.float32).tolist(),
            "info": {
                "method": self.args.method,
                "prune_rate": float(self.args.prune_rate),
                "keep_ratio": 1.0 - float(self.args.prune_rate),
                "kept_tokens": int(kept),
                "num_vis_tokens": int(prep.n_vis),
                "prepare_ms": prepare_ms,
                "score_ms": score_ms,
                "selection_ms": selection_ms,
                "anchor_ms": float(anchor_ms),
                "pruned_ms": pruned_s * 1000.0,
                "overhead_ms": overhead_ms,
                "total_server_ms": total_ms,
                "full_seq_tokens": full_seq_tokens,
                "pruned_seq_tokens": pruned_seq_tokens,
                "nonvisual_tokens": int(full_seq_tokens - prep.n_vis),
                "selection_policy": self.args.selection_policy,
                "enable_spatial": bool(self._selection_switches()[0]),
                "enable_temporal": bool(self._selection_switches()[1]),
                "enable_semantic_anchor": bool(self._selection_switches()[2]),
                "enable_motion_anchor": bool(self._selection_switches()[3]),
                "enable_geometric_anchor": bool(self._selection_switches()[4]),
                "view_min_budget_share": float(self.args.view_min_budget_share),
                "view_max_budget_share": float(self.args.view_max_budget_share),
                "causal_mass_tau": float(self.args.causal_mass_tau),
                "causal_mass_mode": str(self.args.causal_mass_mode),
                "causal_mass_buckets": str(self.args.causal_mass_buckets),
                "causal_mass_score_mode": str(self.args.causal_mass_score_mode),
                "causal_mass_temperature": float(self.args.causal_mass_temperature),
                "enable_redundancy": bool(self.args.enable_redundancy),
                "enable_view_complement": bool(self.args.enable_view_complement),
                "enable_causal_memory": bool(self.args.enable_causal_memory),
                "candidate_ratio": float(self.args.candidate_ratio),
                "redundancy_mode": str(self.args.redundancy_mode),
                "lambda_redundancy": float(self.args.lambda_redundancy),
                "density_top_r": int(self.args.density_top_r),
                "spatial_sigma": float(self.args.spatial_sigma),
                "lambda_view": float(self.args.lambda_view),
                "lambda_memory": float(self.args.lambda_memory),
                "memory_decay": float(self.args.memory_decay),
                "memory_neighbor_radius": float(self.args.memory_neighbor_radius),
                "min_tokens_per_view": int(self.args.min_tokens_per_view),
                "min_view_budget_share": float(self.args.min_view_budget_share),
                "conditional_spatial_threshold": float(self.args.conditional_spatial_threshold),
                "conditional_view_low": float(self.args.conditional_view_low),
                "conditional_view_high": float(self.args.conditional_view_high),
                "conditional_min_prune_for_safeguard": float(self.args.conditional_min_prune_for_safeguard),
                "conditional_min_prune_for_semantic": float(self.args.conditional_min_prune_for_semantic),
                "guarded_feature_similarity_threshold": float(self.args.guarded_feature_similarity_threshold),
                "guarded_temporal_iou_threshold": float(self.args.guarded_temporal_iou_threshold),
                "guarded_base_budget_policy": str(self.args.guarded_base_budget_policy),
                "risk_mode": str(self.args.risk_mode),
                "risk_head_checkpoint": str(self.args.risk_head_checkpoint or ""),
                "safeguard_head_checkpoint": str(self.args.safeguard_head_checkpoint or ""),
                "enable_learned_safeguard": bool(self.args.enable_learned_safeguard),
                "safeguard_min_wrist_share": float(self.args.safeguard_min_wrist_share),
                "safeguard_max_wrist_share": float(self.args.safeguard_max_wrist_share),
                "safeguard_max_repair_ratio": float(self.args.safeguard_max_repair_ratio),
                "risk_active_threshold": float(self.args.risk_active_threshold),
                "risk_score_margin_threshold": float(self.args.risk_score_margin_threshold),
                "risk_weight_concentration": float(self.args.risk_weight_concentration),
                "risk_weight_view": float(self.args.risk_weight_view),
                "risk_weight_semantic": float(self.args.risk_weight_semantic),
                "risk_weight_uncertainty": float(self.args.risk_weight_uncertainty),
                "risk_weight_similarity": float(self.args.risk_weight_similarity),
                "risk_bias": float(self.args.risk_bias),
                "risk_temperature": float(self.args.risk_temperature),
                "risk_scale_by_prune": bool(self.args.risk_scale_by_prune),
                "risk_prune_reference": float(self.args.risk_prune_reference),
                "risk_prune_power": float(self.args.risk_prune_power),
                "risk_module_active_threshold": float(self.args.risk_module_active_threshold),
                "guarded_tail_repair": bool(self.args.guarded_tail_repair),
                "tail_seed_ratio_low": float(self.args.tail_seed_ratio_low),
                "tail_seed_ratio_high": float(self.args.tail_seed_ratio_high),
                "tail_max_replace_low": float(self.args.tail_max_replace_low),
                "tail_max_replace_high": float(self.args.tail_max_replace_high),
                "hybrid_tail_repair": bool(self.args.hybrid_tail_repair),
                "hybrid_tail_seed_ratio_low": float(self.args.hybrid_tail_seed_ratio_low),
                "hybrid_tail_seed_ratio_high": float(self.args.hybrid_tail_seed_ratio_high),
                "hybrid_tail_max_replace_low": float(self.args.hybrid_tail_max_replace_low),
                "hybrid_tail_max_replace_high": float(self.args.hybrid_tail_max_replace_high),
                "enable_structure_repair": bool(self.args.enable_structure_repair),
                "structure_min_prune_rate": float(self.args.structure_min_prune_rate),
                "structure_seed_ratio_low": float(self.args.structure_seed_ratio_low),
                "structure_seed_ratio_high": float(self.args.structure_seed_ratio_high),
                "structure_max_replace_low": float(self.args.structure_max_replace_low),
                "structure_max_replace_high": float(self.args.structure_max_replace_high),
                "structure_neighbor_radius": int(self.args.structure_neighbor_radius),
                "structure_seed_top_ratio": float(self.args.structure_seed_top_ratio),
                "structure_context_weight": float(self.args.structure_context_weight),
                "structure_score_weight": float(self.args.structure_score_weight),
                "enable_phase_confidence_repair": bool(self.args.enable_phase_confidence_repair),
                "phase_min_prune_rate": float(self.args.phase_min_prune_rate),
                "phase_conf_low_threshold": float(self.args.phase_conf_low_threshold),
                "phase_conf_high_threshold": float(self.args.phase_conf_high_threshold),
                "phase_diversity_grid": int(self.args.phase_diversity_grid),
                "phase_candidate_pool_ratio": float(self.args.phase_candidate_pool_ratio),
                "phase_diversity_replace_low": float(self.args.phase_diversity_replace_low),
                "phase_diversity_replace_high": float(self.args.phase_diversity_replace_high),
                "phase_wrist_cam_id": int(self.args.phase_wrist_cam_id),
                "phase_wrist_min_approach": float(self.args.phase_wrist_min_approach),
                "phase_wrist_min_grasp": float(self.args.phase_wrist_min_grasp),
                "phase_wrist_min_transport": float(self.args.phase_wrist_min_transport),
                "phase_wrist_min_place": float(self.args.phase_wrist_min_place),
                "phase_wrist_max": float(self.args.phase_wrist_max),
                "iap_semantic_top_ratio": float(self.args.iap_semantic_top_ratio),
                "iap_motion_top_ratio": float(self.args.iap_motion_top_ratio),
                "iap_geometric_top_ratio": float(self.args.iap_geometric_top_ratio),
                "iap_iou_threshold": float(self.args.iap_iou_threshold),
                "iap_motion_decay": float(self.args.iap_motion_decay),
                "iap_min_view_share": float(self.args.iap_min_view_share),
                "iap_max_view_share": float(self.args.iap_max_view_share),
                "tf_temporal_gamma": float(self.args.tf_temporal_gamma),
                "tf_semantic_weight": float(self.args.tf_semantic_weight),
                "tf_action_weight": float(self.args.tf_action_weight),
                "tf_fastv_k": int(self.args.tf_fastv_k),
                "tf_vla_pruner_layer": int(self.args.tf_vla_pruner_layer),
                "tf_av_hist_w": int(self.args.tf_av_hist_w),
                "tf_lambda_redundancy": float(self.args.tf_lambda_redundancy),
                "tf_candidate_ratio": float(self.args.tf_candidate_ratio),
                "tf_static_similarity_threshold": float(self.args.tf_static_similarity_threshold),
                "tf_task_top_ratio": float(self.args.tf_task_top_ratio),
                "tf_dynamic_weight": float(self.args.tf_dynamic_weight),
                "tf_global_gamma": float(self.args.tf_global_gamma),
                "tf_global_weight": float(self.args.tf_global_weight),
                "tf_local_weight": float(self.args.tf_local_weight),
                "tf_geometry_weight": float(self.args.tf_geometry_weight),
                "tf_speed_threshold": float(self.args.tf_speed_threshold),
                "tf_speed_scale": float(self.args.tf_speed_scale),
                "tf_min_view_share": float(self.args.tf_min_view_share),
                "tf_max_view_share": float(self.args.tf_max_view_share),
                "complementary_info": complementary_info if "complementary_info" in locals() else {},
                "anchor_counts": anchor_counts,
                "temporal_iou": float(temporal_iou),
                "stream_id": stream_id,
            },
        }


def main():
    args = parse_args()
    policy = Policy(args)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/metadata":
                self._send(
                    200,
                    {
                        "method": args.method,
                        "prune_rate": args.prune_rate,
                        "checkpoint": policy.model.cfg.pretrained_checkpoint,
                        "selection_policy": args.selection_policy,
                        "enable_spatial": policy._selection_switches()[0],
                        "enable_temporal": policy._selection_switches()[1],
                        "enable_semantic_anchor": policy._selection_switches()[2],
                        "enable_motion_anchor": policy._selection_switches()[3],
                        "enable_geometric_anchor": policy._selection_switches()[4],
                        "spatial_alpha": args.spatial_alpha,
                        "local_window": args.local_window,
                        "seed_ratio": args.seed_ratio,
                        "ema_beta": args.ema_beta,
                        "persist_ratio": args.persist_ratio,
                        "semantic_anchor_ratio": args.semantic_anchor_ratio,
                        "motion_anchor_ratio": args.motion_anchor_ratio,
                        "geometric_anchor_ratio": args.geometric_anchor_ratio,
                        "semantic_iou_threshold": args.semantic_iou_threshold,
                        "causal_seed_ratio": args.causal_seed_ratio,
                        "view_min_budget_share": args.view_min_budget_share,
                        "view_max_budget_share": args.view_max_budget_share,
                        "enable_redundancy": args.enable_redundancy,
                        "enable_view_complement": args.enable_view_complement,
                        "enable_causal_memory": args.enable_causal_memory,
                        "candidate_ratio": args.candidate_ratio,
                        "redundancy_mode": args.redundancy_mode,
                        "lambda_redundancy": args.lambda_redundancy,
                        "density_top_r": args.density_top_r,
                        "spatial_sigma": args.spatial_sigma,
                        "lambda_view": args.lambda_view,
                        "lambda_memory": args.lambda_memory,
                        "memory_decay": args.memory_decay,
                        "memory_neighbor_radius": args.memory_neighbor_radius,
                        "min_tokens_per_view": args.min_tokens_per_view,
                        "min_view_budget_share": args.min_view_budget_share,
                        "conditional_spatial_threshold": args.conditional_spatial_threshold,
                        "conditional_view_low": args.conditional_view_low,
                        "conditional_view_high": args.conditional_view_high,
                        "conditional_min_prune_for_safeguard": args.conditional_min_prune_for_safeguard,
                        "conditional_min_prune_for_semantic": args.conditional_min_prune_for_semantic,
                        "guarded_feature_similarity_threshold": args.guarded_feature_similarity_threshold,
                        "guarded_temporal_iou_threshold": args.guarded_temporal_iou_threshold,
                        "guarded_base_budget_policy": args.guarded_base_budget_policy,
                        "risk_mode": args.risk_mode,
                        "risk_head_checkpoint": args.risk_head_checkpoint or "",
                        "safeguard_head_checkpoint": args.safeguard_head_checkpoint or "",
                        "enable_learned_safeguard": args.enable_learned_safeguard,
                        "safeguard_min_wrist_share": args.safeguard_min_wrist_share,
                        "safeguard_max_wrist_share": args.safeguard_max_wrist_share,
                        "safeguard_max_repair_ratio": args.safeguard_max_repair_ratio,
                        "risk_active_threshold": args.risk_active_threshold,
                        "risk_score_margin_threshold": args.risk_score_margin_threshold,
                        "risk_weight_concentration": args.risk_weight_concentration,
                        "risk_weight_view": args.risk_weight_view,
                        "risk_weight_semantic": args.risk_weight_semantic,
                        "risk_weight_uncertainty": args.risk_weight_uncertainty,
                        "risk_weight_similarity": args.risk_weight_similarity,
                        "risk_bias": args.risk_bias,
                        "risk_temperature": args.risk_temperature,
                        "risk_scale_by_prune": args.risk_scale_by_prune,
                        "risk_prune_reference": args.risk_prune_reference,
                        "risk_prune_power": args.risk_prune_power,
                        "risk_module_active_threshold": args.risk_module_active_threshold,
                        "guarded_tail_repair": args.guarded_tail_repair,
                        "tail_seed_ratio_low": args.tail_seed_ratio_low,
                        "tail_seed_ratio_high": args.tail_seed_ratio_high,
                        "tail_max_replace_low": args.tail_max_replace_low,
                        "tail_max_replace_high": args.tail_max_replace_high,
                        "hybrid_tail_repair": args.hybrid_tail_repair,
                        "hybrid_tail_seed_ratio_low": args.hybrid_tail_seed_ratio_low,
                        "hybrid_tail_seed_ratio_high": args.hybrid_tail_seed_ratio_high,
                        "hybrid_tail_max_replace_low": args.hybrid_tail_max_replace_low,
                        "hybrid_tail_max_replace_high": args.hybrid_tail_max_replace_high,
                        "enable_structure_repair": args.enable_structure_repair,
                        "structure_min_prune_rate": args.structure_min_prune_rate,
                        "structure_seed_ratio_low": args.structure_seed_ratio_low,
                        "structure_seed_ratio_high": args.structure_seed_ratio_high,
                        "structure_max_replace_low": args.structure_max_replace_low,
                        "structure_max_replace_high": args.structure_max_replace_high,
                        "structure_neighbor_radius": args.structure_neighbor_radius,
                        "structure_seed_top_ratio": args.structure_seed_top_ratio,
                        "structure_context_weight": args.structure_context_weight,
                        "structure_score_weight": args.structure_score_weight,
                        "enable_phase_confidence_repair": args.enable_phase_confidence_repair,
                        "phase_min_prune_rate": args.phase_min_prune_rate,
                        "phase_conf_low_threshold": args.phase_conf_low_threshold,
                        "phase_conf_high_threshold": args.phase_conf_high_threshold,
                        "phase_diversity_grid": args.phase_diversity_grid,
                        "phase_candidate_pool_ratio": args.phase_candidate_pool_ratio,
                        "phase_diversity_replace_low": args.phase_diversity_replace_low,
                        "phase_diversity_replace_high": args.phase_diversity_replace_high,
                        "phase_wrist_cam_id": args.phase_wrist_cam_id,
                        "phase_wrist_min_approach": args.phase_wrist_min_approach,
                        "phase_wrist_min_grasp": args.phase_wrist_min_grasp,
                        "phase_wrist_min_transport": args.phase_wrist_min_transport,
                        "phase_wrist_min_place": args.phase_wrist_min_place,
                        "phase_wrist_max": args.phase_wrist_max,
                        "iap_semantic_top_ratio": args.iap_semantic_top_ratio,
                        "iap_motion_top_ratio": args.iap_motion_top_ratio,
                        "iap_geometric_top_ratio": args.iap_geometric_top_ratio,
                        "iap_iou_threshold": args.iap_iou_threshold,
                        "iap_motion_decay": args.iap_motion_decay,
                        "iap_min_view_share": args.iap_min_view_share,
                        "iap_max_view_share": args.iap_max_view_share,
                        "tf_temporal_gamma": args.tf_temporal_gamma,
                        "tf_semantic_weight": args.tf_semantic_weight,
                        "tf_action_weight": args.tf_action_weight,
                        "tf_fastv_k": args.tf_fastv_k,
                        "tf_vla_pruner_layer": args.tf_vla_pruner_layer,
                        "tf_av_hist_w": args.tf_av_hist_w,
                        "tf_lambda_redundancy": args.tf_lambda_redundancy,
                        "tf_candidate_ratio": args.tf_candidate_ratio,
                        "tf_static_similarity_threshold": args.tf_static_similarity_threshold,
                        "tf_task_top_ratio": args.tf_task_top_ratio,
                        "tf_dynamic_weight": args.tf_dynamic_weight,
                        "tf_global_gamma": args.tf_global_gamma,
                        "tf_global_weight": args.tf_global_weight,
                        "tf_local_weight": args.tf_local_weight,
                        "tf_geometry_weight": args.tf_geometry_weight,
                        "tf_speed_threshold": args.tf_speed_threshold,
                        "tf_speed_scale": args.tf_speed_scale,
                        "tf_min_view_share": args.tf_min_view_share,
                        "tf_max_view_share": args.tf_max_view_share,
                    },
                )
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/act":
                self._send(404, {"error": "not found"})
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n).decode("utf-8"))
                self._send(200, policy.act(payload))
            except Exception as exc:
                self._send(500, {"error": str(exc)})

        def log_message(self, fmt, *args):
            return

    print(f"[SERVER] OpenVLA pruning policy on port {args.port}: method={args.method} prune={args.prune_rate}")
    ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
