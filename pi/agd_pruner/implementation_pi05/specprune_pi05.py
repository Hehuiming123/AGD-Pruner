#!/usr/bin/env python3
"""SpecPrune-VLA for PI0.5 — training-free action-aware self-speculative pruning.

Adapted from the SpecPrune-VLA paper to π0.5's high-level subtask + low-level
flow-matching action expert architecture.  The module does NOT train any model
and does NOT modify model weights.  It only removes visual tokens before the
Transformer forward and after selected early layers, making the remaining
layers and action expert genuinely faster.

Key principles (π0.5-specific):
  - High-level subtask inference: NOT pruned (conservative).
  - Low-level flow-matching: visual tokens are pruned, action/subtask/state
    tokens are never touched.
  - Multi-step denoising: visual selection is computed once on the first
    denoising step and reused for all subsequent steps.
  - Action-aware fine/coarse mode: gripper motion and translation velocity
    determine whether to keep more (fine manipulation) or fewer (coarse
    transport) visual tokens.
  - Per-view minimum budgets prevent any single camera from being deleted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ============================================================================
# Config
# ============================================================================

@dataclass
class SpecPrunePi05Config:
    """All parameters for SpecPrune-VLA on π0.5."""

    # ---- Master switches ----
    enabled: bool = True
    prune_high_level: bool = False
    prune_low_level: bool = True
    safe_high_level_keep_ratio: float = 0.80

    # ---- Low-level action expert pruning ----
    low_level_prune_ratio: float = 0.70
    target_visual_keep_ratio: float = 0.35
    fine_target_visual_keep_ratio: float = 0.45
    coarse_target_visual_keep_ratio: float = 0.28

    # ---- Layer schedule ----
    first_spec_layers: Tuple[int, ...] = (0, 1)
    static_prune_after_layer: int = 1
    dynamic_prune_start_layer: int = 4
    dynamic_prune_interval: int = 4
    dynamic_prune_drop_ratio: float = 0.10
    beta: float = 0.2  # EMA for dynamic scores

    # ---- Token budgets (absolute numbers, per-view) ----
    base_k_global: int = 30
    base_k_local: int = 24
    base_k_dynamic: int = 20
    preserve_per_view_min_tokens: int = 16
    preserve_wrist_min_tokens: int = 24
    preserve_forward_min_tokens: int = 24

    # ---- π0.5 multi-view ----
    camera_names: Tuple[str, ...] = ("forward", "wrist_left", "wrist_right", "exterior")
    low_level_camera_names: Tuple[str, ...] = ("forward", "wrist_left", "wrist_right")
    high_level_camera_names: Tuple[str, ...] = ("forward", "wrist_left", "wrist_right", "exterior")
    prefer_low_level_views: Tuple[str, ...] = ("forward", "wrist_left", "wrist_right")

    # ---- Action-aware mode detection ----
    trans_vel_threshold: float = 0.5
    rot_vel_threshold: float = 0.2
    gripper_change_threshold: float = 0.15
    z_motion_sensitive: bool = True

    # ---- Dynamic tokens ----
    sim_threshold_sim: float = 0.95
    sim_threshold_real: float = 0.80
    history_size: int = 4
    dynamic_reference_mode: str = "velocity_adaptive"

    # ---- Attention scores ----
    score_direction: str = "auto"
    score_targets: Tuple[str, ...] = ("action", "subtask", "text")
    action_score_weight: float = 1.0
    subtask_score_weight: float = 0.6
    text_score_weight: float = 0.4
    use_eager_attention_for_scores: bool = True
    output_attentions_only_for_prune_layers: bool = True

    # ---- Flow matching / denoising reuse ----
    reuse_selection_across_denoising_steps: bool = True
    recompute_selection_first_denoise_step_only: bool = True
    allow_dynamic_prune_inside_each_denoise: bool = False
    cache_visual_selection_per_control_step: bool = True

    # ---- Benchmark ----
    warmup_steps: int = 20
    benchmark_steps: int = 100
    report_cuda_sync_latency: bool = True
    report_action_mse: bool = True
    report_token_counts: bool = True


# ============================================================================
# State
# ============================================================================

@dataclass
class SpecPrunePi05State:
    """Per-episode state for caching selections across steps."""

    control_step_idx: int = 0
    denoise_step_idx: int = 0
    last_subtask_text: str = ""
    last_action_chunk: Optional[np.ndarray] = None
    prev_global_ids_per_view: Dict[str, np.ndarray] = field(default_factory=dict)
    prev_global_scores_per_view: Dict[str, np.ndarray] = field(default_factory=dict)
    prev_images_per_view: Dict[str, np.ndarray] = field(default_factory=dict)
    image_history_per_view: Dict[str, List[np.ndarray]] = field(default_factory=dict)
    current_selected_visual_ids: Optional[np.ndarray] = None
    current_selected_visual_scores: Optional[np.ndarray] = None
    current_token_layout: Optional[Dict[str, Any]] = None
    layer_confidence: Dict[int, float] = field(default_factory=dict)
    token_importance_scores: Optional[np.ndarray] = None
    current_mode: str = "fine"  # "fine" or "coarse"
    cached_selection_for_current_control_step: Optional[np.ndarray] = None
    cached_selection_valid: bool = False
    action_history: List[np.ndarray] = field(default_factory=list)

    def reset(self):
        """Reset state for a new episode."""
        self.control_step_idx = 0
        self.denoise_step_idx = 0
        self.prev_global_ids_per_view.clear()
        self.prev_global_scores_per_view.clear()
        self.image_history_per_view.clear()
        self.current_selected_visual_ids = None
        self.cached_selection_for_current_control_step = None
        self.cached_selection_valid = False
        self.action_history.clear()
        self.current_mode = "fine"


# ============================================================================
# Action-Aware Mode Controller
# ============================================================================

class ActionAwareController:
    """Determine fine vs coarse manipulation mode from action history."""

    def __init__(self, config: SpecPrunePi05Config):
        self.config = config

    def infer_mode(
        self,
        last_action_chunk: Optional[np.ndarray],
        robot_state: Optional[np.ndarray] = None,
        subtask: str = "",
    ) -> str:
        """Return 'fine' or 'coarse' based on recent action trajectory."""
        config = self.config

        # Default to fine if no history
        if last_action_chunk is None or len(last_action_chunk) < 2:
            return "fine"

        # Compute velocities from action chunk [H, action_dim]
        actions = np.asarray(last_action_chunk, dtype=np.float32)
        if actions.ndim == 1:
            actions = actions.reshape(-1, 7)  # [H, 7]: xyz, rot, gripper

        delta_xyz = np.diff(actions[:, :3], axis=0)  # [H-1, 3]
        delta_rot = np.diff(actions[:, 3:6], axis=0)
        delta_gripper = np.diff(actions[:, 6:7], axis=0)

        trans_vel = float(np.mean(np.linalg.norm(delta_xyz, axis=1)))
        rot_vel = float(np.mean(np.linalg.norm(delta_rot, axis=1)))
        gripper_change = float(np.mean(np.abs(delta_gripper)))
        delta_z = float(np.mean(delta_xyz[:, 2]))

        # Fine manipulation detection
        if trans_vel < config.trans_vel_threshold and rot_vel < config.rot_vel_threshold:
            return "fine"
        if gripper_change > config.gripper_change_threshold:
            return "fine"
        if config.z_motion_sensitive and delta_z < 0:
            return "fine"

        # Subtask keyword check
        fine_keywords = ["grasp", "pick", "place", "insert", "wipe", "open", "close", "hang", "pour", "push", "pull", "turn"]
        if any(kw in subtask.lower() for kw in fine_keywords):
            return "fine"

        return "coarse"


# ============================================================================
# Token Budget Calculator
# ============================================================================

def compute_visual_budget(
    total_visual_tokens: int,
    config: SpecPrunePi05Config,
    mode: str = "fine",
    num_views: int = 3,
) -> int:
    """Compute how many visual tokens to keep based on mode."""
    if mode == "fine":
        ratio = config.fine_target_visual_keep_ratio
    else:
        ratio = config.coarse_target_visual_keep_ratio

    target = max(
        config.preserve_per_view_min_tokens * num_views,
        int(total_visual_tokens * ratio),
    )
    target = min(target, total_visual_tokens)
    return target


# ============================================================================
# Per-View Budget Allocation
# ============================================================================

def allocate_per_view_budgets(
    total_budget: int,
    view_to_indices: Dict[str, np.ndarray],
    view_to_scores: Dict[str, np.ndarray],
    config: SpecPrunePi05Config,
) -> Dict[str, int]:
    """Allocate token budget across views with wrist/forward minimums."""
    budgets = {}
    remaining = total_budget

    # Give wrist and forward their minimums first
    priority_views = []
    other_views = []
    for view in view_to_indices:
        if "wrist" in view:
            priority_views.append(view)
        elif "forward" in view:
            priority_views.append(view)
        else:
            other_views.append(view)

    # Wrist minimum
    for view in priority_views:
        if "wrist" in view:
            budgets[view] = min(config.preserve_wrist_min_tokens, view_to_indices[view].shape[0])
            remaining -= budgets[view]
        elif "forward" in view:
            budgets[view] = min(config.preserve_forward_min_tokens, view_to_indices[view].shape[0])
            remaining -= budgets[view]

    # Proportional allocation for remaining budget
    total_mass = 0.0
    for view in view_to_indices:
        if view not in budgets:
            total_mass += float(np.maximum(view_to_scores.get(view, np.zeros(1)), 0.0).sum())

    if total_mass > 0 and remaining > 0:
        for view in view_to_indices:
            if view in budgets:
                continue
            mass = float(np.maximum(view_to_scores.get(view, np.zeros(1)), 0.0).sum())
            extra = int(remaining * mass / total_mass)
            budgets[view] = min(extra, view_to_indices[view].shape[0])

    # Floor: every view gets at least preserve_per_view_min_tokens
    for view in view_to_indices:
        budgets[view] = max(
            budgets.get(view, 0),
            min(config.preserve_per_view_min_tokens, view_to_indices[view].shape[0]),
        )

    # Cap at total_budget
    while sum(budgets.values()) > total_budget:
        max_view = max(budgets, key=budgets.get)
        if budgets[max_view] > config.preserve_per_view_min_tokens:
            budgets[max_view] -= 1
        else:
            break

    return budgets


# ============================================================================
# Visual Importance from Attention
# ============================================================================

def compute_visual_importance_from_attention(
    attention_weights: np.ndarray,
    visual_indices: np.ndarray,
    layout: Dict[str, Any],
    config: SpecPrunePi05Config,
) -> np.ndarray:
    """Compute visual token importance from multi-target attention.

    Args:
        attention_weights: [H, query_len, key_len] attention from a layer.
        visual_indices: [N_vis] indices of visual tokens in the sequence.
        layout: token layout metadata.
        config: specprune config.

    Returns:
        scores: [N_vis] importance scores for visual tokens.
    """
    attn = np.asarray(attention_weights, dtype=np.float32)
    if attn.ndim == 4:
        attn = attn.mean(axis=0)  # [query_len, key_len] — average heads

    scores = np.zeros(len(visual_indices), dtype=np.float32)
    weight_sum = 0.0

    # Action-to-image attention
    action_span = layout.get("action_span")
    if action_span is not None and config.action_score_weight > 0:
        action_attn = attn[action_span[0]:action_span[1], :]
        if action_attn.size > 0:
            action_to_vis = action_attn[:, visual_indices].mean(axis=0)
            action_to_vis = np.nan_to_num(action_to_vis, nan=0.0, posinf=0.0, neginf=0.0)
            scores += config.action_score_weight * action_to_vis
            weight_sum += config.action_score_weight

    # Subtask-to-image attention
    subtask_span = layout.get("subtask_span")
    if subtask_span is not None and config.subtask_score_weight > 0:
        subtask_attn = attn[subtask_span[0]:subtask_span[1], :]
        if subtask_attn.size > 0:
            subtask_to_vis = subtask_attn[:, visual_indices].mean(axis=0)
            subtask_to_vis = np.nan_to_num(subtask_to_vis, nan=0.0, posinf=0.0, neginf=0.0)
            scores += config.subtask_score_weight * subtask_to_vis
            weight_sum += config.subtask_score_weight

    # Text-to-image attention
    text_span = layout.get("text_span")
    if text_span is not None and config.text_score_weight > 0:
        text_attn = attn[text_span[0]:text_span[1], :]
        if text_attn.size > 0:
            text_to_vis = text_attn[:, visual_indices].mean(axis=0)
            text_to_vis = np.nan_to_num(text_to_vis, nan=0.0, posinf=0.0, neginf=0.0)
            scores += config.text_score_weight * text_to_vis
            weight_sum += config.text_score_weight

    # Fallback: use mean attention from all queries if no target-specific scores
    if weight_sum < 1e-6:
        all_to_vis = attn[:, visual_indices].mean(axis=0)
        scores = np.nan_to_num(all_to_vis, nan=0.0, posinf=0.0, neginf=0.0)
        weight_sum = 1.0

    scores = scores / max(weight_sum, 1e-6)

    # Normalize per view
    view_assignment = layout.get("view_assignment")
    if view_assignment is not None:
        for view_id in np.unique(view_assignment):
            mask = view_assignment == view_id
            if mask.sum() > 1:
                v = scores[mask]
                lo, hi = v.min(), v.max()
                if hi > lo:
                    scores[mask] = (v - lo) / (hi - lo)

    return scores


# ============================================================================
# Static Speculative Pruner
# ============================================================================

def static_speculative_prune(
    tokens: np.ndarray,
    masks: Dict[str, np.ndarray],
    layout: Dict[str, Any],
    local_scores: Dict[int, np.ndarray],
    images_per_view: Dict[str, np.ndarray],
    state: SpecPrunePi05State,
    config: SpecPrunePi05Config,
    mode: str = "fine",
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, Any]]:
    """Perform static self-speculative pruning after early layers.

    Returns:
        pruned_tokens, updated_masks, updated_layout
    """
    visual_indices = layout.get("visual_indices")
    if visual_indices is None or len(visual_indices) == 0:
        return tokens, masks, layout

    view_assignment = layout.get("view_assignment")
    n_vis = len(visual_indices)
    total_budget = compute_visual_budget(n_vis, config, mode)

    # Collect scores from first_spec_layers
    fused_scores = np.zeros(n_vis, dtype=np.float32)
    for layer_idx in config.first_spec_layers:
        if layer_idx in local_scores:
            fused_scores += np.asarray(local_scores[layer_idx], dtype=np.float32)

    if fused_scores.sum() < 1e-8:
        fused_scores = np.ones(n_vis, dtype=np.float32) / n_vis

    # Build per-view indices and scores
    view_to_indices = {}
    view_to_scores = {}
    if view_assignment is not None:
        for vid in np.unique(view_assignment):
            mask = view_assignment == vid
            view_to_indices[str(vid)] = visual_indices[mask]
            view_to_scores[str(vid)] = fused_scores[mask]

    if not view_to_indices:
        # Single-view fallback
        view_to_indices = {"all": visual_indices}
        view_to_scores = {"all": fused_scores}

    budgets = allocate_per_view_budgets(total_budget, view_to_indices, view_to_scores, config)

    # Select top-k per view
    selected_vis = []
    for view, idxs in view_to_indices.items():
        k = budgets.get(view, config.preserve_per_view_min_tokens)
        k = min(k, len(idxs))
        if k <= 0:
            continue
        scores = view_to_scores.get(view, np.ones(len(idxs)))
        top_k = np.argpartition(-scores, k - 1)[:k]
        selected_vis.append(idxs[top_k])

    if selected_vis:
        selected_vis = np.sort(np.concatenate(selected_vis))
    else:
        selected_vis = visual_indices[:total_budget]

    # Gather: non-visual + selected visual
    non_vis = layout.get("non_visual_indices", np.array([], dtype=np.int64))
    keep_indices = np.sort(np.concatenate([non_vis, selected_vis]))
    n_pre = tokens.shape[1] if tokens.ndim >= 2 else len(tokens)

    tokens = tokens[:, keep_indices, :] if tokens.ndim == 3 else tokens[keep_indices]
    if "attention_mask" in masks:
        masks["attention_mask"] = masks["attention_mask"][:, keep_indices]
        if masks["attention_mask"].ndim >= 3:
            masks["attention_mask"] = masks["attention_mask"][:, :, keep_indices]

    # Update layout
    layout["original_visual_indices"] = visual_indices
    layout["pruned_visual_indices"] = selected_vis
    layout["pre_prune_seq_len"] = n_pre
    layout["post_prune_seq_len"] = tokens.shape[1] if tokens.ndim >= 2 else len(tokens)

    state.current_selected_visual_ids = selected_vis
    state.cached_selection_for_current_control_step = selected_vis
    state.cached_selection_valid = True

    return tokens, masks, layout


# ============================================================================
# Dynamic Layer-Level Pruner
# ============================================================================

def dynamic_layer_prune(
    tokens: np.ndarray,
    masks: Dict[str, np.ndarray],
    layout: Dict[str, Any],
    attn: np.ndarray,
    state: SpecPrunePi05State,
    config: SpecPrunePi05Config,
    layer_idx: int,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, Any]]:
    """Drop lowest-scoring visual tokens at specified layers."""
    visual_indices = layout.get("pruned_visual_indices") or layout.get("visual_indices")
    if visual_indices is None or len(visual_indices) == 0:
        return tokens, masks, layout

    n_vis = len(visual_indices)
    n_drop = max(1, int(n_vis * config.dynamic_prune_drop_ratio))
    if n_drop <= 0 or n_vis <= config.preserve_per_view_min_tokens:
        return tokens, masks, layout

    # Compute importance from this layer's attention
    scores = compute_visual_importance_from_attention(
        attn, visual_indices, layout, config
    )

    # EMA update
    if state.token_importance_scores is not None and len(state.token_importance_scores) == n_vis:
        scores = (1.0 - config.beta) * state.token_importance_scores + config.beta * scores

    state.token_importance_scores = scores

    # Drop lowest
    keep = n_vis - n_drop
    top_k = np.argpartition(-scores, keep - 1)[:keep]
    kept_vis = visual_indices[top_k]

    non_vis = layout.get("non_visual_indices", np.array([], dtype=np.int64))
    keep_indices = np.sort(np.concatenate([non_vis, kept_vis]))

    tokens = tokens[:, keep_indices, :] if tokens.ndim == 3 else tokens[keep_indices]
    if "attention_mask" in masks:
        masks["attention_mask"] = masks["attention_mask"][:, keep_indices]
        if masks["attention_mask"].ndim >= 3:
            masks["attention_mask"] = masks["attention_mask"][:, :, keep_indices]

    layout["pruned_visual_indices"] = kept_vis
    layout["post_prune_seq_len"] = tokens.shape[1] if tokens.ndim >= 2 else len(tokens)
    state.current_selected_visual_ids = kept_vis

    return tokens, masks, layout


# ============================================================================
# Global Cache Update
# ============================================================================

def update_global_cache(
    attn: np.ndarray,
    layout: Dict[str, Any],
    state: SpecPrunePi05State,
    config: SpecPrunePi05Config,
) -> None:
    """Update per-view global prior from mid/late layer attention."""
    visual_indices = layout.get("pruned_visual_indices") or layout.get("visual_indices")
    if visual_indices is None:
        return

    view_assignment = layout.get("view_assignment")
    scores = compute_visual_importance_from_attention(attn, visual_indices, layout, config)

    if view_assignment is not None:
        for vid in np.unique(view_assignment):
            mask = view_assignment == vid
            view_scores = scores[mask]
            view_ids = visual_indices[mask]
            k = min(config.base_k_global, len(view_ids))
            if k > 0:
                top_k = np.argpartition(-view_scores, k - 1)[:k]
                state.prev_global_ids_per_view[str(vid)] = view_ids[top_k]
                state.prev_global_scores_per_view[str(vid)] = view_scores[top_k]


# ============================================================================
# Full SpecPrune Selector (compatible with existing eval pipeline)
# ============================================================================

@dataclass
class SpecPruneSelector:
    """Drop-in selector compatible with Pi05Selector interface."""

    config: SpecPrunePi05Config = field(default_factory=SpecPrunePi05Config)
    state: SpecPrunePi05State = field(default_factory=SpecPrunePi05State)
    controller: ActionAwareController = field(init=False)

    def __post_init__(self):
        self.controller = ActionAwareController(self.config)

    def reset_episode(self):
        self.state.reset()

    def select_visual_tokens(
        self,
        scores: Dict[int, np.ndarray],
        layout: Dict[str, Any],
        prune_rate: float,
        images_per_view: Optional[Dict[str, np.ndarray]] = None,
        last_action: Optional[np.ndarray] = None,
        subtask: str = "",
        is_first_denoise: bool = True,
    ) -> np.ndarray:
        """Main entry: return selected visual token indices."""
        if not self.config.enabled:
            return layout.get("visual_indices", np.array([], dtype=np.int64))

        visual_indices = layout.get("visual_indices")
        if visual_indices is None or len(visual_indices) == 0:
            return np.array([], dtype=np.int64)

        # Cache check: reuse selection across denoising steps
        if not is_first_denoise and self.config.reuse_selection_across_denoising_steps:
            if self.state.cached_selection_for_current_control_step is not None:
                return self.state.cached_selection_for_current_control_step

        # Infer mode
        mode = self.controller.infer_mode(last_action, subtask=subtask)
        self.state.current_mode = mode

        # Override config with prune_rate
        n_vis = len(visual_indices)
        config = self.config
        if prune_rate > 0:
            target_keep = max(config.preserve_per_view_min_tokens * 3, int(n_vis * (1.0 - prune_rate)))
            total_budget = min(target_keep, n_vis)
        else:
            total_budget = n_vis

        # Build fused scores from early layers
        fused_scores = np.zeros(n_vis, dtype=np.float32)
        for layer_idx in config.first_spec_layers:
            if layer_idx in scores:
                fused_scores += np.asarray(scores[layer_idx], dtype=np.float32)

        if fused_scores.sum() < 1e-8:
            # Uniform fallback with slight randomization
            fused_scores = np.random.uniform(0.9, 1.0, n_vis).astype(np.float32)

        # Add global prior bonus
        view_assignment = layout.get("view_assignment")
        if view_assignment is not None:
            for vid in np.unique(view_assignment):
                if str(vid) in self.state.prev_global_ids_per_view:
                    global_ids = self.state.prev_global_ids_per_view[str(vid)]
                    mask = view_assignment == vid
                    local_ids = visual_indices[mask]
                    # Boost scores for tokens that were important in previous step
                    for gid in global_ids:
                        matches = np.where(local_ids == gid)[0]
                        if len(matches) > 0:
                            fused_scores[mask][matches] += 0.3  # modest bonus

        # Per-view top-k
        view_to_indices = {}
        view_to_scores = {}
        if view_assignment is not None:
            for vid in np.unique(view_assignment):
                mask = view_assignment == vid
                view_to_indices[str(vid)] = visual_indices[mask]
                view_to_scores[str(vid)] = fused_scores[mask]

        if not view_to_indices:
            view_to_indices = {"all": visual_indices}
            view_to_scores = {"all": fused_scores}

        budgets = allocate_per_view_budgets(total_budget, view_to_indices, view_to_scores, config)

        selected = []
        for view, idxs in view_to_indices.items():
            k = budgets.get(view, config.preserve_per_view_min_tokens)
            k = min(k, len(idxs))
            if k <= 0:
                continue
            s = view_to_scores.get(view, np.ones(len(idxs)))
            top_k = np.argpartition(-s, k - 1)[:k]
            selected.append(idxs[top_k])

        if selected:
            result = np.sort(np.concatenate(selected))
        else:
            result = visual_indices[:total_budget]

        self.state.current_selected_visual_ids = result
        if self.config.cache_visual_selection_per_control_step:
            self.state.cached_selection_for_current_control_step = result
            self.state.cached_selection_valid = True

        return result
