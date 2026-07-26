#!/usr/bin/env python3
"""512-state oracle MSE for OpenVLA-OFT causal-pruning labels."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
import types
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.gate import load_checkpoint, make_gate_metadata
from causal_pruning.common.anchors import (
    AnchorState,
    causal_anchor_mask,
    geometric_anchor_scores,
    motion_anchor_scores,
    semantic_anchor_scores,
)
from causal_pruning.common.complementary_selector import (
    ComplementarySelectorConfig,
    ComplementarySelectorState,
    complementary_select_mask,
    mean_pairwise_cosine,
)
from causal_pruning.common.conditional_safeguards import (
    ConditionalSafeguardConfig,
    conditional_safeguard_mask,
)
from causal_pruning.common.guarded_selector import (
    GuardedSelectorConfig,
    guarded_select_mask,
)
from causal_pruning.common.risk import load_risk_head
from causal_pruning.common.masks import mse, random_mask, topk_mask
from causal_pruning.common.openvla_pruning_model import checkpoint_for_suite, OpenVLAPruningModel
from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes


def install_numpy_pickle_compat():
    """Read numpy-2.x pickles from the numpy-1.26 OpenVLA-OFT environment."""

    core_mod = types.ModuleType("numpy._core")
    core_mod.__dict__.update(np.core.__dict__)
    core_mod.__path__ = []  # make importlib treat numpy._core as a package
    setattr(np, "_core", core_mod)
    sys.modules["numpy._core"] = core_mod
    sys.modules["numpy._core.numeric"] = np.core.numeric
    sys.modules["numpy._core.multiarray"] = np.core.multiarray
    if hasattr(np.core, "umath"):
        sys.modules["numpy._core.umath"] = np.core.umath


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--label_dir", required=True)
    p.add_argument("--pretrained_checkpoint", default=None)
    p.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--num_states", type=int, default=512)
    p.add_argument("--keep_ratios", nargs="+", type=float, default=[0.5, 0.7, 0.8, 0.9])
    p.add_argument("--methods", nargs="+", default=["full", "gradient", "action_attention", "text_attention", "vl_semantic_attention", "random"])
    p.add_argument("--gate_checkpoint", default=None)
    p.add_argument("--candidate_ratio", type=float, default=2.0)
    p.add_argument("--lambda_redundancy", type=float, default=0.10)
    p.add_argument("--density_top_r", type=int, default=8)
    p.add_argument("--spatial_sigma", type=float, default=0.10)
    p.add_argument("--lambda_view", type=float, default=0.05)
    p.add_argument("--lambda_memory", type=float, default=0.10)
    p.add_argument("--memory_decay", type=float, default=0.80)
    p.add_argument("--memory_neighbor_radius", type=float, default=0.08)
    p.add_argument("--semantic_anchor_ratio", type=float, default=0.08)
    p.add_argument("--motion_anchor_ratio", type=float, default=0.05)
    p.add_argument("--geometric_anchor_ratio", type=float, default=0.05)
    p.add_argument("--semantic_bonus", type=float, default=0.03)
    p.add_argument("--motion_bonus", type=float, default=0.03)
    p.add_argument("--geometric_bonus", type=float, default=0.02)
    p.add_argument("--semantic_iou_threshold", type=float, default=-1.0)
    p.add_argument("--causal_seed_ratio", type=float, default=-1.0)
    p.add_argument("--min_tokens_per_view", type=int, default=-1)
    p.add_argument("--min_view_budget_share", type=float, default=0.20)
    p.add_argument("--view_max_budget_share", type=float, default=1.00)
    p.add_argument("--conditional_spatial_threshold", type=float, default=0.35)
    p.add_argument("--conditional_view_low", type=float, default=0.25)
    p.add_argument("--conditional_view_high", type=float, default=0.75)
    p.add_argument("--conditional_min_prune_for_safeguard", type=float, default=0.50)
    p.add_argument("--conditional_min_prune_for_semantic", type=float, default=0.90)
    p.add_argument(
        "--risk_mode",
        choices=["prune_rate", "evidence", "evidence_soft", "evidence_continuous", "learned"],
        default="prune_rate",
    )
    p.add_argument("--risk_head_checkpoint", default=None)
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
    p.add_argument("--output_dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--compute_action_token_drift", action="store_true")
    return p.parse_args()


def load_pickle(path):
    install_numpy_pickle_compat()
    with open(path, "rb") as f:
        return pickle.load(f)


def aggregate(rows):
    grouped = defaultdict(list)
    for r in rows:
        key = f"{r['suite']}/{r['method']}/keep_{float(r['requested_keep_ratio']):.2f}"
        grouped[key].append(r)
    out = {}
    for k, vals in grouped.items():
        out[k] = {
            "n": len(vals),
            "mse": float(np.mean([v["mse"] for v in vals])),
            "pruned_forward_s": float(np.mean([v["pruned_forward_s"] for v in vals])),
            "selection_s": float(np.mean([v.get("selection_s", 0.0) for v in vals])),
            "kept_tokens": float(np.mean([v["kept_tokens"] for v in vals])),
            "mean_selected_similarity": float(np.mean([v.get("mean_selected_similarity", 0.0) for v in vals])),
            "view0_tokens": float(np.mean([v.get("view_counts", {}).get("0", 0) for v in vals])),
            "view1_tokens": float(np.mean([v.get("view_counts", {}).get("1", 0) for v in vals])),
            "view0_ratio": float(np.mean([v.get("view_ratios", {}).get("0", 0.0) for v in vals])),
            "view1_ratio": float(np.mean([v.get("view_ratios", {}).get("1", 0.0) for v in vals])),
        }
    return out


def mask_diagnostics(mask: np.ndarray, cam_np: np.ndarray, token_features: torch.Tensor) -> dict:
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    cam_np = np.asarray(cam_np).reshape(-1)
    mask_t = torch.as_tensor(mask, device=token_features.device, dtype=torch.bool)
    counts = {}
    ratios = {}
    for cam in sorted(set(cam_np.tolist())):
        idx = cam_np == int(cam)
        count = int(mask[idx].sum())
        counts[str(int(cam))] = count
        ratios[str(int(cam))] = float(count / max(1, int(mask.sum())))
    return {
        "mean_selected_similarity": mean_pairwise_cosine(token_features[:, : mask.size], mask_t),
        "view_counts": counts,
        "view_ratios": ratios,
    }


def main():
    args = parse_args()
    risk_head = None
    if args.risk_head_checkpoint:
        risk_head, _ = load_risk_head(args.risk_head_checkpoint, device=args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    details_path = out_dir / "oracle_details.jsonl"
    gate = None
    if args.gate_checkpoint:
        gate, _ = load_checkpoint(args.gate_checkpoint, device=args.device)

    rows = []
    rng = np.random.default_rng(0)
    with open(details_path, "w", encoding="utf-8") as f:
        for suite in args.suites:
            records = load_pickle(Path(args.label_dir) / f"gradient_labels_{suite}.pkl")[: args.num_states]
            model = OpenVLAPruningModel(checkpoint_for_suite(suite, args.pretrained_checkpoint), suite=suite, device=args.device, dtype=args.dtype)
            by_episode = {}
            for state_idx, rec in enumerate(records):
                by_episode.setdefault(int(rec["episode_index"]), []).append((state_idx, rec))
            for recs in by_episode.values():
                recs.sort(key=lambda x: int(x[1]["step_index"]))
            _, _, ds = iter_rlds_episodes(args.data_dir, suite)
            pbar = tqdm(total=len(records), desc=f"{suite} oracle", dynamic_ncols=True)
            for ep_idx, episode in enumerate(ds):
                recs = by_episode.get(int(ep_idx))
                if not recs:
                    continue
                comp_states: dict[str, ComplementarySelectorState] = defaultdict(ComplementarySelectorState)
                anchor_states: dict[str, AnchorState] = defaultdict(AnchorState)
                steps = list(episode["steps"])
                for state_idx, rec in recs:
                    payload = extract_step_payload(steps[int(rec["step_index"])])
                    prep = model.prepare(payload["images"], payload["instruction"], payload["state"])
                    full_mask = np.ones(prep.n_vis, dtype=bool)
                    if args.compute_action_token_drift:
                        full_action, full_action_hidden, full_s, _ = model.run_pruned_with_hidden(prep, full_mask)
                    else:
                        full_action, full_s, _ = model.run_pruned(prep, full_mask)
                        full_action_hidden = None
                    pos, cam = make_gate_metadata(prep.n_vis, model.num_images, prep.projected_vision.device)
                    cam_np = cam.cpu().numpy()
                    score_map = {
                        "gradient": np.asarray(rec["causal_scores_log1p_sum_norm"], np.float32),
                        "action_attention": np.asarray(rec.get("action_attention_scores", np.zeros(prep.n_vis)), np.float32),
                        "text_attention": np.asarray(rec.get("text_attention_scores", np.zeros(prep.n_vis)), np.float32),
                        "vl_semantic_attention": np.asarray(rec.get("vl_semantic_attention_scores", np.zeros(prep.n_vis)), np.float32),
                    }
                    if gate is not None:
                        import torch

                        logits = gate(
                            prep.projected_vision[:, : prep.n_vis, :],
                            pos.unsqueeze(0),
                            cam.unsqueeze(0),
                            prep.instr_embed,
                            None if prep.proprio is None else torch.tensor(prep.proprio, device=prep.projected_vision.device).unsqueeze(0),
                        )
                        score_map["gate"] = logits.detach().float().cpu().numpy()[0]

                    for keep in args.keep_ratios:
                        for method in args.methods:
                            comp_info = {}
                            selection_t0 = time.perf_counter()
                            if method == "full":
                                mask = np.ones(prep.n_vis, dtype=bool)
                                selection_s = time.perf_counter() - selection_t0
                                pred, pruned_s, kept = full_action, full_s, prep.n_vis
                                pruned_action_hidden = full_action_hidden
                            elif method == "random":
                                mask = random_mask(prep.n_vis, keep, cam_np, rng)
                                selection_s = time.perf_counter() - selection_t0
                                if args.compute_action_token_drift:
                                    pred, pruned_action_hidden, pruned_s, kept = model.run_pruned_with_hidden(prep, mask)
                                else:
                                    pred, pruned_s, kept = model.run_pruned(prep, mask)
                                    pruned_action_hidden = None
                            elif method in {
                                "gate_mmr",
                                "gate_density",
                                "gate_spatial_nms",
                                "gate_view",
                                "gate_view_floor",
                                "gate_mmr_view",
                                "gate_mmr_view_floor",
                                "gate_mmr_view_mem",
                                "gate_density_view_floor",
                                "gate_spatial_view_floor",
                                "gate_conditional",
                                "gate_conditional_no_sem",
                                "gate_conditional_sem_only",
                                "gate_guarded",
                            }:
                                if "gate" not in score_map:
                                    continue
                                if method in {
                                    "gate_conditional",
                                    "gate_conditional_no_sem",
                                    "gate_conditional_sem_only",
                                    "gate_guarded",
                                }:
                                    sem_scores = semantic_anchor_scores(prep.projected_vision, prep.instr_embed, prep.n_vis)
                                    if method == "gate_guarded":
                                        guard_cfg = GuardedSelectorConfig(
                                            min_prune_rate_for_guard=float(args.conditional_min_prune_for_safeguard),
                                            min_prune_rate_for_semantic=float(args.conditional_min_prune_for_semantic),
                                            enable_view_budget=True,
                                            view_min_budget_share=float(args.min_view_budget_share),
                                            view_max_budget_share=float(args.view_max_budget_share),
                                            enable_redundancy=True,
                                            spatial_concentration_threshold=float(args.conditional_spatial_threshold),
                                            redundancy_mode="spatial_nms",
                                            candidate_ratio=float(args.candidate_ratio),
                                            lambda_redundancy=float(args.lambda_redundancy),
                                            density_top_r=int(args.density_top_r),
                                            spatial_sigma=float(args.spatial_sigma),
                                            enable_semantic_rescue=True,
                                            semantic_anchor_ratio=float(args.semantic_anchor_ratio),
                                            semantic_iou_threshold=float(args.semantic_iou_threshold),
                                            semantic_bonus=float(args.semantic_bonus),
                                            risk_mode=str(args.risk_mode),
                                            risk_active_threshold=float(args.risk_active_threshold),
                                            risk_score_margin_threshold=float(args.risk_score_margin_threshold),
                                            risk_weight_concentration=float(args.risk_weight_concentration),
                                            risk_weight_view=float(args.risk_weight_view),
                                            risk_weight_semantic=float(args.risk_weight_semantic),
                                            risk_weight_uncertainty=float(args.risk_weight_uncertainty),
                                            risk_weight_similarity=float(args.risk_weight_similarity),
                                            risk_bias=float(args.risk_bias),
                                            risk_temperature=float(args.risk_temperature),
                                            risk_scale_by_prune=bool(args.risk_scale_by_prune),
                                            risk_prune_reference=float(args.risk_prune_reference),
                                            risk_prune_power=float(args.risk_prune_power),
                                            risk_module_active_threshold=float(args.risk_module_active_threshold),
                                            enable_tail_repair=bool(args.guarded_tail_repair),
                                            tail_seed_ratio_low=float(args.tail_seed_ratio_low),
                                            tail_seed_ratio_high=float(args.tail_seed_ratio_high),
                                            tail_max_replace_low=float(args.tail_max_replace_low),
                                            tail_max_replace_high=float(args.tail_max_replace_high),
                                            enable_hybrid_tail_repair=bool(args.hybrid_tail_repair),
                                            hybrid_tail_seed_ratio_low=float(args.hybrid_tail_seed_ratio_low),
                                            hybrid_tail_seed_ratio_high=float(args.hybrid_tail_seed_ratio_high),
                                            hybrid_tail_max_replace_low=float(args.hybrid_tail_max_replace_low),
                                            hybrid_tail_max_replace_high=float(args.hybrid_tail_max_replace_high),
                                        )
                                        mask, comp_info = guarded_select_mask(
                                            prep.projected_vision[:, : prep.n_vis],
                                            torch.as_tensor(score_map["gate"], device=prep.projected_vision.device, dtype=torch.float32),
                                            keep,
                                            cam,
                                            positions=pos,
                                            semantic_scores=sem_scores,
                                            config=guard_cfg,
                                            risk_head=risk_head,
                                        )
                                    else:
                                        cond_cfg = ConditionalSafeguardConfig(
                                            enable_spatial_nms=method != "gate_conditional_sem_only",
                                            enable_view_safeguard=method != "gate_conditional_sem_only",
                                            enable_semantic_anchor=method != "gate_conditional_no_sem",
                                            min_prune_rate_for_safeguard=float(args.conditional_min_prune_for_safeguard),
                                            min_prune_rate_for_semantic=float(args.conditional_min_prune_for_semantic),
                                            spatial_concentration_threshold=float(args.conditional_spatial_threshold),
                                            view_mass_low=float(args.conditional_view_low),
                                            view_mass_high=float(args.conditional_view_high),
                                            min_view_budget_share=float(args.min_view_budget_share),
                                            max_view_budget_share=float(args.view_max_budget_share),
                                            semantic_anchor_ratio=float(args.semantic_anchor_ratio),
                                            semantic_iou_threshold=float(args.semantic_iou_threshold),
                                            semantic_bonus=float(args.semantic_bonus),
                                            redundancy_mode="spatial_nms",
                                            candidate_ratio=float(args.candidate_ratio),
                                            lambda_redundancy=float(args.lambda_redundancy),
                                            density_top_r=int(args.density_top_r),
                                            spatial_sigma=float(args.spatial_sigma),
                                        )
                                        mask, comp_info = conditional_safeguard_mask(
                                            prep.projected_vision[:, : prep.n_vis],
                                            torch.as_tensor(score_map["gate"], device=prep.projected_vision.device, dtype=torch.float32),
                                            keep,
                                            cam,
                                            positions=pos,
                                            semantic_scores=sem_scores,
                                            state=comp_states[method],
                                            reset=False,
                                            config=cond_cfg,
                                        )
                                    selection_s = time.perf_counter() - selection_t0
                                    if args.compute_action_token_drift:
                                        pred, pruned_action_hidden, pruned_s, kept = model.run_pruned_with_hidden(prep, mask)
                                    else:
                                        pred, pruned_s, kept = model.run_pruned(prep, mask)
                                        pruned_action_hidden = None
                                    diag = mask_diagnostics(mask, cam_np, prep.projected_vision[:, : prep.n_vis])
                                    row = {
                                        "suite": suite,
                                        "state_index": state_idx,
                                        "method": method,
                                        "requested_keep_ratio": float(keep),
                                        "mse": mse(pred, full_action),
                                        "full_forward_s": float(full_s),
                                        "pruned_forward_s": float(pruned_s),
                                        "selection_s": float(selection_s),
                                        "kept_tokens": int(kept),
                                        "keep_ratio_actual": float(kept / max(1, prep.n_vis)),
                                        "mean_selected_similarity": comp_info.get("mean_selected_similarity", diag["mean_selected_similarity"]),
                                        "view_counts": diag["view_counts"],
                                        "view_ratios": diag["view_ratios"],
                                        "conditional_info": {
                                            "trigger_spatial": bool(comp_info.get("trigger_spatial", False)),
                                            "trigger_view": bool(comp_info.get("trigger_view", False)),
                                            "trigger_semantic": bool(comp_info.get("trigger_semantic", False)),
                                            "trigger_redundancy": bool(comp_info.get("trigger_redundancy", False)),
                                            "guarded_active": bool(comp_info.get("active", False)),
                                            "spatial_concentration": float(comp_info.get("spatial_concentration", 0.0)),
                                            "base_spatial_concentration": float(comp_info.get("base_spatial_concentration", 0.0)),
                                            "guarded_spatial_concentration": float(comp_info.get("guarded_spatial_concentration", 0.0)),
                                            "semantic_iou": float(comp_info.get("semantic_iou", 1.0)),
                                            "tail_repair": bool(comp_info.get("tail_repair", False)),
                                            "tail_replaced": int(comp_info.get("tail_replaced", 0) or 0),
                                            "tail_replace_budget": int(comp_info.get("tail_replace_budget", 0) or 0),
                                            "tail_seed_ratio": float(comp_info.get("tail_seed_ratio", 0.0) or 0.0),
                                        },
                                    }
                                    if args.compute_action_token_drift and full_action_hidden is not None and pruned_action_hidden is not None:
                                        row["action_token_drift"] = float(np.linalg.norm(pruned_action_hidden - full_action_hidden))
                                        row["action_token_drift_mean"] = float(np.linalg.norm(pruned_action_hidden - full_action_hidden, axis=-1).mean())
                                    rows.append(row)
                                    f.write(json.dumps(row) + "\n")
                                    f.flush()
                                    continue
                                enable_mmr = method in {
                                    "gate_mmr",
                                    "gate_density",
                                    "gate_spatial_nms",
                                    "gate_mmr_view",
                                    "gate_mmr_view_floor",
                                    "gate_mmr_view_mem",
                                    "gate_density_view_floor",
                                    "gate_spatial_view_floor",
                                }
                                enable_view = method in {
                                    "gate_view",
                                    "gate_view_floor",
                                    "gate_mmr_view",
                                    "gate_mmr_view_floor",
                                    "gate_mmr_view_mem",
                                    "gate_density_view_floor",
                                    "gate_spatial_view_floor",
                                }
                                enable_mem = method == "gate_mmr_view_mem"
                                if "density" in method:
                                    redundancy_mode = "density"
                                elif "spatial" in method:
                                    redundancy_mode = "spatial_nms"
                                else:
                                    redundancy_mode = "greedy"
                                min_view_share = float(args.min_view_budget_share)
                                if method in {"gate_view_floor", "gate_density_view_floor", "gate_spatial_view_floor"}:
                                    min_view_share = max(min_view_share, 0.35)
                                comp_cfg = ComplementarySelectorConfig(
                                    enable_redundancy=enable_mmr,
                                    enable_view_complement=enable_view,
                                    enable_temporal_memory=enable_mem,
                                    redundancy_mode=redundancy_mode,
                                    candidate_ratio=float(args.candidate_ratio),
                                    lambda_redundancy=float(args.lambda_redundancy),
                                    density_top_r=int(args.density_top_r),
                                    spatial_sigma=float(args.spatial_sigma),
                                    lambda_view=float(args.lambda_view),
                                    lambda_memory=float(args.lambda_memory),
                                    memory_decay=float(args.memory_decay),
                                    memory_neighbor_radius=float(args.memory_neighbor_radius),
                                    min_tokens_per_view=int(args.min_tokens_per_view),
                                    min_view_budget_share=min_view_share,
                                )
                                state = comp_states[method] if enable_mem else None
                                mask, comp_info = complementary_select_mask(
                                    prep.projected_vision[:, : prep.n_vis],
                                    torch.as_tensor(score_map["gate"], device=prep.projected_vision.device, dtype=torch.float32),
                                    keep,
                                    cam,
                                    positions=pos,
                                    state=state,
                                    reset=False,
                                    config=comp_cfg,
                                )
                                selection_s = time.perf_counter() - selection_t0
                                if args.compute_action_token_drift:
                                    pred, pruned_action_hidden, pruned_s, kept = model.run_pruned_with_hidden(prep, mask)
                                else:
                                    pred, pruned_s, kept = model.run_pruned(prep, mask)
                                    pruned_action_hidden = None
                            elif method in {
                                "gate_semantic",
                                "gate_semantic_iou",
                                "gate_motion",
                                "gate_geometry",
                                "gate_sem_mot_geo",
                            }:
                                if "gate" not in score_map:
                                    continue
                                use_sem = method in {"gate_semantic", "gate_semantic_iou", "gate_sem_mot_geo"}
                                use_motion = method in {"gate_motion", "gate_sem_mot_geo"}
                                use_geo = method in {"gate_geometry", "gate_sem_mot_geo"}
                                sem_scores = (
                                    semantic_anchor_scores(prep.projected_vision, prep.instr_embed, prep.n_vis)
                                    if use_sem
                                    else None
                                )
                                motion_scores_np = (
                                    motion_anchor_scores(payload["images"], anchor_states[method], prep.n_vis)
                                    if use_motion
                                    else None
                                )
                                geo_scores = (
                                    geometric_anchor_scores(payload["images"], prep.n_vis)
                                    if use_geo
                                    else None
                                )
                                causal_seed = (
                                    float(args.causal_seed_ratio)
                                    if float(args.causal_seed_ratio) >= 0.0
                                    else None
                                )
                                mask, comp_info = causal_anchor_mask(
                                    score_map["gate"],
                                    keep,
                                    cam_np,
                                    semantic_scores=sem_scores,
                                    motion_scores=motion_scores_np,
                                    geometric_scores=geo_scores,
                                    semantic_ratio=float(args.semantic_anchor_ratio) if use_sem else 0.0,
                                    motion_ratio=float(args.motion_anchor_ratio) if use_motion else 0.0,
                                    geometric_ratio=float(args.geometric_anchor_ratio) if use_geo else 0.0,
                                    causal_seed_ratio=causal_seed,
                                    semantic_bonus=float(args.semantic_bonus),
                                    motion_bonus=float(args.motion_bonus),
                                    geometric_bonus=float(args.geometric_bonus),
                                    semantic_iou_threshold=float(args.semantic_iou_threshold)
                                    if method == "gate_semantic_iou"
                                    else -1.0,
                                    per_camera=True,
                                )
                                selection_s = time.perf_counter() - selection_t0
                                if args.compute_action_token_drift:
                                    pred, pruned_action_hidden, pruned_s, kept = model.run_pruned_with_hidden(prep, mask)
                                else:
                                    pred, pruned_s, kept = model.run_pruned(prep, mask)
                                    pruned_action_hidden = None
                            else:
                                if method not in score_map:
                                    continue
                                mask = topk_mask(score_map[method], keep, cam_np, per_camera=True)
                                selection_s = time.perf_counter() - selection_t0
                                if args.compute_action_token_drift:
                                    pred, pruned_action_hidden, pruned_s, kept = model.run_pruned_with_hidden(prep, mask)
                                else:
                                    pred, pruned_s, kept = model.run_pruned(prep, mask)
                                    pruned_action_hidden = None
                            diag = mask_diagnostics(mask, cam_np, prep.projected_vision[:, : prep.n_vis])
                            row = {
                                "suite": suite,
                                "state_index": state_idx,
                                "method": method,
                                "requested_keep_ratio": float(keep if method != "full" else 1.0),
                                "mse": mse(pred, full_action),
                                "full_forward_s": float(full_s),
                                "pruned_forward_s": float(pruned_s),
                                "selection_s": float(selection_s),
                                "kept_tokens": int(kept),
                                "keep_ratio_actual": float(kept / max(1, prep.n_vis)),
                                "mean_selected_similarity": diag["mean_selected_similarity"],
                                "view_counts": diag["view_counts"],
                                "view_ratios": diag["view_ratios"],
                            }
                            if args.compute_action_token_drift and full_action_hidden is not None and pruned_action_hidden is not None:
                                row["action_token_drift"] = float(np.linalg.norm(pruned_action_hidden - full_action_hidden))
                                row["action_token_drift_mean"] = float(np.linalg.norm(pruned_action_hidden - full_action_hidden, axis=-1).mean())
                            if comp_info:
                                row.update(
                                    {
                                        "mean_selected_similarity": comp_info.get("mean_selected_similarity", diag["mean_selected_similarity"]),
                                        "mean_selected_novelty": comp_info.get("mean_selected_novelty", 0.0),
                                        "mean_memory_bonus": comp_info.get("mean_memory_bonus", 0.0),
                                        "temporal_iou": comp_info.get("temporal_iou", -1.0),
                                        "view_budgets": comp_info.get("view_budgets", {}),
                                        "anchor_counts": {
                                            "semantic": int(comp_info.get("semantic", 0)),
                                            "motion": int(comp_info.get("motion", 0)),
                                            "geometric": int(comp_info.get("geometric", 0)),
                                        },
                                    }
                                )
                            rows.append(row)
                            f.write(json.dumps(row) + "\n")
                            f.flush()
                    pbar.update(1)
            pbar.close()
            del model
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
    summary = {"args": vars(args), "summary": aggregate(rows)}
    (out_dir / "oracle_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"summary: {out_dir / 'oracle_summary.json'}")


if __name__ == "__main__":
    main()
