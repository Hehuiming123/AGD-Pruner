#!/usr/bin/env python3
"""Train a lightweight Safeguard head from real pruned-action consistency.

This is the action-consistency version of the safeguard module.  The Gate is
kept frozen and still provides token-level action-gradient ranking.  For each
cached/RLDS state, we sample one keep ratio from a continuous range and several
candidate safeguard controls:

  [wrist_view_share, repair_ratio_norm, diversity_strength]

Each candidate is converted into a fixed-budget selector configuration, used to
produce a real visual-token mask, and evaluated with a real pruned OpenVLA-OFT
forward pass.  The candidate whose pruned action is closest to the expert/full
action becomes the supervision target for the tiny Safeguard MLP.

Because token selection is discrete top-k/gather, this script uses oracle
distillation rather than pretending the action loss is directly differentiable
through the selector.  The supervision is nevertheless selected by the real
action-consistency objective, not by hand-written mask aesthetics.
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
import time
import types
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.gate import load_checkpoint, make_gate_metadata, write_json
from causal_pruning.common.guarded_selector import GuardedSelectorConfig, guarded_select_mask
from causal_pruning.common.openvla_pruning_model import OpenVLAPruningModel, checkpoint_for_suite
from causal_pruning.common.risk import EvidenceRiskConfig, risk_feature_dict, risk_feature_vector
from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes
from causal_pruning.common.safeguard import SafeguardHead, SafeguardHeadConfig, save_safeguard_head
from causal_pruning.common.train_gate_streaming import append_jsonl, make_scheduler
from causal_pruning.common.masks import per_view_adaptive_mask


def install_numpy_pickle_compat() -> None:
    """Read numpy-2.x pickles from the numpy-1.26 OpenVLA-OFT environment."""

    core_mod = types.ModuleType("numpy._core")
    core_mod.__dict__.update(np.core.__dict__)
    core_mod.__path__ = []
    setattr(np, "_core", core_mod)
    sys.modules["numpy._core"] = core_mod
    sys.modules["numpy._core.numeric"] = np.core.numeric
    sys.modules["numpy._core.multiarray"] = np.core.multiarray
    if hasattr(np.core, "umath"):
        sys.modules["numpy._core.umath"] = np.core.umath


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--label_dir", required=True)
    p.add_argument("--gate_checkpoint", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--run_name", required=True)
    p.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--pretrained_checkpoint", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--seed", type=int, default=20260702)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max_samples_per_suite", type=int, default=32)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--warmup_ratio", type=float, default=0.04)
    p.add_argument("--hidden_dim", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--target", choices=["expert", "full", "closer"], default="expert")
    p.add_argument("--keep_min", type=float, default=0.10)
    p.add_argument("--keep_max", type=float, default=0.70)
    p.add_argument("--candidates_per_sample", type=int, default=6)
    p.add_argument("--view_min_budget_share", type=float, default=0.40)
    p.add_argument("--view_max_budget_share", type=float, default=0.60)
    p.add_argument("--safeguard_min_wrist_share", type=float, default=0.40)
    p.add_argument("--safeguard_max_wrist_share", type=float, default=0.60)
    p.add_argument("--max_repair_ratio", type=float, default=0.18)
    p.add_argument("--phase_progress_denominator", type=float, default=55.0)
    p.add_argument("--phase_gripper_delta_threshold", type=float, default=0.025)
    p.add_argument("--phase_eef_speed_threshold", type=float, default=0.015)
    p.add_argument("--log_every", type=int, default=1)
    p.add_argument("--save_every_epoch", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def load_pickle(path: Path):
    install_numpy_pickle_compat()
    with open(path, "rb") as f:
        return pickle.load(f)


def action_mse(pred: np.ndarray, target: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    m = min(pred.size, target.size)
    if m <= 0:
        return float("inf")
    return float(np.mean((pred.reshape(-1)[:m] - target.reshape(-1)[:m]) ** 2))


def choose_target_action(rec: dict, full_action: np.ndarray, target: str) -> np.ndarray:
    if target == "full":
        return np.asarray(rec.get("full_action", full_action), dtype=np.float32)
    if target == "expert":
        return np.asarray(rec.get("teacher_action", rec.get("expert_action_norm", full_action)), dtype=np.float32)
    expert = np.asarray(rec.get("teacher_action", rec.get("expert_action_norm", full_action)), dtype=np.float32)
    rec_full = np.asarray(rec.get("full_action", full_action), dtype=np.float32)
    # Use the closer of expert/full to avoid punishing a demonstrably good
    # policy action when demonstrations are noisy.
    return expert if action_mse(full_action, expert) <= action_mse(full_action, rec_full) else rec_full


def infer_phase_info(rec: dict, state: np.ndarray, prev_state: np.ndarray | None, args) -> dict:
    step = int(rec.get("step_index", 0))
    denom = max(1.0, float(args.phase_progress_denominator))
    progress = float(np.clip(step / denom, 0.0, 1.0))
    cur = np.asarray(state if state is not None else np.zeros(8), dtype=np.float32).reshape(-1)
    eef_speed = 0.0
    grip_delta = 0.0
    if prev_state is not None:
        prev = np.asarray(prev_state, dtype=np.float32).reshape(-1)
        m = min(3, cur.size, prev.size)
        if m > 0:
            eef_speed = float(np.linalg.norm(cur[:m] - prev[:m]))
        if cur.size and prev.size:
            grip_delta = float(abs(cur[-1] - prev[-1]))
    if progress < 0.22:
        phase = "approach"
    elif grip_delta >= float(args.phase_gripper_delta_threshold) or (
        progress < 0.48 and eef_speed <= float(args.phase_eef_speed_threshold)
    ):
        phase = "grasp"
    elif progress >= 0.68 or (progress >= 0.55 and grip_delta >= 0.5 * float(args.phase_gripper_delta_threshold)):
        phase = "place"
    else:
        phase = "transport"
    return {
        "phase": phase,
        "phase_step": step,
        "phase_progress": progress,
        "phase_eef_speed": eef_speed,
        "phase_gripper_delta": grip_delta,
        "semantic_profile": "neutral",
    }


def make_safeguard_features(
    *,
    scores: np.ndarray,
    base_mask: np.ndarray,
    cam_ids: np.ndarray,
    pos: torch.Tensor,
    token_features: torch.Tensor,
    keep: float,
    state: np.ndarray | None,
) -> torch.Tensor:
    pos_np = pos.detach().float().cpu().numpy()
    features = risk_feature_dict(
        scores,
        base_mask,
        cam_ids,
        pos_np,
        semantic_scores=None,
        token_features=token_features[0].detach().float(),
        config=EvidenceRiskConfig(active_threshold=0.0),
    )
    state_np = np.asarray(state if state is not None else np.zeros(8), dtype=np.float32).reshape(-1)
    if state_np.size < 8:
        state_np = np.pad(state_np, (0, 8 - state_np.size))
    state_np = np.tanh(state_np[:8]).astype(np.float32)
    return torch.cat(
        [
            risk_feature_vector(features),
            torch.tensor([float(keep), 1.0 - float(keep)], dtype=torch.float32),
            torch.tensor(state_np, dtype=torch.float32),
        ],
        dim=0,
    )


def config_from_controls(args, controls: np.ndarray) -> GuardedSelectorConfig:
    wrist = float(np.clip(controls[0], args.safeguard_min_wrist_share, args.safeguard_max_wrist_share))
    repair = float(np.clip(controls[1], 0.0, 1.0))
    diversity = float(np.clip(controls[2], 0.0, 1.0))
    repair_abs = repair * float(args.max_repair_ratio)
    diversity_abs = diversity * float(args.max_repair_ratio)
    return GuardedSelectorConfig(
        min_prune_rate_for_guard=0.0,
        min_prune_rate_for_semantic=1.0,
        enable_view_budget=True,
        view_min_budget_share=float(args.view_min_budget_share),
        view_max_budget_share=float(args.view_max_budget_share),
        enable_redundancy=True,
        enable_semantic_rescue=False,
        base_budget_policy="per_view_adaptive",
        risk_mode="prune_rate",
        enable_structure_repair=True,
        structure_min_prune_rate=0.0,
        structure_max_replace_low=repair_abs,
        structure_max_replace_high=repair_abs,
        enable_phase_confidence_repair=True,
        phase_min_prune_rate=0.0,
        phase_wrist_min_approach=wrist,
        phase_wrist_min_grasp=wrist,
        phase_wrist_min_transport=wrist,
        phase_wrist_min_place=wrist,
        phase_wrist_max=max(wrist, float(args.safeguard_max_wrist_share)),
        phase_diversity_replace_low=diversity_abs,
        phase_diversity_replace_high=diversity_abs,
    )


def select_mask_with_controls(
    *,
    prep,
    scores: np.ndarray,
    keep: float,
    cam,
    pos,
    controls: np.ndarray,
    phase_info: dict,
    args,
) -> tuple[np.ndarray, dict]:
    cfg = config_from_controls(args, controls)
    return guarded_select_mask(
        prep.projected_vision[:, : prep.n_vis],
        torch.as_tensor(scores, dtype=torch.float32, device=prep.projected_vision.device),
        keep,
        cam,
        positions=pos,
        semantic_scores=None,
        state=None,
        reset=False,
        config=cfg,
        risk_head=None,
        phase_info=phase_info,
    )


def candidate_controls(rng: np.random.Generator, args, count: int) -> list[np.ndarray]:
    out = [
        np.array([0.50, 0.00, 0.00], dtype=np.float32),
        np.array([0.50, 0.50, 0.50], dtype=np.float32),
        np.array([0.56, 0.80, 0.65], dtype=np.float32),
    ]
    for _ in range(max(0, int(count) - len(out))):
        out.append(
            np.array(
                [
                    rng.uniform(float(args.safeguard_min_wrist_share), float(args.safeguard_max_wrist_share)),
                    rng.uniform(0.0, 1.0),
                    rng.uniform(0.0, 1.0),
                ],
                dtype=np.float32,
            )
        )
    return out[: max(1, int(count))]


def selected_records(label_dir: Path, suite: str, max_samples: int, seed: int) -> list[dict]:
    records = load_pickle(label_dir / f"gradient_labels_{suite}.pkl")
    rng = random.Random(seed)
    if max_samples is not None and max_samples > 0 and len(records) > max_samples:
        idxs = sorted(rng.sample(range(len(records)), int(max_samples)))
        return [records[i] for i in idxs]
    return list(records)


def rlds_payloads_for_records(data_dir: str, suite: str, records: list[dict]) -> dict[tuple[int, int], dict]:
    needed: dict[int, set[int]] = defaultdict(set)
    for rec in records:
        needed[int(rec["episode_index"])].add(int(rec["step_index"]))
    out: dict[tuple[int, int], dict] = {}
    _, _, ds = iter_rlds_episodes(data_dir, suite)
    for ep_idx, episode in enumerate(ds):
        if ep_idx not in needed:
            continue
        steps = list(episode["steps"])
        for step_idx in sorted(needed[ep_idx]):
            if 0 <= step_idx < len(steps):
                out[(ep_idx, step_idx)] = extract_step_payload(steps[step_idx])
        if len(out) >= sum(len(v) for v in needed.values()):
            break
    return out


def train_one_epoch(head, opt, scheduler, rows, batch_size: int, device) -> float:
    if not rows:
        return float("nan")
    random.shuffle(rows)
    losses = []
    head.train()
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        x = torch.stack([r[0] for r in batch], dim=0).to(device=device, dtype=torch.float32)
        y = torch.stack([r[1] for r in batch], dim=0).to(device=device, dtype=torch.float32)
        pred = head(x)
        loss = torch.nn.functional.mse_loss(pred, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        scheduler.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else float("nan")


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.output_dir) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "args.json", vars(args))
    metrics_path = out_dir / "metrics.jsonl"
    oracle_path = out_dir / "oracle_rows.jsonl"
    metrics_path.write_text("", encoding="utf-8")
    oracle_path.write_text("", encoding="utf-8")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    gate, gate_ckpt = load_checkpoint(args.gate_checkpoint, device=device)
    gate.eval()
    for p in gate.parameters():
        p.requires_grad_(False)
    head = SafeguardHead(SafeguardHeadConfig(hidden_dim=args.hidden_dim, dropout=args.dropout)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))

    rows: list[tuple[torch.Tensor, torch.Tensor]] = []
    oracle_stats = []
    rng = np.random.default_rng(int(args.seed))
    label_dir = Path(args.label_dir)

    print("[action_consistency_safeguard] config=" + json.dumps(vars(args), ensure_ascii=False), flush=True)
    for suite in args.suites:
        recs = selected_records(label_dir, suite, args.max_samples_per_suite, args.seed + hash(suite) % 100000)
        payloads = rlds_payloads_for_records(args.data_dir, suite, recs)
        model = OpenVLAPruningModel(
            checkpoint_for_suite(suite, args.pretrained_checkpoint),
            suite=suite,
            device=args.device,
            dtype=args.dtype,
        )
        pos_cache = None
        cam_cache = None
        prev_state_by_ep: dict[int, np.ndarray] = {}
        for local_i, rec in enumerate(recs):
            key = (int(rec["episode_index"]), int(rec["step_index"]))
            payload = payloads.get(key)
            if payload is None:
                continue
            prep = model.prepare(payload["images"], payload["instruction"], payload["state"])
            if pos_cache is None or int(pos_cache.shape[0]) != prep.n_vis:
                pos_cache, cam_cache = make_gate_metadata(prep.n_vis, model.num_images, prep.projected_vision.device)
            assert cam_cache is not None
            cam_np = cam_cache.detach().cpu().numpy()
            with torch.no_grad():
                logits = gate(
                    prep.projected_vision[:, : prep.n_vis],
                    pos_cache.unsqueeze(0),
                    cam_cache.unsqueeze(0),
                    prep.instr_embed,
                    torch.tensor(prep.proprio, device=prep.projected_vision.device).reshape(1, -1)
                    if prep.proprio is not None
                    else None,
                )
            scores = logits.detach().float().cpu().numpy()[0]
            keep = float(rng.uniform(float(args.keep_min), float(args.keep_max)))
            base_mask = per_view_adaptive_mask(
                scores,
                keep,
                cam_np,
                min_budget_share=float(args.view_min_budget_share),
                max_budget_share=float(args.view_max_budget_share),
            )
            x = make_safeguard_features(
                scores=scores,
                base_mask=base_mask,
                cam_ids=cam_np,
                pos=pos_cache,
                token_features=prep.projected_vision[:, : prep.n_vis],
                keep=keep,
                state=prep.proprio,
            )

            full_action = np.asarray(rec.get("full_action"), dtype=np.float32)
            if full_action is None or full_action.size == 0:
                full_action, _, _ = model.run_pruned(prep, np.ones(prep.n_vis, dtype=bool))
            target_action = choose_target_action(rec, full_action, args.target)
            prev_state = prev_state_by_ep.get(int(rec["episode_index"]))
            phase_info = infer_phase_info(rec, prep.proprio, prev_state, args)
            if prep.proprio is not None:
                prev_state_by_ep[int(rec["episode_index"])] = np.asarray(prep.proprio, dtype=np.float32).copy()

            base_pred, _, _ = model.run_pruned(prep, base_mask)
            base_mse = action_mse(base_pred, target_action)
            best = {
                "mse": base_mse,
                "controls": np.array([0.50, 0.0, 0.0], dtype=np.float32),
                "kept": int(base_mask.sum()),
                "info": {"mode": "base"},
            }
            for controls in candidate_controls(rng, args, args.candidates_per_sample):
                mask, info = select_mask_with_controls(
                    prep=prep,
                    scores=scores,
                    keep=keep,
                    cam=cam_cache,
                    pos=pos_cache,
                    controls=controls,
                    phase_info=phase_info,
                    args=args,
                )
                pred, _, kept = model.run_pruned(prep, mask)
                m = action_mse(pred, target_action)
                if m < float(best["mse"]):
                    best = {"mse": m, "controls": controls.astype(np.float32), "kept": int(kept), "info": info}
            y = torch.tensor(best["controls"], dtype=torch.float32)
            rows.append((x, y))
            oracle_row = {
                "suite": suite,
                "episode_index": int(rec["episode_index"]),
                "step_index": int(rec["step_index"]),
                "keep": keep,
                "prune": 1.0 - keep,
                "target": args.target,
                "base_action_mse": float(base_mse),
                "oracle_action_mse": float(best["mse"]),
                "oracle_improvement": float(base_mse - float(best["mse"])),
                "oracle_controls": [float(v) for v in best["controls"].tolist()],
                "oracle_kept": int(best["kept"]),
                "phase": phase_info,
                "selector_info": best["info"],
            }
            oracle_stats.append(oracle_row)
            append_jsonl(oracle_path, oracle_row)
            if (local_i + 1) % max(1, args.log_every) == 0:
                print("[oracle_sample] " + json.dumps(oracle_row, ensure_ascii=False)[:1600], flush=True)
            if args.dry_run and len(rows) >= 1:
                break
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if args.dry_run and rows:
            break

    if not rows:
        raise RuntimeError("No oracle rows were generated; check label_dir/data_dir/suite selection.")
    steps = max(1, int(np.ceil(len(rows) / max(1, int(args.batch_size)))) * max(1, int(args.epochs)))
    scheduler = make_scheduler(opt, steps, float(args.warmup_ratio))
    best_loss = float("inf")
    history = []
    save_safeguard_head(out_dir / "init_safeguard.pt", head, opt, extra={"args": vars(args), "gate_checkpoint": args.gate_checkpoint})
    for epoch in range(1, int(args.epochs) + 1):
        loss = train_one_epoch(head, opt, scheduler, rows, int(args.batch_size), device)
        metrics = {
            "type": "epoch",
            "epoch": epoch,
            "train_rows": len(rows),
            "train_loss": float(loss),
            "oracle_base_mse": float(np.mean([r["base_action_mse"] for r in oracle_stats])),
            "oracle_best_mse": float(np.mean([r["oracle_action_mse"] for r in oracle_stats])),
            "oracle_mean_improvement": float(np.mean([r["oracle_improvement"] for r in oracle_stats])),
            "lr": float(opt.param_groups[0]["lr"]),
            "time_unix": time.time(),
        }
        history.append(metrics)
        append_jsonl(metrics_path, metrics)
        write_json(out_dir / "history.json", {"history": history})
        save_safeguard_head(
            out_dir / "last_safeguard.pt",
            head,
            opt,
            extra={
                "args": vars(args),
                "gate_checkpoint": args.gate_checkpoint,
                "gate_extra": gate_ckpt.get("extra", {}),
                "metrics": metrics,
                "training_objective": "action_consistency_oracle_distillation",
                "control_semantics": ["wrist_view_share", "repair_ratio_norm", "diversity_strength"],
            },
        )
        if loss < best_loss:
            best_loss = float(loss)
            save_safeguard_head(
                out_dir / "best_safeguard.pt",
                head,
                opt,
                extra={
                    "args": vars(args),
                    "gate_checkpoint": args.gate_checkpoint,
                    "gate_extra": gate_ckpt.get("extra", {}),
                    "metrics": metrics,
                    "training_objective": "action_consistency_oracle_distillation",
                    "control_semantics": ["wrist_view_share", "repair_ratio_norm", "diversity_strength"],
                },
            )
        print("[action_consistency_epoch] " + json.dumps(metrics, ensure_ascii=False), flush=True)
        if args.dry_run:
            break
    print(f"[action_consistency_done] checkpoints in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
