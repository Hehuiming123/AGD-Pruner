#!/usr/bin/env python3
"""CogACT SIMPLER Visual Matching masks from the trained single-view Gate."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image


STARVLA_ROOT = Path("..")
SIMPLER_ROOT = Path("sim_cogact")
COGACT_ROOT = STARVLA_ROOT / "openvla-oft" / "CogACT"

for path in (str(STARVLA_ROOT), str(COGACT_ROOT), str(SIMPLER_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from code_for_analysis.cogact_pruning.cogact_full_action_utils import (  # noqa: E402
    ProjectorHook,
    prepare_inputs,
    prompt_text_embedding,
    stable_int_hash,
    token_positions_16x16,
)
from code_for_analysis.cogact_pruning.train_cogact_gate_from_cache_singleview import (  # noqa: E402
    CogACTSingleViewGate,
)
from code_for_analysis.cogact_pruning.cogact_gate_pruned_policy import (  # noqa: E402
    spatial_diverse_keep_mask,
)
from code_for_analysis.cogact_pruning.visualize_simpler_vm_v1_masks import (  # noqa: E402
    iter_trials,
    pick_keyframes,
    pruning_mask,
    run_rollout,
    safe_filename,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/CogACT-Base/checkpoints/CogACT-Base.pt")
    p.add_argument("--gate_checkpoint", required=True)
    p.add_argument("--tasks", nargs="+", default=["pick", "move", "drawer", "apple"])
    p.add_argument("--rollouts_per_task", type=int, default=1)
    p.add_argument("--prune_rates", default="0.70,0.90")
    p.add_argument("--output_dir", default="../outputs/cogact_simpler/vm_gate_mask_visualizations")
    p.add_argument("--panel_size", type=int, default=256)
    p.add_argument("--mask_alpha", type=float, default=0.82)
    p.add_argument("--separator_width", type=int, default=3)
    p.add_argument("--lambda_redundancy", type=float, default=0.04)
    p.add_argument("--cfg_scale", type=float, default=1.5)
    p.add_argument("--base_seed", type=int, default=20260713)
    p.add_argument("--max_episode_steps_override", type=int, default=None)
    p.add_argument("--verbose_steps", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--simple_filenames", action="store_true")
    p.add_argument("--instruction_filter", default="", help="Only render frames whose instruction contains this text.")
    return p.parse_args()


def title_instruction(text: str) -> str:
    words = safe_filename(text, max_len=120).replace("_", " ").split()
    return " ".join(w[:1].upper() + w[1:] for w in words) or "Instruction"


def unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem, suffix = path.stem, path.suffix
    for i in range(2, 10000):
        candidate = path.with_name(f"{stem} {i:02d}{suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not find unique filename for {path}")


def render_tight_pair(image: np.ndarray | Image.Image, keep: np.ndarray, *, panel: int, sep: int, alpha: float) -> Image.Image:
    original = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
    if original.size != (panel, panel):
        original = original.resize((panel, panel), Image.Resampling.BICUBIC)
    masked = pruning_mask(original, keep, alpha)
    sep = max(1, int(sep))
    sheet = Image.new("RGB", (panel * 2 + sep, panel), (139, 0, 0))
    sheet.paste(original, (0, 0))
    sheet.paste(masked, (panel + sep, 0))
    return sheet


def pick_keyframes_from_indices(indices: list[int], count: int = 4) -> list[int]:
    if not indices:
        return []
    if len(indices) <= count:
        out = list(indices)
        while len(out) < count:
            out.append(out[-1])
        return out
    positions = np.linspace(0, len(indices) - 1, count)
    out: list[int] = []
    for p in positions:
        idx = indices[int(round(float(p)))]
        if idx not in out:
            out.append(idx)
    j = 0
    while len(out) < count and j < len(indices):
        if indices[j] not in out:
            out.append(indices[j])
        j += 1
    return sorted(out[:count])


def load_gate(path: str | Path, device: torch.device) -> CogACTSingleViewGate:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    train_args = ckpt.get("args", {})
    hidden_dim = int(train_args.get("hidden_dim", 512))
    dropout = float(train_args.get("dropout", 0.1))
    token_dim = int(train_args.get("token_dim", 4096))
    model = CogACTSingleViewGate(token_dim=token_dim, hidden_dim=hidden_dim, dropout=dropout).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model


@torch.no_grad()
def gate_scores_and_tokens(
    vla,
    hook: ProjectorHook,
    gate: CogACTSingleViewGate,
    image: np.ndarray,
    instruction: str,
) -> tuple[np.ndarray, torch.Tensor]:
    hook.keep_mask = None
    pil = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
    input_ids, pixel_values = prepare_inputs(vla, pil, instruction)
    del input_ids
    if isinstance(pixel_values, dict):
        patch_features = vla.vlm.vision_backbone(pixel_values)
    else:
        patch_features = vla.vlm.vision_backbone(pixel_values)
    projected = vla.vlm.projector(patch_features)
    token = projected.detach().float()
    if token.ndim == 2:
        token = token.unsqueeze(0)
    if token.shape[1] != 256:
        raise RuntimeError(f"Expected 256 CogACT visual tokens, got {token.shape[1]}")
    instr = prompt_text_embedding(vla, instruction).detach().float().unsqueeze(0)
    pos_np = token_positions_16x16(int(token.shape[1])).astype(np.float32)
    pos = torch.from_numpy(pos_np).to(device=token.device).unsqueeze(0)
    pred = gate(token.to(next(gate.parameters()).device), pos.to(next(gate.parameters()).device), instr.to(next(gate.parameters()).device))
    token_for_select = token.detach().float().to(next(gate.parameters()).device)
    scores = pred.detach().float().squeeze(0).cpu().numpy().astype(np.float32)
    del projected, instr, pos, pred
    torch.cuda.empty_cache()
    return scores, token_for_select


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    os.chdir(SIMPLER_ROOT)
    out_dir = Path(args.output_dir)
    images_dir = out_dir / "images"
    raw_dir = out_dir / "rollout_frames"
    images_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    prune_rates = [float(x) for x in args.prune_rates.split(",") if x.strip()]

    print(f"[load] CogACT checkpoint: {args.ckpt}", flush=True)
    print(f"[load] Gate checkpoint: {args.gate_checkpoint}", flush=True)
    from simpler_env.policies.sim_cogact import CogACTInference

    policy = CogACTInference(
        saved_model_path=args.ckpt,
        policy_setup="google_robot",
        action_scale=1.0,
        action_model_type="DiT-B",
        cfg_scale=float(args.cfg_scale),
        use_bf16=True,
    )
    hook = ProjectorHook(policy.vla.vlm.projector)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    gate = load_gate(args.gate_checkpoint, device)

    metadata: list[dict] = []
    rollouts: list[dict] = []
    try:
        for task in args.tasks:
            trials = iter_trials(task, args.ckpt, int(args.rollouts_per_task))
            for local_idx, (cfg, trial) in enumerate(trials):
                rollout_id = f"{task}_cfg{trial.config_index:03d}_trial{trial.trial_index:03d}_local{local_idx:02d}"
                print(f"[rollout] task={task} id={rollout_id} config={trial.config_name}", flush=True)
                t0 = time.time()
                rollout = run_rollout(
                    policy,
                    cfg,
                    trial,
                    verbose_steps=bool(args.verbose_steps),
                    max_episode_steps_override=args.max_episode_steps_override,
                )
                elapsed = time.time() - t0
                frames = rollout["images"]
                frame_instructions = rollout["frame_instructions"]
                instruction_filter = str(args.instruction_filter).strip().lower()
                if instruction_filter:
                    matching = [
                        i for i, ins in enumerate(frame_instructions)
                        if instruction_filter in str(ins).lower()
                    ]
                    keyframes = pick_keyframes_from_indices(matching)
                else:
                    keyframes = pick_keyframes(len(frames))
                rollouts.append(
                    {
                        "task": task,
                        "rollout_id": rollout_id,
                        "instruction": str(rollout["instruction"]),
                        "success": bool(rollout["success"]),
                        "truncated": bool(rollout["truncated"]),
                        "num_frames": len(frames),
                        "steps": int(rollout["steps"]),
                        "elapsed_s": round(elapsed, 3),
                        "keyframes": keyframes,
                        "instruction_filter": str(args.instruction_filter),
                        "config_name": trial.config_name,
                    }
                )
                print(
                    f"[rollout] done id={rollout_id} success={rollout['success']} "
                    f"frames={len(frames)} keyframes={keyframes} elapsed={elapsed:.1f}s",
                    flush=True,
                )
                if not keyframes:
                    print(f"[skip] id={rollout_id} no frames matched instruction_filter={args.instruction_filter!r}", flush=True)
                    write_csv(out_dir / "metadata.csv", metadata)
                    (out_dir / "rollouts.json").write_text(json.dumps(rollouts, indent=2) + "\n")
                    continue
                rollout_raw_dir = raw_dir / rollout_id
                rollout_raw_dir.mkdir(parents=True, exist_ok=True)

                for frame_idx in keyframes:
                    frame_instruction = str(frame_instructions[min(frame_idx, len(frame_instructions) - 1)])
                    instr_name = safe_filename(frame_instruction)
                    Image.fromarray(np.asarray(frames[frame_idx], dtype=np.uint8)).save(
                        rollout_raw_dir / f"{instr_name}__frame{frame_idx:04d}__original.png"
                    )
                    seed = args.base_seed + stable_int_hash(f"{rollout_id}:{frame_idx}:{frame_instruction}", modulo=10_000_000)
                    torch.manual_seed(int(seed))
                    t_score = time.time()
                    scores, token_for_select = gate_scores_and_tokens(policy.vla, hook, gate, frames[frame_idx], frame_instruction)
                    score_elapsed = time.time() - t_score
                    for prune_rate in prune_rates:
                        keep_count = max(1, int(np.floor((1.0 - float(prune_rate)) * scores.size)))
                        keep = spatial_diverse_keep_mask(
                            token_for_select,
                            torch.from_numpy(scores).to(token_for_select.device).view(1, -1),
                            keep_count,
                            lambda_redundancy=float(args.lambda_redundancy),
                        )
                        prune_pct = int(round(prune_rate * 100))
                        fig = render_tight_pair(
                            frames[frame_idx],
                            keep,
                            panel=int(args.panel_size),
                            sep=int(args.separator_width),
                            alpha=float(args.mask_alpha),
                        )
                        if args.simple_filenames:
                            save_path = images_dir / f"{title_instruction(frame_instruction)} Frame {frame_idx:04d}.png"
                            save_path = unique_path(save_path)
                        else:
                            save_path = images_dir / (
                                f"{instr_name}__{rollout_id}__frame{frame_idx:04d}"
                                f"__gate_prune{prune_pct:02d}.png"
                            )
                        fig.save(save_path, dpi=(300, 300))
                        metadata.append(
                            {
                                "task": task,
                                "rollout_id": rollout_id,
                                "instruction": frame_instruction,
                                "frame_index": int(frame_idx),
                                "prune_rate": float(prune_rate),
                                "keep_tokens": int(keep.sum()),
                                "num_tokens": int(keep.size),
                                "selection_policy": "single_view_global_topk_mmr",
                                "lambda_redundancy": float(args.lambda_redundancy),
                                "success": bool(rollout["success"]),
                                "score_elapsed_s": round(score_elapsed, 4),
                                "path": str(save_path),
                            }
                        )
                    print(f"[gate] id={rollout_id} frame={frame_idx} elapsed={score_elapsed:.3f}s", flush=True)
                write_csv(out_dir / "metadata.csv", metadata)
                (out_dir / "rollouts.json").write_text(json.dumps(rollouts, indent=2) + "\n")
                gc.collect()
    finally:
        hook.close()

    write_csv(out_dir / "metadata.csv", metadata)
    (out_dir / "rollouts.json").write_text(json.dumps(rollouts, indent=2) + "\n")
    print(f"[done] images={len(metadata)} dir={images_dir}", flush=True)


if __name__ == "__main__":
    main()
