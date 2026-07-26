#!/usr/bin/env python3
"""CogACT/SIMPLER motivation experiment with full-DDIM final-action gradients.

For each Fractal Google Robot frame, compute the unpruned final action, rank the
256 projected visual tokens, prune by Top-K, rerun the complete DDIM sampler,
and report MSE(A_pruned, A_full).  CogACT's action diffusion head is conditioned
on a single VLM cognition feature, so there is no native action-token -> visual
token attention map; the "Action Attn" baseline uses the self-action final
gradient proxy (V1) and records that source in the output metadata.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow_datasets as tfds
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
COGACT_ROOT = Path(os.environ.get("COGACT_ROOT", str(ROOT / "openvla-oft" / "CogACT")))
for path in (ROOT, COGACT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from vla import load_vla  # noqa: E402
from code_for_analysis.cogact_pruning.cogact_full_action_utils import (  # noqa: E402
    ProjectorHook,
    choose_task_group,
    ddim_final_action,
    encode_cognition,
    expert_chunk,
    full_action_scores,
    image_sha1,
    normalize_actions,
    prepare_inputs,
    rank_norm_np,
    stable_int_hash,
    task_candidates,
    token_positions_16x16,
)
from code_for_analysis.cogact_pruning.generate_cogact_fractal_task10k_labels_cache import (  # noqa: E402
    episode_success,
    frame_records,
    open_dataset,
    step_instruction,
)


PRUNE_RATES = (0.3, 0.5, 0.7, 0.9)
METHODS = ("ours", "action_attn", "text_attn", "random")
METHOD_LABELS = {
    "ours": "Ours",
    "action_attn": "Action Attn",
    "text_attn": "Text Attn",
    "random": "Random",
}
METHOD_COLORS = {
    "ours": "#b7dceb",
    "action_attn": "#fee6a3",
    "text_attn": "#bfe8cf",
    "random": "#f6c1d8",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", default=str(ROOT / "outputs/cogact_simpler/motivation_final_action_gradient"))
    p.add_argument("--ckpt", default="checkpoints/CogACT-Base/checkpoints/CogACT-Base.pt")
    p.add_argument("--tfds_builder_dir", default="data/fractal20220817_data")
    p.add_argument("--tfds_name", default="fractal20220817_data:0.1.0")
    p.add_argument("--tfds_data_dir", default="gs://gresearch/robotics")
    p.add_argument("--manifest_json", default="")
    p.add_argument("--max_episodes_scan", type=int, default=256)
    p.add_argument("--max_frames", type=int, default=16)
    p.add_argument("--uniform_frames", type=int, default=2)
    p.add_argument("--event_frames", type=int, default=1)
    p.add_argument("--ddim_steps", type=int, default=10)
    p.add_argument("--cfg_scale", type=float, default=1.5)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20260711)
    p.add_argument("--random_trials", type=int, default=3)
    p.add_argument("--require_success", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--success_source", choices=["aspects", "reward", "aspects_or_reward"], default="aspects_or_reward")
    p.add_argument("--allow_attention_fallback", action="store_true")
    p.add_argument("--skip_plots", action="store_true")
    return p.parse_args()


def atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def select_frames(args: argparse.Namespace) -> list[dict[str, Any]]:
    manifest_rows = []
    if args.manifest_json:
        obj = json.loads(Path(args.manifest_json).read_text(encoding="utf-8"))
        manifest_rows = obj.get("rows", obj if isinstance(obj, list) else [])
        manifest_rows = manifest_rows[: args.max_frames]
    manifest_by_ep = {int(r["episode_index"]): r for r in manifest_rows}

    ds_args = argparse.Namespace(
        tfds_builder_dir=args.tfds_builder_dir,
        tfds_name=args.tfds_name,
        tfds_data_dir=args.tfds_data_dir,
    )
    ds = open_dataset(ds_args)
    counts = defaultdict(int)
    frames: list[dict[str, Any]] = []
    scanned = 0
    for ep_idx, episode in enumerate(ds):
        if args.max_episodes_scan and scanned >= args.max_episodes_scan:
            break
        if manifest_by_ep and ep_idx not in manifest_by_ep:
            continue
        scanned += 1
        steps = list(episode["steps"].as_numpy_iterator())
        if not steps:
            continue
        if args.require_success and not episode_success(episode, steps, args.success_source):
            continue
        instruction = step_instruction(steps)
        if manifest_by_ep:
            group = str(manifest_by_ep[ep_idx]["task_group"])
        else:
            group = choose_task_group(task_candidates(instruction), counts)
            if group is None:
                continue
            counts[group] += 1
        sampled = frame_records(steps, args.uniform_frames, args.event_frames)
        for item in sampled:
            if len(frames) >= args.max_frames:
                break
            frames.append(
                {
                    "task_group": group,
                    "episode_index": int(ep_idx),
                    "frame_index": int(item.index),
                    "sampling_reason": item.reason,
                    "instruction": instruction,
                    "image": Image.fromarray(steps[int(item.index)]["observation"]["image"]),
                    "steps": steps,
                }
            )
        if len(frames) >= args.max_frames:
            break
    return frames


def same_noise(vla, cognition: torch.Tensor, seed: int) -> torch.Tensor:
    model_dtype = next(vla.action_model.net.parameters()).dtype
    gen = torch.Generator(device=cognition.device)
    gen.manual_seed(int(seed))
    return torch.randn(
        cognition.shape[0],
        vla.future_action_window_size + 1,
        vla.action_model.in_channels,
        device=cognition.device,
        dtype=model_dtype,
        generator=gen,
    )


@torch.no_grad()
def final_action_with_mask(vla, hook: ProjectorHook, image: Image.Image, instruction: str, keep_mask: np.ndarray | None, *, seed: int, ddim_steps: int, cfg_scale: float) -> np.ndarray:
    vla.zero_grad(set_to_none=True)
    hook.keep_mask = None if keep_mask is None else torch.as_tensor(keep_mask.astype(np.float32), device=vla.vlm.device)
    cognition = encode_cognition(vla, hook, image, instruction)
    noise = same_noise(vla, cognition, seed)
    action = ddim_final_action(vla, cognition, noise, ddim_steps=ddim_steps, cfg_scale=cfg_scale)
    hook.keep_mask = None
    return action.detach().float().cpu().numpy().astype(np.float32)


@torch.no_grad()
def text_attention_scores(vla, hook: ProjectorHook, image: Image.Image, instruction: str) -> np.ndarray:
    hook.keep_mask = None
    hook.tensor = None
    input_ids, pixel_values = prepare_inputs(vla, image, instruction)
    autocast_dtype = vla.vlm.llm_backbone.half_precision_dtype
    with torch.autocast("cuda", dtype=autocast_dtype, enabled=vla.vlm.enable_mixed_precision_training):
        out = vla.vlm(
            input_ids=input_ids,
            pixel_values=pixel_values,
            output_hidden_states=True,
            output_attentions=True,
            return_dict=True,
        )
    if hook.tensor is None:
        raise RuntimeError("projector hook did not capture visual tokens for text attention")
    n = int(hook.tensor.shape[1])
    attentions = getattr(out, "attentions", None)
    if not attentions:
        raise RuntimeError("VLM did not return attentions")
    attn = attentions[-1].detach().float()
    scores = attn.mean(dim=1)[0, -1, 1 : 1 + n].cpu().numpy().astype(np.float32)
    if scores.shape[0] != n:
        raise RuntimeError(f"text attention shape mismatch: {scores.shape}, expected {n}")
    return np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)


def topk_mask(scores: np.ndarray, keep_count: int) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    keep_count = int(np.clip(keep_count, 1, scores.size))
    idx = np.argpartition(-scores, keep_count - 1)[:keep_count]
    mask = np.zeros(scores.size, dtype=bool)
    mask[idx] = True
    return mask


def masked_mse(action: np.ndarray, expert: np.ndarray, valid: np.ndarray) -> float:
    action = np.asarray(action, dtype=np.float32)[0]
    expert = np.asarray(expert, dtype=np.float32)[: action.shape[0]]
    valid = np.asarray(valid, dtype=np.float32)[: action.shape[0], None]
    denom = max(float(valid.sum() * action.shape[-1]), 1.0)
    return float((((action - expert) ** 2) * valid).sum() / denom)


def render_overlay(image: Image.Image, scores: np.ndarray, keep: np.ndarray, title: str) -> Image.Image:
    base = image.convert("RGB").resize((224, 224))
    heat = rank_norm_np(scores).reshape(16, 16)
    heat_img = Image.fromarray(np.uint8(heat * 255), mode="L").resize((224, 224), Image.Resampling.NEAREST)
    color = Image.new("RGBA", (224, 224), (255, 64, 0, 0))
    color.putalpha(heat_img.point(lambda x: int(x * 0.55)))
    overlay = Image.alpha_composite(base.convert("RGBA"), color)
    draw = ImageDraw.Draw(overlay)
    cell = 224 / 16.0
    keep_grid = keep.reshape(16, 16)
    for y in range(16):
        for x in range(16):
            if keep_grid[y, x]:
                draw.rectangle([x * cell, y * cell, (x + 1) * cell - 1, (y + 1) * cell - 1], outline=(0, 255, 120, 230), width=2)
    canvas = Image.new("RGB", (224, 250), "white")
    canvas.paste(overlay.convert("RGB"), (0, 0))
    ImageDraw.Draw(canvas).text((6, 229), title, fill=(0, 0, 0))
    return canvas


def summarize_and_plot(rows: list[dict[str, Any]], out_dir: Path) -> None:
    df = pd.DataFrame(rows)
    summary = (
        df.groupby(["task_group", "method", "prune_rate"])
        .agg(mse_mean=("mse_consistency", "mean"), mse_std=("mse_consistency", "std"), mse_expert_mean=("mse_vs_expert", "mean"), n=("mse_consistency", "count"))
        .reset_index()
    )
    overall = (
        df.groupby(["method", "prune_rate"])
        .agg(mse_mean=("mse_consistency", "mean"), mse_std=("mse_consistency", "std"), mse_expert_mean=("mse_vs_expert", "mean"), n=("mse_consistency", "count"))
        .reset_index()
    )
    overall.insert(0, "task_group", "all")
    pd.concat([summary, overall], ignore_index=True).to_csv(out_dir / "summary.csv", index=False)

    plot_rows = []
    for group in ["all", *sorted(df["task_group"].unique())]:
        sub = df if group == "all" else df[df["task_group"] == group]
        for prune in PRUNE_RATES:
            ours = sub[(sub["method"] == "ours") & (sub["prune_rate"] == prune)]["mse_consistency"].mean()
            for method in METHODS:
                val = sub[(sub["method"] == method) & (sub["prune_rate"] == prune)]["mse_consistency"].mean()
                plot_rows.append({"task_group": group, "method": method, "prune_rate": prune, "mse_mean": val, "mse_ratio_vs_ours": val / max(float(ours), 1e-12)})
    plot_df = pd.DataFrame(plot_rows)
    plot_df.to_csv(out_dir / "plot_data.csv", index=False)

    for group in sorted(plot_df["task_group"].unique()):
        sub = plot_df[plot_df["task_group"] == group]
        x = np.arange(len(PRUNE_RATES))
        width = 0.19
        fig, ax = plt.subplots(figsize=(8.2, 4.4))
        for mi, method in enumerate(METHODS):
            vals = [float(sub[(sub["method"] == method) & (sub["prune_rate"] == pr)]["mse_ratio_vs_ours"].iloc[0]) for pr in PRUNE_RATES]
            bars = ax.bar(x + (mi - 1.5) * width, vals, width=width, color=METHOD_COLORS[method], label=METHOD_LABELS[method])
            for bar, val in zip(bars, vals, strict=True):
                ax.text(bar.get_x() + bar.get_width() / 2, val * 1.06, f"{val:.1f}x", ha="center", va="bottom", fontsize=8)
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{int(pr * 100)}%" for pr in PRUNE_RATES])
        ax.set_xlabel("Prune Rate")
        ax.set_ylabel("MSE ratio vs Ours (log)")
        ax.grid(axis="y", which="both", alpha=0.24)
        ax.legend(frameon=False, ncol=4, loc="upper left")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"{group}_mse_ratio_vs_ours.{ext}", dpi=300)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = select_frames(args)
    atomic_json(out_dir / "sample_manifest.json", {"num_frames": len(frames), "samples": [{k: v for k, v in f.items() if k not in {"image", "steps"}} for f in frames]})
    print(f"[SELECT] frames={len(frames)} -> {out_dir / 'sample_manifest.json'}", flush=True)
    if not frames:
        raise RuntimeError("No matching Fractal/SIMPLER frames found; need a fuller fractal20220817_data shard set or a non-empty manifest.")

    vla = load_vla(args.ckpt, load_for_training=False, action_model_type="DiT-B", future_action_window_size=15, action_dim=7)
    vla.vlm = vla.vlm.to(torch.bfloat16)
    vla = vla.to(args.device).eval()
    stats = vla.get_action_stats("fractal20220817_data")
    stats = stats["action"] if isinstance(stats, dict) and "action" in stats else stats
    hook = ProjectorHook(vla.vlm.projector)
    results: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []
    mask_dir = out_dir / "masks"
    started = time.time()
    try:
        for sample_id, frame in enumerate(frames):
            instruction = frame["instruction"]
            frame_idx = int(frame["frame_index"])
            seed = args.seed + stable_int_hash(f"{frame['task_group']}:{frame['episode_index']}:{frame_idx}")
            expert_raw, expert_valid = expert_chunk(frame["steps"], frame_idx, horizon=vla.future_action_window_size + 1)
            expert_norm = normalize_actions(expert_raw, stats)
            print(f"[SAMPLE {sample_id + 1}/{len(frames)}] {frame['task_group']} ep={frame['episode_index']} step={frame_idx}", flush=True)
            t0 = time.perf_counter()
            score = full_action_scores(vla, hook, frame["image"], instruction, expert_norm, expert_valid, ddim_steps=args.ddim_steps, cfg_scale=args.cfg_scale, seed=seed)
            if int(score.v1.shape[0]) != 256:
                raise RuntimeError(f"expected 256 CogACT visual tokens, got {score.v1.shape}")
            try:
                text_scores = rank_norm_np(text_attention_scores(vla, hook, frame["image"], instruction))
            except Exception as exc:
                if not args.allow_attention_fallback:
                    raise
                anomalies.append({"sample_id": sample_id, "stage": "text_attention", "error": repr(exc)})
                text_scores = np.ones(256, dtype=np.float32)
            base_scores = {
                "ours": rank_norm_np(score.v3mix),
                "action_attn": rank_norm_np(score.v1),
                "text_attn": text_scores,
            }
            full_action = score.action
            full_vs_expert = masked_mse(full_action, expert_norm, expert_valid)
            for method in METHODS:
                trial_count = args.random_trials if method == "random" else 1
                for trial in range(trial_count):
                    if method == "random":
                        scores = np.random.RandomState(seed + 17 + trial).rand(256).astype(np.float32)
                    else:
                        scores = base_scores[method]
                    for prune_rate in PRUNE_RATES:
                        keep_count = int(np.floor((1.0 - prune_rate) * 256))
                        keep = topk_mask(scores, keep_count)
                        eval_t0 = time.perf_counter()
                        pruned_action = final_action_with_mask(vla, hook, frame["image"], instruction, keep, seed=seed, ddim_steps=args.ddim_steps, cfg_scale=args.cfg_scale)
                        elapsed = time.perf_counter() - eval_t0
                        mse_cons = float(np.mean((pruned_action - full_action) ** 2))
                        mse_exp = masked_mse(pruned_action, expert_norm, expert_valid)
                        results.append(
                            {
                                "sample_id": sample_id,
                                "task_group": frame["task_group"],
                                "episode_index": int(frame["episode_index"]),
                                "frame_index": frame_idx,
                                "instruction": instruction,
                                "image_sha1": image_sha1(frame["image"]),
                                "method": method,
                                "method_source": "v3mix_full_final_gradient" if method == "ours" else ("v1_self_final_gradient_proxy" if method == "action_attn" else method),
                                "random_trial": trial,
                                "prune_rate": prune_rate,
                                "keep_count": int(keep.sum()),
                                "mse_consistency": mse_cons,
                                "mse_vs_expert": mse_exp,
                                "mse_full_vs_expert": full_vs_expert,
                                "score_elapsed_s": time.perf_counter() - t0,
                                "eval_elapsed_s": elapsed,
                                "ddim_steps": int(args.ddim_steps),
                                "num_visual_tokens": 256,
                            }
                        )
                        print(f"  {method:11s} prune={prune_rate:.0%} kept={int(keep.sum()):3d} mse={mse_cons:.6g}", flush=True)
                        if method == "ours" and trial == 0:
                            mask_path = mask_dir / frame["task_group"] / f"sample{sample_id:03d}_prune{int(prune_rate * 100):02d}.png"
                            mask_path.parent.mkdir(parents=True, exist_ok=True)
                            render_overlay(frame["image"], base_scores["ours"], keep, f"ours {int(prune_rate * 100)}% prune").save(mask_path)
            write_csv(out_dir / "results.csv", results)
    finally:
        hook.close()

    write_csv(out_dir / "results.csv", results)
    write_csv(out_dir / "anomaly_log.csv", anomalies)
    if results:
        summarize_and_plot(results, out_dir)
    atomic_json(
        out_dir / "run_summary.json",
        {
            "num_samples": len(frames),
            "num_result_rows": len(results),
            "elapsed_s": time.time() - started,
            "output_dir": str(out_dir),
            "action_attn_note": "CogACT diffusion head is conditioned on one cognition feature; action_attn uses V1 self-action final-gradient proxy.",
        },
    )
    print(f"[DONE] {out_dir}", flush=True)


if __name__ == "__main__":
    main()
