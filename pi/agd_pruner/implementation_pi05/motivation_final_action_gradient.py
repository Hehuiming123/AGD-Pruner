#!/usr/bin/env python3
"""PI0.5 final-action-gradient motivation experiment on LIBERO-RLDS caches.

This is the strict variant for the paper motivation figure:

* use real cached LIBERO global/wrist images, state and language;
* run the official 10-step PI0.5 Flow-Matching sampler;
* compute gradients from the final action chunk A_full, not from a local
  intermediate velocity field;
* compare physical pre-LLM Top-K gather for Ours, Action Attention,
  Text Attention and Random under identical inputs/noise.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "openpi" / "src", ROOT / "openvla-oft"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from openpi.models import model as model_lib  # noqa: E402
from openpi.policies import policy_config  # noqa: E402
from openpi.training import config as openpi_config  # noqa: E402

from code_for_analysis.pi05_pruning.openpi_adapter import (  # noqa: E402
    _apply_prellm_visual_mask,
    _linen_variables,
    embed_prefix_with_spans,
    genuine_action_attention_scores,
    genuine_text_attention_scores,
    make_attn_mask,
    sample_actions_from_prefix_tokens,
)

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
SUITE_ID = {"libero_spatial": 1, "libero_object": 2, "libero_goal": 3, "libero_10": 4}
PRUNE_RATES = (0.30, 0.50, 0.70, 0.90)
METHODS = ("ours", "action_attn", "text_attn", "random")
METHOD_LABELS = {
    "ours": "Ours",
    "action_attn": "Action Attn",
    "text_attn": "Text Attn",
    "random": "Random",
}
METHOD_COLORS = {
    "ours": "#2f8f5b",
    "action_attn": "#4c78a8",
    "text_attn": "#f2a541",
    "random": "#c44e52",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir",
        default=str(ROOT / "outputs/pi05_pruning/final_action_gradient_motivation"),
    )
    parser.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero")
    parser.add_argument("--obs_root", default=str(ROOT / "outputs/pi05_pruning/cache_pi05_stageaware"))
    parser.add_argument(
        "--action_root",
        default=str(ROOT / "outputs/pi05_pruning/stageaware_vjp_true_fm_20260627_0000/action_sidecars"),
    )
    parser.add_argument("--samples_per_suite", type=int, default=10)
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    parser.add_argument("--sample_start", type=int, default=0)
    parser.add_argument("--sample_end", type=int, default=0, help="Exclusive index after suite filtering; 0 means all")
    parser.add_argument("--manifest_json", default="", help="Optional preselected sample_manifest.json to bypass sample selection")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_steps", type=int, default=10)
    parser.add_argument("--test_one", action="store_true")
    parser.add_argument("--skip_plots", action="store_true")
    parser.add_argument("--skip_official_check", action="store_true")
    parser.add_argument("--allow_attention_fallback", action="store_true")
    parser.add_argument("--stop_after_scores", action="store_true")
    parser.add_argument("--attention_layer", type=int, default=2)
    return parser.parse_args()


def atomic_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def atomic_pickle(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def rank_normalize(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32)
    out = np.zeros_like(scores, dtype=np.float32)
    finite = np.isfinite(scores)
    idx = np.where(finite)[0]
    if idx.size <= 1:
        return out
    vals = scores[idx]
    order = np.argsort(np.argsort(vals, kind="stable"), kind="stable").astype(np.float32)
    out[idx] = order / max(float(idx.size - 1), 1.0)
    return out


def masked_mse(action: np.ndarray | jax.Array, expert: np.ndarray, valid: np.ndarray) -> float:
    arr = jnp.asarray(action)
    exp = jnp.asarray(expert, dtype=arr.dtype)[None, ...]
    mask = jnp.asarray(valid, dtype=arr.dtype)[None, :, None]
    denom = jnp.maximum(jnp.sum(mask) * arr.shape[-1], 1.0)
    return float(jnp.sum(jnp.square(arr - exp) * mask) / denom)


def build_observation(policy, obs_record: dict) -> model_lib.Observation:
    obs_dict = {
        "observation/image": np.asarray(obs_record["images"][0], dtype=np.uint8),
        "observation/wrist_image": np.asarray(obs_record["images"][1], dtype=np.uint8),
        "observation/state": np.asarray(obs_record["state"], dtype=np.float32),
        "prompt": str(obs_record["instruction"]),
    }
    sample = policy._input_transform(dict(obs_dict))
    batched = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], sample)
    return model_lib.Observation.from_dict(batched)


def load_paired_shard(obs_path: Path, action_path: Path) -> list[tuple[dict, dict]]:
    with obs_path.open("rb") as f:
        obs_rows = pickle.load(f)
    with action_path.open("rb") as f:
        action_rows = pickle.load(f)
    if len(obs_rows) != len(action_rows):
        raise RuntimeError(f"shard count mismatch: {obs_path}={len(obs_rows)} {action_path}={len(action_rows)}")
    pairs = []
    for obs, act in zip(obs_rows, action_rows, strict=True):
        if str(obs["suite"]) != str(act["suite"]):
            raise RuntimeError(f"suite mismatch in {obs_path.name}")
        if int(obs["episode_id"]) != int(act["episode_id"]) or int(obs["frame_index"]) != int(act["step_index"]):
            raise RuntimeError(f"obs/action order mismatch in {obs_path.name}")
        pairs.append((obs, act))
    return pairs


def select_samples(args: argparse.Namespace) -> list[dict]:
    rng = np.random.RandomState(args.seed)
    selected = []
    for suite in tuple(args.suites):
        obs_dir = Path(args.obs_root) / suite
        action_dir = Path(args.action_root) / suite
        manifest_path = Path(args.obs_root) / f"manifest_{suite}.jsonl"
        action_summary_path = action_dir / "summary.json"
        if not manifest_path.exists():
            raise FileNotFoundError(manifest_path)
        if not action_summary_path.exists():
            raise FileNotFoundError(action_summary_path)
        action_summary = json.loads(action_summary_path.read_text(encoding="utf-8"))
        shard_size = int(action_summary.get("shard_size", 500))
        candidates = []
        with manifest_path.open("r", encoding="utf-8") as f:
            for global_idx, line in enumerate(f):
                if not line.strip():
                    continue
                meta = json.loads(line)
                shard_id = global_idx // shard_size
                local_idx = global_idx % shard_size
                obs_path = obs_dir / f"obs_shard_{shard_id:04d}.pkl"
                action_path = action_dir / f"action_shard_{shard_id:04d}.pkl"
                if not obs_path.exists() or not action_path.exists():
                    continue
                episode_id = int(meta["episode_id"])
                step_index = int(meta["frame_index"])
                dataset_index = int(SUITE_ID[suite] * 1_000_000_000 + episode_id * 10_000 + step_index)
                candidates.append(
                    {
                        "suite": suite,
                        "global_index": int(global_idx),
                        "obs_path": str(obs_path),
                        "action_path": str(action_path),
                        "local_index": int(local_idx),
                        "episode_id": episode_id,
                        "step_index": step_index,
                        "instruction": str(meta.get("instruction", "")),
                        "sampling_reason": str(meta.get("sampling_reason", "unknown")),
                        "dataset_index": dataset_index,
                        "noise_seed": int(args.seed * 1_000_003 + dataset_index % 1_000_003),
                    }
                )
        if len(candidates) < args.samples_per_suite:
            raise RuntimeError(f"{suite}: only {len(candidates)} paired samples")
        order = rng.permutation(len(candidates))
        suite_samples = []
        for idx in order:
            cand = candidates[int(idx)]
            obs_record, action_record = load_selected_record(cand)
            if int(action_record["dataset_index"]) != int(cand["dataset_index"]):
                raise RuntimeError(f"dataset_index mismatch for {suite} global_index={cand['global_index']}")
            cand["instruction"] = str(obs_record["instruction"])
            suite_samples.append(cand)
            if len(suite_samples) >= args.samples_per_suite:
                break
        suite_samples.sort(key=lambda r: (r["episode_id"], r["step_index"]))
        selected.extend(suite_samples)
    if args.test_one:
        selected = selected[:1]
    if args.sample_start or args.sample_end:
        end = int(args.sample_end) if int(args.sample_end) > 0 else None
        selected = selected[int(args.sample_start) : end]
    return selected


def load_selected_record(row: dict) -> tuple[dict, dict]:
    pairs = load_paired_shard(Path(row["obs_path"]), Path(row["action_path"]))
    return pairs[int(row["local_index"])]


def differentiable_sample_from_prefix(
    model,
    observation: model_lib.Observation,
    prefix_tokens,
    prefix_mask,
    prefix_ar_mask,
    noise,
    *,
    num_steps: int,
):
    """Static-unrolled PI0.5 sampler, equivalent to sample_actions forward pass.

    The official implementation uses lax.while_loop.  This fixed Python unroll
    preserves reverse-mode gradients through all denoising steps.
    """

    dt = -1.0 / float(num_steps)
    batch_size = observation.state.shape[0]
    variables = _linen_variables(model.PaliGemma.llm)
    module = model.PaliGemma.llm.module
    action_kernel = jnp.asarray(model.action_out_proj.kernel.value)
    action_bias = jnp.asarray(model.action_out_proj.bias.value)
    def step_fn(x_t, time_value):
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(
            observation, x_t, jnp.broadcast_to(time_value, batch_size)
        )
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        prefix_out, suffix_out = module.apply(
            variables,
            [prefix_tokens, suffix_tokens],
            mask=make_attn_mask(input_mask, ar_mask),
            positions=positions,
            adarms_cond=[None, adarms_cond],
        )[0]
        del prefix_out
        action_hidden = suffix_out[:, -model.action_horizon :]
        v_t = jnp.einsum("btd,df->btf", action_hidden, action_kernel) + action_bias
        return x_t + dt * v_t

    checked_step = jax.checkpoint(step_fn)
    times = jnp.asarray(1.0 + dt * jnp.arange(int(num_steps)), dtype=jnp.float32)

    def scan_step(x_t, time_value):
        return checked_step(x_t, time_value), None

    x_t, _ = jax.lax.scan(scan_step, noise, times)
    return x_t


def final_action_losses(model, observation, prefix, noise, expert, valid, *, num_steps: int):
    expert_j = jnp.asarray(expert, dtype=noise.dtype)[None, ...]
    valid_j = jnp.asarray(valid, dtype=noise.dtype)[None, :, None]

    def sample(pt):
        return differentiable_sample_from_prefix(
            model,
            observation,
            pt,
            prefix.mask,
            prefix.ar_mask,
            noise,
            num_steps=num_steps,
        )

    def self_loss(pt):
        action = sample(pt)
        return jnp.mean(jnp.square(action)), action

    def res_loss(pt):
        action = sample(pt)
        denom = jnp.maximum(jnp.sum(valid_j) * action.shape[-1], 1.0)
        loss = jnp.sum(jnp.square(action - expert_j) * valid_j) / denom
        return loss, action

    return sample, self_loss, res_loss


def compute_final_action_scores(model, observation, prefix, noise, expert, valid, *, num_steps: int) -> dict:
    sample_fn, _, _ = final_action_losses(
        model, observation, prefix, noise, expert, valid, num_steps=num_steps
    )
    expert_j = jnp.asarray(expert, dtype=noise.dtype)[None, ...]
    valid_j = jnp.asarray(valid, dtype=noise.dtype)[None, :, None]

    def objective_vec(pt):
        action = sample_fn(pt)
        self_value = jnp.mean(jnp.square(action))
        denom = jnp.maximum(jnp.sum(valid_j) * action.shape[-1], 1.0)
        res_value = jnp.sum(jnp.square(action - expert_j) * valid_j) / denom
        return jnp.stack([self_value, res_value])

    @jax.jit
    def score_kernel(pt):
        values, pullback = jax.vjp(objective_vec, pt)
        grad_self = pullback(jnp.asarray([1.0, 0.0], dtype=jnp.float32))[0]
        grad_res = pullback(jnp.asarray([0.0, 1.0], dtype=jnp.float32))[0]
        action = sample_fn(pt)
        return action, values, grad_self, grad_res

    action, values, grad_self, grad_res = score_kernel(prefix.tokens)
    self_value = values[0]
    res_value = values[1]

    visual_indices = np.asarray(prefix.spans.visual_indices, dtype=np.int32)
    valid_visual = np.asarray(jax.device_get(prefix.visual_valid_mask[0]), dtype=bool)
    g_self = np.asarray(jax.device_get(grad_self), dtype=np.float32)[0, visual_indices, :]
    g_res = np.asarray(jax.device_get(grad_res), dtype=np.float32)[0, visual_indices, :]
    s_self_all = np.sum(np.square(g_self), axis=-1)
    s_res_all = np.sum(np.square(g_res), axis=-1)
    s_self = s_self_all[valid_visual]
    s_res = s_res_all[valid_visual]
    ours = rank_normalize(s_self) + rank_normalize(s_res)

    return {
        "A_full": np.asarray(jax.device_get(action), dtype=np.float32),
        "s_self_all": s_self_all.astype(np.float32),
        "s_res_all": s_res_all.astype(np.float32),
        "s_self": s_self.astype(np.float32),
        "s_res": s_res.astype(np.float32),
        "ours": ours.astype(np.float32),
        "self_loss": float(jax.device_get(self_value)),
        "res_loss": float(jax.device_get(res_value)),
        "grad_self_sum": float(np.sum(s_self)),
        "grad_res_sum": float(np.sum(s_res)),
    }


def choose_keep_indices(prefix, scores: np.ndarray, keep_ratio: float) -> tuple[np.ndarray, np.ndarray]:
    visual_indices = np.asarray(prefix.spans.visual_indices, dtype=np.int32)
    valid_visual = np.asarray(jax.device_get(prefix.visual_valid_mask[0]), dtype=bool)
    valid_positions = np.where(valid_visual)[0]
    n_valid = valid_positions.size
    keep_n = max(1, int(math.ceil(n_valid * float(keep_ratio))))
    top_local = np.argpartition(-np.asarray(scores, dtype=np.float32), keep_n - 1)[:keep_n]
    keep_visual = np.zeros(visual_indices.size, dtype=bool)
    keep_visual[valid_positions[top_local]] = True
    _, _, _, keep_idx = _apply_prellm_visual_mask(prefix, keep_visual)
    return np.asarray(keep_idx, dtype=np.int32), keep_visual


def save_sample_cache(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_pickle(path, payload)


def load_or_compute_sample(
    policy,
    model,
    manifest_row: dict,
    args: argparse.Namespace,
    cache_dir: Path,
    anomaly_rows: list[dict],
) -> dict:
    cache_path = cache_dir / f"{manifest_row['suite']}_ep{manifest_row['episode_id']:05d}_step{manifest_row['step_index']:05d}.pkl"
    if cache_path.exists():
        with cache_path.open("rb") as f:
            return pickle.load(f)

    obs_record, action_record = load_selected_record(manifest_row)
    observation_raw = build_observation(policy, obs_record)
    observation = model_lib.preprocess_observation(None, observation_raw, train=False)
    prefix = embed_prefix_with_spans(model, observation)
    expert = np.asarray(action_record["expert_action_norm"], dtype=np.float32)
    valid = np.asarray(action_record["expert_action_valid_mask"], dtype=np.float32)
    noise = jax.random.normal(
        jax.random.key(int(manifest_row["noise_seed"])),
        (1, int(model.action_horizon), int(model.action_dim)),
    )

    t0 = time.perf_counter()
    score_data = compute_final_action_scores(
        model, observation, prefix, noise, expert, valid, num_steps=args.num_steps
    )
    score_elapsed = time.perf_counter() - t0

    if args.skip_official_check:
        max_abs_diff = float("nan")
    else:
        official = model.sample_actions(
            jax.random.key(int(manifest_row["noise_seed"])),
            observation_raw,
            num_steps=args.num_steps,
            noise=noise,
        )
        max_abs_diff = float(np.max(np.abs(np.asarray(jax.device_get(official)) - score_data["A_full"])))
    finite = bool(np.isfinite(score_data["ours"]).all())
    nonzero = bool(score_data["grad_self_sum"] > 0.0 and score_data["grad_res_sum"] > 0.0)
    diff_failed = (not args.skip_official_check) and max_abs_diff > 5e-4
    if diff_failed or not finite or not nonzero:
        anomaly_rows.append(
            {
                **manifest_row,
                "max_abs_diff_vs_official": max_abs_diff,
                "finite_scores": finite,
                "nonzero_grad": nonzero,
                "grad_self_sum": score_data["grad_self_sum"],
                "grad_res_sum": score_data["grad_res_sum"],
            }
        )
        raise RuntimeError(
            f"smoke checks failed: diff={max_abs_diff:.3e} finite={finite} nonzero={nonzero}"
        )

    valid_visual = np.asarray(jax.device_get(prefix.visual_valid_mask[0]), dtype=bool)
    try:
        gc.collect()
        jax.clear_caches()
    except Exception:
        pass
    try:
        action_attn = genuine_action_attention_scores(
            model, observation, prefix, noise, layer_index=args.attention_layer
        )
        action_attn_valid = np.asarray(action_attn, dtype=np.float32)[valid_visual]
    except Exception as exc:
        if not args.allow_attention_fallback:
            raise
        anomaly_rows.append({**manifest_row, "stage": "action_attention", "error": repr(exc)})
        action_attn_valid = np.ones(int(valid_visual.sum()), dtype=np.float32)
    try:
        text_attn = genuine_text_attention_scores(model, prefix, layer_index=-1)
        text_attn_valid = np.asarray(text_attn, dtype=np.float32)[valid_visual]
    except Exception as exc:
        if not args.allow_attention_fallback:
            raise
        anomaly_rows.append({**manifest_row, "stage": "text_attention", "error": repr(exc)})
        text_attn_valid = np.ones(int(valid_visual.sum()), dtype=np.float32)
    random_scores = np.random.RandomState(int(manifest_row["noise_seed"]) + 17).rand(valid_visual.sum()).astype(np.float32)

    payload = {
        "manifest": manifest_row,
        "observation_raw": obs_record,
        "expert_action_norm": expert,
        "expert_valid_mask": valid,
        "noise": np.asarray(jax.device_get(noise), dtype=np.float32),
        "A_full": score_data["A_full"],
        "scores": {
            "ours": score_data["ours"],
            "action_attn": rank_normalize(action_attn_valid),
            "text_attn": rank_normalize(text_attn_valid),
            "random": random_scores,
            "self_raw": score_data["s_self"],
            "res_raw": score_data["s_res"],
        },
        "score_all_visual": {
            "self_raw": score_data["s_self_all"],
            "res_raw": score_data["s_res_all"],
        },
        "diagnostics": {
            "score_elapsed_s": score_elapsed,
            "max_abs_diff_vs_official": max_abs_diff,
            "self_loss": score_data["self_loss"],
            "res_loss": score_data["res_loss"],
            "grad_self_sum": score_data["grad_self_sum"],
            "grad_res_sum": score_data["grad_res_sum"],
            "num_visual_tokens_total": int(valid_visual.size),
            "num_visual_tokens_valid": int(valid_visual.sum()),
            "valid_per_view": [
                int(valid_visual[:256].sum()),
                int(valid_visual[256:512].sum()),
                int(valid_visual[512:].sum()),
            ],
        },
    }
    save_sample_cache(cache_path, payload)
    return payload


def render_overlay(image: np.ndarray, score_256: np.ndarray, keep_256: np.ndarray, title: str) -> Image.Image:
    base = Image.fromarray(np.asarray(image, dtype=np.uint8)).resize((224, 224))
    score = np.asarray(score_256, dtype=np.float32).reshape(16, 16)
    score = np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)
    if float(score.max() - score.min()) > 1e-8:
        score = (score - score.min()) / (score.max() - score.min())
    heat = Image.fromarray(np.uint8(score * 255), mode="L").resize((224, 224), Image.Resampling.NEAREST)
    color = Image.new("RGBA", (224, 224), (255, 64, 0, 0))
    color.putalpha(heat.point(lambda x: int(x * 0.55)))
    overlay = Image.alpha_composite(base.convert("RGBA"), color)

    keep = np.asarray(keep_256, dtype=bool).reshape(16, 16)
    draw = ImageDraw.Draw(overlay)
    cell = 224 / 16.0
    for y in range(16):
        for x in range(16):
            if keep[y, x]:
                draw.rectangle(
                    [x * cell, y * cell, (x + 1) * cell - 1, (y + 1) * cell - 1],
                    outline=(0, 255, 120, 230),
                    width=2,
                )
    canvas = Image.new("RGB", (224, 250), "white")
    canvas.paste(overlay.convert("RGB"), (0, 0))
    ImageDraw.Draw(canvas).text((6, 229), title, fill=(0, 0, 0))
    return canvas


def save_static_masks(sample_cache: dict, prefix, keep_visual: np.ndarray, out_path: Path) -> None:
    obs = sample_cache["observation_raw"]
    all_score = rank_normalize(
        np.asarray(sample_cache["score_all_visual"]["self_raw"], dtype=np.float32)
    ) + rank_normalize(np.asarray(sample_cache["score_all_visual"]["res_raw"], dtype=np.float32))
    valid = np.asarray(jax.device_get(prefix.visual_valid_mask[0]), dtype=bool)
    all_score[~valid] = 0.0
    panels = []
    view_names = ["global", "wrist"]
    for view_id, view_name in enumerate(view_names):
        start = 256 * view_id
        end = start + 256
        panels.append(
            render_overlay(
                np.asarray(obs["images"][view_id], dtype=np.uint8),
                all_score[start:end],
                keep_visual[start:end],
                view_name,
            )
        )
    canvas = Image.new("RGB", (448, 250), "white")
    canvas.paste(panels[0], (0, 0))
    canvas.paste(panels[1], (224, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize_results(rows: list[dict], out_dir: Path) -> None:
    import pandas as pd

    df = pd.DataFrame(rows)
    summary = (
        df.groupby(["suite", "method", "prune_rate"])
        .agg(
            mse_cons_mean=("mse_consistency", "mean"),
            mse_cons_std=("mse_consistency", "std"),
            mse_expert_mean=("mse_vs_expert", "mean"),
            elapsed_mean_s=("elapsed_s", "mean"),
            n=("mse_consistency", "count"),
        )
        .reset_index()
    )
    overall = (
        df.groupby(["method", "prune_rate"])
        .agg(
            mse_cons_mean=("mse_consistency", "mean"),
            mse_cons_std=("mse_consistency", "std"),
            mse_expert_mean=("mse_vs_expert", "mean"),
            elapsed_mean_s=("elapsed_s", "mean"),
            n=("mse_consistency", "count"),
        )
        .reset_index()
    )
    suite_all = overall.copy()
    suite_all.insert(0, "suite", "all")
    pd.concat([summary, suite_all], ignore_index=True).to_csv(out_dir / "summary.csv", index=False)

    plot_rows = []
    for suite in ["all", *SUITES]:
        sub = df if suite == "all" else df[df["suite"] == suite]
        for prune in PRUNE_RATES:
            ours = sub[(sub["method"] == "ours") & (sub["prune_rate"] == prune)]["mse_consistency"].mean()
            for method in METHODS:
                val = sub[(sub["method"] == method) & (sub["prune_rate"] == prune)]["mse_consistency"].mean()
                plot_rows.append(
                    {
                        "suite": suite,
                        "prune_rate": prune,
                        "method": method,
                        "mse_mean": val,
                        "mse_ratio_vs_ours": val / max(ours, 1e-12),
                    }
                )
    pd.DataFrame(plot_rows).to_csv(out_dir / "plot_data.csv", index=False)


def make_plots(out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    plot_df = pd.read_csv(out_dir / "plot_data.csv")
    for suite in ["all", *SUITES]:
        sub = plot_df[plot_df["suite"] == suite]
        x = np.arange(len(PRUNE_RATES))
        width = 0.19

        fig, ax = plt.subplots(figsize=(9.2, 4.8))
        for mi, method in enumerate(METHODS):
            vals = [
                float(sub[(sub["method"] == method) & (sub["prune_rate"] == pr)]["mse_ratio_vs_ours"].iloc[0])
                for pr in PRUNE_RATES
            ]
            bars = ax.bar(
                x + (mi - 1.5) * width,
                vals,
                width=width,
                color=METHOD_COLORS[method],
                label=METHOD_LABELS[method],
            )
            for bar, val in zip(bars, vals, strict=True):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val * 1.05,
                    f"{val:.1f}x",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{int(pr * 100)}%" for pr in PRUNE_RATES])
        ax.set_xlabel("Prune Rate")
        ax.set_ylabel("MSE Ratio vs Ours")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, ncol=4, loc="upper left")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"{suite}_mse_ratio_vs_ours.{ext}", dpi=300)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9.2, 4.8))
        for mi, method in enumerate(METHODS):
            vals = [
                float(sub[(sub["method"] == method) & (sub["prune_rate"] == pr)]["mse_mean"].iloc[0])
                for pr in PRUNE_RATES
            ]
            ax.bar(
                x + (mi - 1.5) * width,
                vals,
                width=width,
                color=METHOD_COLORS[method],
                label=METHOD_LABELS[method],
            )
        ax.set_xticks(x)
        ax.set_xticklabels([f"{int(pr * 100)}%" for pr in PRUNE_RATES])
        ax.set_xlabel("Prune Rate")
        ax.set_ylabel("MSE vs A_full")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, ncol=4, loc="upper left")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"{suite}_raw_mse.{ext}", dpi=300)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "sample_cache"
    mask_dir = out_dir / "static_masks"
    anomaly_rows: list[dict] = []

    if args.manifest_json:
        manifest = json.loads(Path(args.manifest_json).read_text(encoding="utf-8"))["samples"]
        if args.sample_start or args.sample_end:
            end = int(args.sample_end) if int(args.sample_end) > 0 else None
            manifest = manifest[int(args.sample_start) : end]
    else:
        manifest = select_samples(args)
    atomic_json(out_dir / "sample_manifest.json", {"seed": args.seed, "samples": manifest})
    print(f"[SELECT] {len(manifest)} samples -> {out_dir / 'sample_manifest.json'}", flush=True)

    print("[MODEL] loading PI0.5", flush=True)
    cfg = openpi_config.get_config("pi05_libero")
    policy = policy_config.create_trained_policy(cfg, args.checkpoint)
    model = policy._model
    print(
        f"[MODEL] horizon={model.action_horizon} action_dim={model.action_dim} num_steps={args.num_steps}",
        flush=True,
    )

    results: list[dict] = []
    timings = []
    started = time.perf_counter()
    peak_mem = None

    for sample_id, row in enumerate(manifest):
        print(
            f"[SAMPLE {sample_id + 1}/{len(manifest)}] {row['suite']} ep={row['episode_id']} step={row['step_index']}",
            flush=True,
        )
        sample_t0 = time.perf_counter()
        sample_cache = load_or_compute_sample(policy, model, row, args, cache_dir, anomaly_rows)
        gc.collect()
        try:
            jax.clear_caches()
        except Exception:
            pass
        if args.stop_after_scores:
            timings.append({"sample_id": sample_id, "elapsed_s": time.perf_counter() - sample_t0})
            print("  cached final-action scores; stop_after_scores=true", flush=True)
            continue
        obs_record, _ = load_selected_record(row)
        observation_raw = build_observation(policy, obs_record)
        observation = model_lib.preprocess_observation(None, observation_raw, train=False)
        prefix = embed_prefix_with_spans(model, observation)
        noise = jnp.asarray(sample_cache["noise"], dtype=jnp.float32)
        A_full = jnp.asarray(sample_cache["A_full"], dtype=jnp.float32)
        expert = np.asarray(sample_cache["expert_action_norm"], dtype=np.float32)
        valid = np.asarray(sample_cache["expert_valid_mask"], dtype=np.float32)
        mse_full_expert = masked_mse(A_full, expert, valid)

        for method in METHODS:
            scores = np.asarray(sample_cache["scores"][method], dtype=np.float32)
            for prune_rate in PRUNE_RATES:
                keep_ratio = 1.0 - prune_rate
                keep_idx, keep_visual = choose_keep_indices(prefix, scores, keep_ratio)
                eval_t0 = time.perf_counter()
                A_pruned = sample_actions_from_prefix_tokens(
                    model,
                    observation,
                    prefix.tokens,
                    prefix.mask,
                    prefix.ar_mask,
                    keep_idx,
                    noise,
                    num_steps=args.num_steps,
                )
                elapsed = time.perf_counter() - eval_t0
                mse_cons = float(jnp.mean(jnp.square(A_pruned - A_full)))
                mse_expert = masked_mse(A_pruned, expert, valid)
                results.append(
                    {
                        "sample_id": sample_id,
                        "suite": row["suite"],
                        "episode_id": row["episode_id"],
                        "step_index": row["step_index"],
                        "dataset_index": row["dataset_index"],
                        "noise_seed": row["noise_seed"],
                        "method": method,
                        "prune_rate": prune_rate,
                        "keep_ratio": keep_ratio,
                        "n_visual_valid": int(len(scores)),
                        "n_kept": int(keep_visual.sum()),
                        "mse_consistency": mse_cons,
                        "mse_vs_expert": mse_expert,
                        "mse_full_vs_expert": mse_full_expert,
                        "elapsed_s": elapsed,
                        "instruction": row["instruction"],
                    }
                )
                print(
                    f"  {method:11s} prune={prune_rate:.0%} kept={int(keep_visual.sum()):3d} mse={mse_cons:.6g}",
                    flush=True,
                )
                if method == "ours":
                    mask_path = (
                        mask_dir
                        / row["suite"]
                        / f"sample{sample_id:03d}_prune{int(prune_rate * 100):02d}.png"
                    )
                    save_static_masks(sample_cache, prefix, keep_visual, mask_path)
        timings.append({"sample_id": sample_id, "elapsed_s": time.perf_counter() - sample_t0})
        write_csv(out_dir / "results.csv", results)

    write_csv(out_dir / "results.csv", results)
    write_csv(out_dir / "timing.csv", timings)
    write_csv(out_dir / "anomaly_log.csv", anomaly_rows)
    if results:
        summarize_results(results, out_dir)
    if results and not args.skip_plots:
        make_plots(out_dir)

    try:
        mems = [d.memory_stats().get("bytes_in_use", None) for d in jax.devices()]
        mems = [m for m in mems if m is not None]
        peak_mem = max(mems) if mems else None
    except Exception:
        peak_mem = None
    atomic_json(
        out_dir / "run_summary.json",
        {
            "num_samples": len(manifest),
            "num_result_rows": len(results),
            "elapsed_s": time.perf_counter() - started,
            "mean_sample_elapsed_s": float(np.mean([r["elapsed_s"] for r in timings])) if timings else None,
            "peak_device_bytes_in_use": peak_mem,
            "output_dir": str(out_dir),
        },
    )
    print(f"[DONE] results -> {out_dir / 'results.csv'}", flush=True)
    if results:
        print(f"[DONE] summary -> {out_dir / 'summary.csv'}", flush=True)
    else:
        print("[DONE] score cache only; no pruning results requested", flush=True)


if __name__ == "__main__":
    main()
