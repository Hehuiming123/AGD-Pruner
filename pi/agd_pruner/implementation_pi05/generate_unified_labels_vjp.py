#!/usr/bin/env python3
"""PI0.5 Unified Label + Cache generation — VJP optimised (+ event-aware sampling).

Replaces ``jax.jacrev`` with ``jax.vjp`` for ~2x speedup, and fuses feature
cache / V1/V2/V3mix label generation into a single teacher-forward pass per
stage-aware-sampled frame.

Usage (per-suite, 1 GPU)::

    CUDA_VISIBLE_DEVICES=X python generate_unified_labels_vjp.py \
        --suite libero_10 --output_dir /path/to/output
"""
from __future__ import annotations

import argparse, json, math, os, pickle, sys, time
from collections import defaultdict
from pathlib import Path

import jax, jax.numpy as jnp, numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "openpi" / "src", ROOT / "openvla-oft"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from openpi.models import model as model_lib
from openpi.policies import policy_config
from openpi.training import config as openpi_config
from causal_pruning.common.rlds_utils import (
    extract_step_payload, iter_rlds_episodes, sample_indices,
)

from code_for_analysis.pi05_pruning.extract_rlds_feature_cache import raw_to_policy_obs
from code_for_analysis.pi05_pruning.offline_action_mse_true_causal import _linen_variables
from code_for_analysis.pi05_pruning.openpi_adapter import (
    embed_prefix_with_spans, make_attn_mask,
)


# ═══════════════════════════════════════════════════════════════════════════
# Event-aware sampling
# ═══════════════════════════════════════════════════════════════════════════

EVENT_CONFIGS = {
    "libero_spatial": {"uniform": 20, "n_action": 2, "n_gripper": 2, "n_dir": 1, "n_tail": 0},
    "libero_object":  {"uniform": 20, "n_action": 2, "n_gripper": 2, "n_dir": 1, "n_tail": 0},
    "libero_goal":    {"uniform": 20, "n_action": 3, "n_gripper": 3, "n_dir": 1, "n_tail": 3},
    "libero_10":      {"uniform": 30, "n_action": 6, "n_gripper": 5, "n_dir": 3, "n_tail": 6},
}


def _action_change(act_arr):
    a = np.asarray(act_arr, dtype=np.float32)
    if a.ndim < 2 or a.shape[1] < 3:
        return np.zeros(len(steps), dtype=np.float32)
    return np.linalg.norm(np.diff(a[:, :6], axis=0, prepend=a[:1, :6]), axis=-1)


def _gripper_change(act_arr):
    a = np.asarray(act_arr, dtype=np.float32)
    if a.ndim < 2 or a.shape[1] < 7:
        return np.zeros(len(steps), dtype=np.float32)
    return np.abs(np.diff(a[:, -1], prepend=a[-1:, -1]))


def _direction_change(act_arr):
    a = np.asarray(act_arr, dtype=np.float32)
    if a.ndim < 2 or a.shape[1] < 6:
        return np.zeros(len(steps), dtype=np.float32)
    v = a[:, :6] + 1e-8
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    vn = v / n
    vp = np.roll(vn, 1, axis=0); vp[0] = vn[0]
    return 1.0 - np.sum(vn * vp, axis=-1)


def _event_indices(act_arr, cfg):
    """Return {idx: reason} dict of event-frame indices with neighbours t-1,t,t+1."""
    T = len(act_arr)
    pool = {}  # {idx: reason}
    for key, fn, label in [("n_action", _action_change, "action_change"),
                            ("n_gripper", _gripper_change, "gripper_change"),
                            ("n_dir", _direction_change, "direction_change")]:
        n = cfg.get(key, 0)
        if n > 0:
            scores = fn(act_arr)
            for i in np.argsort(scores)[::-1][: n * 3]:
                if int(i) not in pool:
                    pool[int(i)] = label
    if cfg.get("n_tail", 0) > 0:
        tail_start = int(T * 0.7)
        for i in np.linspace(tail_start, T - 1, cfg["n_tail"] * 2, dtype=int):
            if int(i) not in pool:
                pool[int(i)] = "tail"
    expanded = {}  # {idx: reason}
    for i in sorted(pool):
        for d in (-1, 0, 1):
            ni = i + d
            if 0 <= ni < T and ni not in expanded:
                expanded[ni] = pool[i]
    return expanded


# ═══════════════════════════════════════════════════════════════════════════
# Unified VJP scorer  (replaces jacrev in TrueGradientKernel.scores)
# ═══════════════════════════════════════════════════════════════════════════

def _make_vjp_scorer(model):
    """Return a JIT-ed function ``(prefix_t, suffix_t, pos, mask, adarms,
    expert_v, vis_idx) -> (v1_scores, v2_scores)``."""
    variables = _linen_variables(model.PaliGemma.llm)
    module = model.PaliGemma.llm.module
    horizon = int(model.action_horizon)
    kernel = jnp.asarray(model.action_out_proj.kernel.value)
    bias = jnp.asarray(model.action_out_proj.bias.value)

    def objectives(variables, prefix_tokens, suffix_tokens, positions,
                   attention_mask, adarms_cond, expert_velocity):
        outputs, _ = module.apply(
            variables,
            [prefix_tokens, suffix_tokens],
            positions=positions,
            mask=attention_mask,
            adarms_cond=[None, adarms_cond],
        )
        action_hidden = outputs[1][:, -horizon:]
        velocity = jnp.einsum("btd,df->btf", action_hidden, kernel) + bias
        return jnp.stack((jnp.mean(jnp.square(velocity)),
                          jnp.mean(jnp.square(velocity - expert_velocity))))

    @jax.jit
    def compute(variables, prefix_tokens, suffix_tokens, positions,
                attention_mask, adarms_cond, expert_velocity, visual_indices):
        _values, pullback = jax.vjp(
            objectives, variables, prefix_tokens, suffix_tokens, positions,
            attention_mask, adarms_cond, expert_velocity,
        )
        _, g1, _, _, _, _, _ = pullback(
            jnp.array([1.0, 0.0], dtype=jnp.float32))
        _, g2, _, _, _, _, _ = pullback(
            jnp.array([0.0, 1.0], dtype=jnp.float32))
        v1 = jnp.sum(g1[0, visual_indices, :] ** 2, axis=-1)
        v2 = jnp.sum(g2[0, visual_indices, :] ** 2, axis=-1)
        return v1, v2

    return compute, variables


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", required=True, choices=list(EVENT_CONFIGS))
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--max_episodes", type=int, default=0)
    p.add_argument("--sanity_check", action="store_true",
                   help="Run 3 episodes only and print detailed stats")
    return p.parse_args()


def rank_norm(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, dtype=np.float32).reshape(-1), nan=0.0)
    if x.size <= 1:
        return np.zeros_like(x, dtype=np.float32)
    order = np.argsort(np.argsort(x.astype(np.float64), kind="stable")).astype(np.float32)
    return order / max(float(order.max()), 1.0)


def main():
    args = parse_args()
    if args.sanity_check:
        args.max_episodes = 3
        print(f"[SANITY CHECK] {args.suite}: 3 episodes only")
    ecfg = EVENT_CONFIGS[args.suite]
    out = Path(args.output_dir) / args.suite
    if out.exists() and not args.overwrite:
        raise FileExistsError(f"{out} exists")
    out.mkdir(parents=True, exist_ok=True)

    # Load model
    cfg = openpi_config.get_config("pi05_libero")
    policy = policy_config.create_trained_policy(cfg, args.checkpoint)
    vjp_scorer, model_vars = _make_vjp_scorer(policy._model)
    horizon = int(policy._model.action_horizon)

    shards, current_shard, total_written = [], [], 0
    table = []
    started = time.time()
    shard_size = 2000

    # Use feature cache directly (bypasses RLDS TFRecord issues).
    # Cache records have pre-extracted state/instruction; we reconstruct
    # Observation and run teacher forward for V1/V2 labels.
    import torch
    cache_dir = Path("../outputs/pi05_pruning/"
                     "preonline_rlds33860_true_fm_20260620_0615/feature_cache")
    cache_index = json.load(open(cache_dir / "index.json"))
    total_cached = 0
    processed = 0

    for shard_info in cache_index["shards"]:
        if args.max_episodes > 0 and processed >= args.max_episodes:
            break
        try:
            data = torch.load(str(cache_dir / "shards" / shard_info["file"]),
                              map_location="cpu", weights_only=False)
        except Exception:
            continue
        for r in data["records"]:
            if args.max_episodes > 0 and processed >= args.max_episodes:
                break
            meta = r["meta"]
            if meta.get("suite", "") != args.suite:
                continue
            total_cached += 1
            processed += 1
            ep_idx = meta.get("episode_index", 0)
            step_idx = meta.get("step_index", 0)
            T = meta.get("episode_num_steps", 100)
        if args.max_episodes > 0 and ep_idx >= args.max_episodes:
            break
        steps = list(ep["steps"])
        T = len(steps)
        if T < 5:
            continue

        # ---- Stage-aware sampling ----
        uniform_n = ecfg["uniform"]
        uniform_idx = set(int(i) for i in sample_indices(T, uniform_n, skip_first=0, skip_last=0))
        try:
            act_arr = np.array([np.asarray(s["action"]) for s in steps], dtype=np.float32)
        except Exception:
            act_arr = np.zeros((T, 7), dtype=np.float32)
        events_reason = _event_indices(act_arr, ecfg)  # {idx: reason}
        event_idx = set(events_reason.keys())
        all_idx = sorted(uniform_idx | event_idx)

        target = uniform_n + sum(v for k, v in ecfg.items() if k.startswith("n_"))
        if len(all_idx) > target:
            buckets = np.array_split(range(T), 5)
            kept = set()
            per_bucket = max(1, target // 5)
            for b in buckets:
                b_set = [i for i in all_idx if b[0] <= i <= b[-1]]
                kept.update(sorted(b_set,
                    key=lambda i: (int(i in uniform_idx), int(i in event_idx)),
                    reverse=True)[:per_bucket])
            all_idx = sorted(kept)[:target]

        # ---- Backfill if below target ----
        if len(all_idx) < target and T >= target:
            used = set(all_idx)
            ac = _action_change(act_arr)
            gc = _gripper_change(act_arr)
            dc = _direction_change(act_arr)
            # Priority: unused action > gripper > direction > tail > uniform neighbours
            for score_arr, label in [(ac, "bf_action"), (gc, "bf_gripper"),
                                       (dc, "bf_direction")]:
                if len(all_idx) >= target: break
                for i in np.argsort(score_arr)[::-1]:
                    if i not in used and 0 <= i < T:
                        all_idx.append(int(i)); used.add(i)
                        if len(all_idx) >= target: break
            # Tail backfill
            if len(all_idx) < target:
                tail_start = int(T * 0.7)
                tail_candidates = sorted(set(range(tail_start, T)) - used)
                needed = target - len(all_idx)
                step = max(1, len(tail_candidates) // needed) if tail_candidates else 1
                for i in tail_candidates[::step]:
                    if len(all_idx) >= target: break
                    all_idx.append(i); used.add(i)
            # Uniform neighbour backfill
            if len(all_idx) < target:
                for uni in sorted(uniform_idx):
                    if len(all_idx) >= target: break
                    for d in (1, -1, 2, -2):
                        ni = uni + d
                        if 0 <= ni < T and ni not in used:
                            all_idx.append(ni); used.add(ni)
                            if len(all_idx) >= target: break
            # Last resort: evenly fill from remaining
            if len(all_idx) < target:
                remaining = sorted(set(range(T)) - used)
                needed = target - len(all_idx)
                step = max(1, len(remaining) // needed) if remaining else 1
                for i in remaining[::step]:
                    if len(all_idx) >= target: break
                    all_idx.append(i)

        all_idx = sorted(all_idx)[:target]

        # Build sampling_reason map
        reason_map = {}
        for i in all_idx:
            if i in uniform_idx:
                reason_map[i] = "uniform"
            elif i in event_idx:
                reason_map[i] = events_reason.get(i, "event")
            else:
                reason_map[i] = "backfill"

        for step_idx in all_idx:
            if step_idx >= T:
                continue
            payload = extract_step_payload(steps[int(step_idx)])
            if payload is None:
                continue
            raw_obs = raw_to_policy_obs(payload)
            sample = policy._input_transform(dict(raw_obs))
            batched = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], sample)
            obs = model_lib.Observation.from_dict(batched)
            noise = jax.random.normal(
                jax.random.key(ep_idx * 10000 + int(step_idx)),
                (1, horizon, policy._model.action_dim))
            expert_actions = np.array(
                steps[min(int(step_idx) + 1, T - 1)]["action"],
                dtype=np.float32).reshape(-1)[:7]
            prefix = embed_prefix_with_spans(policy._model, obs)
            visual_indices = np.asarray(prefix.spans.visual_indices, dtype=np.int32)
            valid = np.asarray(jax.device_get(prefix.visual_valid_mask[0]), dtype=bool)

            time_value = jnp.full((1,), 0.3, dtype=jnp.float32)  # optimal t* from diagnostic
            suffix_t, suffix_m, suffix_ar, adarms = policy._model.embed_suffix(
                obs, noise, time_value)
            input_mask = jnp.concatenate([prefix.mask, suffix_m], axis=1)
            ar_mask = jnp.concatenate([prefix.ar_mask, suffix_ar], axis=0)
            attn_mask = make_attn_mask(input_mask, ar_mask)
            positions = jnp.cumsum(input_mask, axis=1) - 1

            raw_act = np.zeros((horizon, policy._model.action_dim), dtype=np.float32)
            raw_act[:min(len(expert_actions), horizon), :min(7, policy._model.action_dim)] = \
                expert_actions[:min(len(expert_actions), horizon), None]
            expert_velocity = noise - jnp.asarray(raw_act, dtype=noise.dtype)[None, ...]

            # ---- VJP gradient scores ----
            v1_scores, v2_scores = vjp_scorer(
                model_vars, prefix.tokens, suffix_t, positions, attn_mask,
                adarms, expert_velocity,
                jnp.asarray(visual_indices, dtype=jnp.int32),
            )
            v1_np = np.asarray(jax.device_get(v1_scores), dtype=np.float32)
            v2_np = np.asarray(jax.device_get(v2_scores), dtype=np.float32)

            # ---- V3mix (simple 0.5 weighted average after min-max norm) ----
            n1 = v1_np[valid].copy()
            n2 = v2_np[valid].copy()
            n1 = (n1 - n1.min()) / max(n1.max() - n1.min(), 1e-8)
            n2 = (n2 - n2.min()) / max(n2.max() - n2.min(), 1e-8)
            v3mix = np.zeros_like(v1_np)
            v3mix[valid] = 0.5 * n1 + 0.5 * n2
            v1_np[~valid] = -np.inf
            v2_np[~valid] = -np.inf
            v3mix[~valid] = -np.inf

            # ---- Feature cache ----
            tokens = np.asarray(jax.device_get(prefix.tokens[0]), dtype=np.float16)
            vis_tokens = tokens[visual_indices, :]
            if prefix.spans.language_span is not None:
                ls, le = prefix.spans.language_span
                text_feat = tokens[ls:le, :].mean(axis=0).astype(np.float16)
            else:
                text_feat = np.zeros(tokens.shape[1], dtype=np.float16)

            pos_arr, cam_arr = [], []
            for view_id, (_, (start, end)) in enumerate(prefix.spans.image_spans.items()):
                n_p = end - start
                h = max(1, int(round(math.sqrt(max(n_p, 1)))))
                w = max(1, int(math.ceil(n_p / h)))
                rows = np.arange(n_p, dtype=np.int64) // w
                cols = np.arange(n_p, dtype=np.int64) % w
                pos_arr.append(np.stack([rows / max(h - 1, 1), cols / max(w - 1, 1)], axis=-1))
                cam_arr.append(np.full(n_p, view_id, dtype=np.int64))
            positions_np = np.concatenate(pos_arr, axis=0).astype(np.float16)
            cam_ids = np.concatenate(cam_arr, axis=0).astype(np.int16)
            proprio = np.asarray(jax.device_get(obs.state[0]), dtype=np.float16)

            record = {
                "dataset_index": total_written + len(current_shard),
                "suite": args.suite,
                "episode_index": ep_idx,
                "step_index": int(step_idx),
                "sampling_reason": reason_map.get(int(step_idx), "unknown"),
                "episode_num_steps": T,
                "visual_tokens": vis_tokens,
                "text_feature": text_feat,
                "positions": positions_np,
                "cam_ids": cam_ids,
                "proprio": proprio,
                "valid_mask": valid.astype(bool),
                "v1_scores": v1_np.astype(np.float32),
                "v2_scores": v2_np.astype(np.float32),
                "v3mix_scores": v3mix.astype(np.float32),
            }
            current_shard.append(record)

            if len(current_shard) >= shard_size:
                shard_path = out / f"shard_{len(shards):04d}.pkl"
                with shard_path.open("wb") as f:
                    pickle.dump(current_shard, f, protocol=pickle.HIGHEST_PROTOCOL)
                shards.append(str(shard_path))
                total_written += len(current_shard)
                current_shard = []
                elapsed = time.time() - started
                print(f"[{args.suite}] {total_written} records, "
                      f"{total_written / elapsed:.1f} frame/s", flush=True)

    if current_shard:
        shard_path = out / f"shard_{len(shards):04d}.pkl"
        with shard_path.open("wb") as f:
            pickle.dump(current_shard, f, protocol=pickle.HIGHEST_PROTOCOL)
        shards.append(str(shard_path))
        total_written += len(current_shard)

    elapsed = time.time() - started
    avg_t = elapsed / max(total_written, 1)
    # Aggregate per-record stats
    all_records = []
    for shard_path in shards:
        with open(shard_path, "rb") as f:
            all_records.extend(pickle.load(f))
    reason_counts = defaultdict(int)
    ep_counts = defaultdict(int)
    for r in all_records:
        reason_counts[r.get("sampling_reason", "unknown")] += 1
        ep_counts[r["episode_index"]] += 1
    ep_frames = list(ep_counts.values())

    summary = {
        "suite": args.suite,
        "num_records": total_written,
        "num_episodes": len(ep_counts),
        "elapsed_s": elapsed,
        "avg_time_per_frame": avg_t,
        "num_shards": len(shards),
        "event_config": ecfg,
        "label_version": "v1_v2_v3mix_unified_vjp_stageaware",
        "timestep": 0.3,
        "gradient_method": "vjp",
        "avg_frames_per_ep": np.mean(ep_frames),
        "min_frames_per_ep": np.min(ep_frames),
        "max_frames_per_ep": np.max(ep_frames),
        "target_frames": sum(v for k, v in ecfg.items() if not k.startswith("n_")),
        "sampling_reason_dist": dict(reason_counts),
    }
    (out / "manifest.json").write_text(json.dumps(summary, indent=2))
    # Also write per-episode CSV
    with open(out / "sampling_summary.csv", "w") as f:
        f.write("episode,frames\n")
        for ep, n in sorted(ep_counts.items()):
            f.write(f"{ep},{n}\n")

    print(f"\n[DONE] {args.suite}: {total_written} records in {elapsed:.1f}s ({avg_t:.1f}s/frame)")
    print(f"  Episodes: {len(ep_counts)} | Frames/ep: mean={np.mean(ep_frames):.0f} "
          f"min={np.min(ep_frames)} max={np.max(ep_frames)}")
    print(f"  Reasons: {dict(reason_counts)}")
    print(f"  -> {out}")


if __name__ == "__main__":
    main()
