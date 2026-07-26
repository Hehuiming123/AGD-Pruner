#!/usr/bin/env python3
"""Diagnose optimal FM timestep (t*) for PI0.5 causal-gradient label generation.

For each sampled frame we compute V1/V2/V3mix scores at 9 candidate timesteps
t ∈ {0.1, …, 0.9} under a fixed noise seed.  The average across all t serves
as the "expectation" reference s̄.  We then rank every t by Top-K overlap +
Spearman correlation with s̄ and report the optimal t* per suite and globally.

Usage (one suite per GPU, 4 parallel)::

    for suite in libero_spatial libero_object libero_goal libero_10; do
      CUDA_VISIBLE_DEVICES=X python analyze_fm_timestep_prior.py --suite $suite &
    done

Estimated wall-clock: 1–2 hours (≈150 frames × 9 timesteps × 7 s).
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "openpi" / "src", ROOT / "openvla-oft"):
    if str(p) not in sys.path: sys.path.insert(0, str(p))

from openpi.models import model as model_lib
from openpi.policies import policy_config
from openpi.training import config as openpi_config
from causal_pruning.common.rlds_utils import (extract_step_payload,
    iter_rlds_episodes, sample_indices)
from code_for_analysis.pi05_pruning.extract_rlds_feature_cache import raw_to_policy_obs
from code_for_analysis.pi05_pruning.offline_action_mse_true_causal import _linen_variables
from code_for_analysis.pi05_pruning.openpi_adapter import (embed_prefix_with_spans,
    make_attn_mask)

# ── config ──────────────────────────────────────────────────────────────
CANDIDATE_TS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
MAX_FRAMES = {"libero_spatial": 40, "libero_object": 40, "libero_goal": 50, "libero_10": 80}
# Priority tasks for libero_10
HARD_TASKS = ["microwave", "moka pots", "drawer", "close", "both", "stove"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", required=True)
    p.add_argument("--output_dir", default="../outputs/pi05_pruning/timestep_diag")
    p.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero")
    return p.parse_args()


# ── sampling helpers ────────────────────────────────────────────────────
def _action_change(steps):
    a = np.array([s["action"] for s in steps], dtype=np.float32)
    if a.ndim < 2: return np.zeros(len(steps), dtype=np.float32)
    return np.linalg.norm(np.diff(a[:, :6], axis=0, prepend=a[:1, :6]), axis=-1)

def _gripper_change(steps):
    a = np.array([s["action"] for s in steps], dtype=np.float32)
    if a.ndim < 2 or a.shape[1] < 7: return np.zeros(len(steps), dtype=np.float32)
    return np.abs(np.diff(a[:, -1], prepend=a[-1:, -1]))

def _sample_frames(dataset, suite, policy):
    """Return a list of (obs_dict, noise, expert_actions, meta) tuples."""
    limit = MAX_FRAMES.get(suite, 40)
    frames = []
    rng = np.random.RandomState(42)
    episodes = list(dataset)

    # Shuffle, preferring hard tasks for libero_10
    if suite == "libero_10":
        hard_eps = []; easy_eps = []
        for ep in episodes:
            steps = list(ep["steps"])
            instr = steps[0].get("language_instruction", "") if steps else ""
            if any(kw in instr.lower() for kw in HARD_TASKS):
                hard_eps.append(ep)
            else:
                easy_eps.append(ep)
        episodes = hard_eps + easy_eps

    for ep in episodes:
        if len(frames) >= limit: break
        steps = list(ep["steps"])
        T = len(steps)
        if T < 5: continue

        # Pick: 1 uniform + 1 action-change + 1 tail frame per episode
        idxs = set()
        idxs.update(int(i) for i in sample_indices(T, 2, 0, 0))
        ac = _action_change(steps); idxs.add(int(np.argmax(ac)))
        if suite in ("libero_goal", "libero_10"):
            tail = int(T * 0.85); idxs.add(min(tail, T - 1))
        # gripper change
        gc = _gripper_change(steps); idxs.add(int(np.argmax(gc)))

        for si in sorted(idxs):
            if si >= T or len(frames) >= limit: break
            try:
                payload = extract_step_payload(steps[int(si)])
                if payload is None: continue
            except Exception: continue
            raw_obs = raw_to_policy_obs(payload)
            sample = policy._input_transform(dict(raw_obs))
            batched = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], sample)
            obs = model_lib.Observation.from_dict(batched)
            noise = jax.random.normal(jax.random.key(int(si * 1009)),
                                      (1, policy._model.action_horizon,
                                       policy._model.action_dim))
            ea = np.array(steps[min(int(si) + 1, T - 1)]["action"],
                          dtype=np.float32).reshape(-1)[:7]
            frames.append((obs, noise, ea,
                          {"ep": episodes.index(ep), "step": int(si),
                           "instr": steps[0].get("language_instruction", "")[:40]}))
    return frames[:limit]


# ── VJP scorer with configurable timestep ───────────────────────────────
def _make_vjp_scorer(model):
    variables = _linen_variables(model.PaliGemma.llm)
    module = model.PaliGemma.llm.module
    horizon = int(model.action_horizon)
    kernel = jnp.asarray(model.action_out_proj.kernel.value)
    bias = jnp.asarray(model.action_out_proj.bias.value)

    def objectives(variables, prefix_tokens, suffix_tokens, positions,
                   attention_mask, adarms_cond, expert_velocity):
        outputs, _ = module.apply(
            variables, [prefix_tokens, suffix_tokens],
            positions=positions, mask=attention_mask,
            adarms_cond=[None, adarms_cond])
        action_hidden = outputs[1][:, -horizon:]
        velocity = jnp.einsum("btd,df->btf", action_hidden, kernel) + bias
        return jnp.stack((jnp.mean(jnp.square(velocity)),
                          jnp.mean(jnp.square(velocity - expert_velocity))))

    @jax.jit
    def compute(variables, prefix_tokens, suffix_tokens, positions,
                attention_mask, adarms_cond, expert_velocity, visual_indices):
        _v, pb = jax.vjp(objectives, variables, prefix_tokens,
                         suffix_tokens, positions, attention_mask,
                         adarms_cond, expert_velocity)
        _, g1, _, _, _, _, _ = pb(jnp.array([1., 0.], dtype=jnp.float32))
        _, g2, _, _, _, _, _ = pb(jnp.array([0., 1.], dtype=jnp.float32))
        v1 = jnp.sum(g1[0, visual_indices, :] ** 2, axis=-1)
        v2 = jnp.sum(g2[0, visual_indices, :] ** 2, axis=-1)
        return v1, v2
    return compute, variables


# ── metrics ─────────────────────────────────────────────────────────────
def topk_overlap(ref_scores, tst_scores, keep_ratio=0.3):
    """Fraction of top-k tokens shared between reference and test scores."""
    n = ref_scores.size
    k = max(1, int(n * keep_ratio))
    ref_idx = set(np.argpartition(-ref_scores, k - 1)[:k])
    tst_idx = set(np.argpartition(-tst_scores, k - 1)[:k])
    return len(ref_idx & tst_idx) / k


def spearman_r(ref, tst):
    """Spearman rank correlation."""
    from scipy.stats import spearmanr
    return spearmanr(ref, tst)[0]


# ── main ────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[{args.suite}] Loading model ...", flush=True)
    cfg = openpi_config.get_config("pi05_libero")
    policy = policy_config.create_trained_policy(cfg, args.checkpoint)
    scorer, model_vars = _make_vjp_scorer(policy._model)
    horizon = int(policy._model.action_horizon)

    # Sample frames from existing feature cache (avoids RLDS tf issues)
    cache_dir = Path("../outputs/pi05_pruning/"
                     "preonline_rlds33860_true_fm_20260620_0615/feature_cache")
    import torch
    index = json.load(open(cache_dir / "index.json"))
    import random; random.Random(42).shuffle(index["shards"])
    frames = []
    for shard_info in index["shards"]:
        if len(frames) >= MAX_FRAMES.get(args.suite, 40): break
        try:
            data = torch.load(cache_dir / "shards" / shard_info["file"],
                              map_location="cpu", weights_only=False)
        except Exception: continue
        for r in data["records"]:
            if len(frames) >= MAX_FRAMES.get(args.suite, 40): break
            try:
                meta = r["meta"]
                if meta.get("suite", meta.get("source_suite", "")) != args.suite: continue
                # Build observation from cached features
                state_raw = np.asarray(meta.get("state", np.zeros(32, dtype=np.float32)), dtype=np.float32).reshape(-1)
                obs_dict = {
                    "observation/image": np.zeros((224, 224, 3), dtype=np.uint8),
                    "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
                    "observation/state": state_raw[:8],
                    "prompt": meta.get("instruction", "test"),
                }
                sample = policy._input_transform(dict(obs_dict))
                batched = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], sample)
                obs = model_lib.Observation.from_dict(batched)
                noise = jax.random.normal(jax.random.key(int(r["meta"].get("dataset_index", 0) * 1009)),
                                          (1, policy._model.action_horizon, policy._model.action_dim))
                frames.append((obs, noise, np.zeros(7, dtype=np.float32),
                               {"ep": meta.get("episode_index", 0), "step": meta.get("step_index", 0),
                                "instr": meta.get("instruction", "")[:40]}))
            except Exception: continue
    n_frames = len(frames)
    print(f"[{args.suite}] Sampled {n_frames} frames from cache", flush=True)

    # ── Collect scores at all timesteps ─────────────────────────────────
    rows = []  # list of dicts for pandas
    t0 = time.perf_counter()

    for fi, (obs, noise, ea, meta) in enumerate(frames):
        prefix = embed_prefix_with_spans(policy._model, obs)
        vis_idx = np.asarray(prefix.spans.visual_indices, dtype=np.int32)
        valid = np.asarray(jax.device_get(prefix.visual_valid_mask[0]), dtype=bool)

        # Precompute expert_velocity (depends on noise, not t)
        ea_pad = np.zeros((horizon, policy._model.action_dim), dtype=np.float32)
        ea_pad[:min(len(ea), horizon), :min(7, policy._model.action_dim)] = \
            ea[:min(len(ea), horizon), None]
        expert_velocity = noise - jnp.asarray(ea_pad, dtype=noise.dtype)[None, ...]

        scores_at_t = {}
        for t_val in CANDIDATE_TS:
            time_value = jnp.full((1,), t_val, dtype=jnp.float32)
            st, sm, sa, ad = policy._model.embed_suffix(obs, noise, time_value)
            im = jnp.concatenate([prefix.mask, sm], axis=1)
            am = jnp.concatenate([prefix.ar_mask, sa], axis=0)
            atm = make_attn_mask(im, am)
            pos = jnp.cumsum(im, axis=1) - 1

            v1, v2 = scorer(model_vars, prefix.tokens, st, pos, atm, ad,
                            expert_velocity, jnp.asarray(vis_idx, dtype=jnp.int32))
            v1n = np.asarray(jax.device_get(v1), dtype=np.float32)
            v2n = np.asarray(jax.device_get(v2), dtype=np.float32)
            v1nv = v1n[valid]; v2nv = v2n[valid]

            # V3mix: simple 0.5 weighted after min-max norm
            n1 = (v1nv - v1nv.min()) / max(v1nv.max() - v1nv.min(), 1e-8)
            n2 = (v2nv - v2nv.min()) / max(v2nv.max() - v2nv.min(), 1e-8)
            v3 = 0.5 * n1 + 0.5 * n2

            scores_at_t[t_val] = {"v1": v1nv, "v2": v2nv, "v3": v3,
                                   "energy": float(v1nv.sum() + v2nv.sum())}

        # Reference: average across all t
        ref_v1 = np.mean([scores_at_t[t]["v1"] for t in CANDIDATE_TS], axis=0)
        ref_v2 = np.mean([scores_at_t[t]["v2"] for t in CANDIDATE_TS], axis=0)
        n1r = (ref_v1 - ref_v1.min()) / max(ref_v1.max() - ref_v1.min(), 1e-8)
        n2r = (ref_v2 - ref_v2.min()) / max(ref_v2.max() - ref_v2.min(), 1e-8)
        ref_v3 = 0.5 * n1r + 0.5 * n2r

        for t_val in CANDIDATE_TS:
            s = scores_at_t[t_val]
            rows.append({
                "frame": fi, "t": t_val, "suite": args.suite,
                "topk_v1": topk_overlap(ref_v1, s["v1"]),
                "topk_v3": topk_overlap(ref_v3, s["v3"]),
                "spearman_v1": spearman_r(ref_v1, s["v1"]),
                "spearman_v3": spearman_r(ref_v3, s["v3"]),
                "energy": s["energy"],
                "instr": meta["instr"],
            })

        if (fi + 1) % 10 == 0:
            elapsed = time.perf_counter() - t0
            print(f"  [{args.suite}] {fi + 1}/{n_frames} frames, "
                  f"{elapsed / (fi + 1):.1f}s/frame", flush=True)

    # ── Aggregate & save ────────────────────────────────────────────────
    df = pd.DataFrame(rows)
    df.to_csv(out / f"timestep_diag_{args.suite}.csv", index=False)

    # Per-suite summary
    if len(df) == 0:
        print(f"[{args.suite}] No data collected!"); return
    summary = df.groupby("t").agg(
        topk_v1_mean=("topk_v1", "mean"),
        topk_v3_mean=("topk_v3", "mean"),
        spearman_v1_mean=("spearman_v1", "mean"),
        spearman_v3_mean=("spearman_v3", "mean"),
        energy_mean=("energy", "mean"),
    ).reset_index()

    # Composite score (α=0.6 overlap, β=0.4 spearman)
    alpha, beta = 0.6, 0.4
    summary["composite_v3"] = (alpha * summary["topk_v3_mean"]
                               + beta * summary["spearman_v3_mean"])
    best = summary.loc[summary["composite_v3"].idxmax()]
    summary.to_csv(out / f"summary_{args.suite}.csv", index=False)

    elapsed = time.perf_counter() - t0
    print(f"\n[{args.suite}] Done. {n_frames} frames, {elapsed:.1f}s "
          f"({elapsed / n_frames:.1f}s/frame)")
    print(f"  Best t* = {best['t']:.1f}  (composite={best['composite_v3']:.4f})")
    print(f"  topk_v3={best['topk_v3_mean']:.4f}  spearman_v3={best['spearman_v3_mean']:.4f}")
    return summary, best


if __name__ == "__main__":
    main()
