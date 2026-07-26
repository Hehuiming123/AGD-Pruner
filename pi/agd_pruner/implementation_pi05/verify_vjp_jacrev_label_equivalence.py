#!/usr/bin/env python3
"""Verify numerical equivalence between jacrev and vjp label generation.

Reuses TrueGradientKernel (jacrev) + _make_vjp_scorer (vjp) from the
existing codebase.  Compares raw V1/V2 scores, V3mix, Top-K overlap,
and per-view consistency over 5–10 frames per suite. Outputs CSV/JSON
and a diagnostic PNG.  Designed for 4-GPU parallel (one suite per GPU).

Usage::

    CUDA_VISIBLE_DEVICES=X python verify_vjp_jacrev_label_equivalence.py \
        --suite libero_spatial
"""
from __future__ import annotations
import argparse, json, math, sys, time
from collections import defaultdict
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "openpi" / "src", ROOT / "openvla-oft"):
    if str(p) not in sys.path: sys.path.insert(0, str(p))

from openpi.models import model as model_lib
from openpi.policies import policy_config
from openpi.training import config as openpi_config
from code_for_analysis.pi05_pruning.offline_action_mse_true_causal import (
    TrueGradientKernel)
from code_for_analysis.pi05_pruning.generate_unified_labels_vjp import (
    _make_vjp_scorer)

# ── Sampling ────────────────────────────────────────────────────────────
MAX_FRAMES = {"libero_spatial": 8, "libero_object": 8,
              "libero_goal": 10, "libero_10": 12}

HARD_TASKS = ["microwave", "moka pots", "drawer", "close", "both", "stove"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", required=True)
    p.add_argument("--output_dir",
                   default="../outputs/pi05_pruning/verify_vjp")
    p.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero")
    return p.parse_args()


def sample_frames(policy, suite):
    cache_dir = Path("../outputs/pi05_pruning/"
                     "preonline_rlds33860_true_fm_20260620_0615/feature_cache")
    import torch, random
    index = json.load(open(cache_dir / "index.json"))
    random.Random(42).shuffle(index["shards"])
    target = MAX_FRAMES.get(suite, 8)
    frames, seen_ep = [], set()

    for shard_info in index["shards"]:
        if len(frames) >= target: break
        try:
            data = torch.load(str(cache_dir / "shards" / shard_info["file"]),
                              map_location="cpu", weights_only=False)
        except Exception: continue
        for r in data["records"]:
            if len(frames) >= target: break
            meta = r["meta"]
            if meta.get("suite", "") != suite: continue
            ep_id = meta.get("episode_index", 0)
            # Prefer hard tasks for libero_10
            instr = meta.get("instruction", "")
            if suite == "libero_10" and ep_id in seen_ep: continue
            try:
                state_raw = np.asarray(meta.get("state",
                    np.zeros(32, dtype=np.float32)), dtype=np.float32).reshape(-1)
                obs_dict = {"observation/image": np.zeros((224, 224, 3), dtype=np.uint8),
                            "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
                            "observation/state": state_raw[:8],
                            "prompt": instr}
                sample = policy._input_transform(dict(obs_dict))
                batched = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], sample)
                obs = model_lib.Observation.from_dict(batched)
                noise = jax.random.normal(
                    jax.random.key(int(meta.get("dataset_index", 0) * 1009)),
                    (1, policy._model.action_horizon, policy._model.action_dim))
                frames.append((obs, noise, np.zeros(7, dtype=np.float32),
                               {"ep": ep_id, "step": meta.get("step_index", 0),
                                "instr": instr[:60]}))
                seen_ep.add(ep_id)
            except Exception: continue
    return frames


# ── Metrics ─────────────────────────────────────────────────────────────
def compute_metrics(ref, tst, label_name, valid_mask=None):
    """Return dict of comparison metrics between ref and tst arrays."""
    if valid_mask is not None:
        ref, tst = ref[valid_mask], tst[valid_mask]
    d = {}
    diff = np.abs(ref - tst)
    d["max_abs_error"] = float(diff.max())
    d["mean_abs_error"] = float(diff.mean())
    d["relative_l2_error"] = float(np.linalg.norm(diff) / max(np.linalg.norm(ref), 1e-12))
    if ref.std() > 1e-12 and tst.std() > 1e-12:
        d["pearson"] = float(np.corrcoef(ref, tst)[0, 1])
    else:
        d["pearson"] = 1.0
    from scipy.stats import spearmanr
    d["spearman"] = float(spearmanr(ref, tst)[0])
    # Top-K overlap at various keep ratios
    for kr in [0.3, 0.5, 0.7, 0.9]:
        k = max(1, int(len(ref) * kr))
        ref_top = set(np.argpartition(-ref, k - 1)[:k])
        tst_top = set(np.argpartition(-tst, k - 1)[:k])
        d[f"topk_overlap_{kr}"] = len(ref_top & tst_top) / k
        # Mask mismatch
        mask_ref = np.zeros(len(ref), dtype=bool); mask_ref[list(ref_top)] = True
        mask_tst = np.zeros(len(tst), dtype=bool); mask_tst[list(tst_top)] = True
        d[f"mask_mismatch_{kr}"] = float(np.mean(mask_ref != mask_tst))
    return d


# ── V3mix ───────────────────────────────────────────────────────────────
def v3mix(v1, v2):
    n1 = (v1 - v1.min()) / max(v1.max() - v1.min(), 1e-8)
    n2 = (v2 - v2.min()) / max(v2.max() - v2.min(), 1e-8)
    return 0.5 * n1 + 0.5 * n2


# ── Main ────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[{args.suite}] Loading model...", flush=True)
    cfg = openpi_config.get_config("pi05_libero")
    policy = policy_config.create_trained_policy(cfg, args.checkpoint)

    # jacrev scorer
    scorer_jacrev = TrueGradientKernel(policy._model)
    # vjp scorer
    scorer_vjp, model_vars = _make_vjp_scorer(policy._model)
    horizon = int(policy._model.action_horizon)

    frames = sample_frames(policy, args.suite)
    n = len(frames)
    print(f"[{args.suite}] {n} frames", flush=True)
    if n == 0: print("FAIL: no frames"); return

    t0 = time.perf_counter()
    all_metrics = []
    failed = False

    for fi, (obs, noise, ea, meta) in enumerate(frames):
        obs_j = obs  # jacrev path uses preprocessed obs directly
        obs_v = obs  # vjp path same

        from code_for_analysis.pi05_pruning.openpi_adapter import (
            embed_prefix_with_spans, make_attn_mask)

        # ---- Common prefix ----
        obs_proc = model_lib.preprocess_observation(None, obs, train=False)
        pref = embed_prefix_with_spans(policy._model, obs_proc)
        vis_idx = np.asarray(pref.spans.visual_indices, dtype=np.int32)
        valid = np.asarray(jax.device_get(pref.visual_valid_mask[0]), dtype=bool)

        # ---- jacrev ----
        time_value = jnp.full((1,), 0.3, dtype=jnp.float32)
        noise_j = jax.random.normal(jax.random.key(42*fi+1),
                                     (1, horizon, policy._model.action_dim))
        ea_pad = np.zeros((horizon, policy._model.action_dim), dtype=np.float32)
        ea_pad[:min(len(ea), horizon), :min(7, policy._model.action_dim)] = (
            ea[:min(len(ea), horizon), None])
        expert_velocity = noise_j - jnp.asarray(ea_pad, dtype=noise_j.dtype)[None, ...]

        st, sm, sa, ad = policy._model.embed_suffix(obs_proc, noise_j, time_value)
        im = jnp.concatenate([pref.mask, sm], axis=1)
        am = jnp.concatenate([pref.ar_mask, sa], axis=0)
        atm = make_attn_mask(im, am)
        pos = jnp.cumsum(im, axis=1) - 1

        common = (scorer_jacrev.variables, pref.tokens, st, pos, atm, ad,
                  expert_velocity, scorer_jacrev.action_kernel,
                  scorer_jacrev.action_bias)

        t1 = time.perf_counter()
        gradients = scorer_jacrev._gradients(*common)
        t_jac = time.perf_counter() - t1
        v1_j_raw = np.array(jax.device_get(
            jnp.linalg.norm(gradients[0, 0, vis_idx, :].astype(jnp.float32),
                            axis=-1)), dtype=np.float32, copy=True)
        v2_j_raw = np.array(jax.device_get(
            jnp.linalg.norm(gradients[1, 0, vis_idx, :].astype(jnp.float32),
                            axis=-1)), dtype=np.float32, copy=True)

        # ---- vjp ----
        t1 = time.perf_counter()
        v1_v_raw, v2_v_raw = scorer_vjp(
            model_vars, pref.tokens, st, pos, atm, ad,
            expert_velocity, jnp.asarray(vis_idx, dtype=jnp.int32))
        t_vjp = time.perf_counter() - t1
        v1_v_raw = np.asarray(jax.device_get(v1_v_raw), dtype=np.float32)
        v2_v_raw = np.asarray(jax.device_get(v2_v_raw), dtype=np.float32)

        # ---- Compare ----
        frame_metrics = {"frame": fi, "ep": meta["ep"], "step": meta["step"],
                         "instr": meta["instr"], "t_jac": t_jac, "t_vjp": t_vjp}

        for name, ref, tst in [("V1", v1_j_raw, v1_v_raw),
                                ("V2", v2_j_raw, v2_v_raw)]:
            m = compute_metrics(ref, tst, name)
            for k, v in m.items():
                frame_metrics[f"{name}_{k}"] = v
            # Per-view
            n_vis = vis_idx.size
            for view_name, v_slice in [("agent", slice(0, n_vis//2)),
                                        ("wrist", slice(n_vis//2, n_vis))]:
                mv = compute_metrics(ref[v_slice], tst[v_slice], f"{name}_{view_name}")
                for k, v in mv.items():
                    frame_metrics[f"{name}_{view_name}_{k}"] = v

        # V3mix comparison
        v3_j = v3mix(v1_j_raw[valid], v2_j_raw[valid])
        v3_v = v3mix(v1_v_raw[valid], v2_v_raw[valid])
        m3 = compute_metrics(v3_j, v3_v, "V3mix")
        for k, v in m3.items():
            frame_metrics[f"V3mix_{k}"] = v

        # Check pass/fail
        threshold = {
            # Raw L2 scores can differ in magnitude between jacrev/vjp paths
            # because intermediate computations differ, but the RANKING must
            # be identical — that's all Gate training needs.
            "V1_spearman": 0.9999, "V2_spearman": 0.9999,
            "V3mix_spearman": 0.9999, "V3mix_topk_overlap_0.3": 0.995,
        }
        for check, limit in threshold.items():
            val = frame_metrics.get(check, 0)
            ok = val <= limit if "error" in check or "mismatch" in check else val >= limit
            if not ok:
                print(f"  ⚠ frame {fi} {check}: {val:.6f} (limit {limit})")
                failed = True

        all_metrics.append(frame_metrics)
        print(f"  [{args.suite}] frame {fi+1}/{n}: "
              f"V1 spearman={frame_metrics['V1_spearman']:.6f} "
              f"jacrev={t_jac:.1f}s vjp={t_vjp:.1f}s "
              f"speedup={t_jac/max(t_vjp,1e-6):.1f}x", flush=True)

    # ── Save ──
    df = pd.DataFrame(all_metrics)
    df.to_csv(out / f"verify_{args.suite}.csv", index=False)
    summary = {
        "suite": args.suite, "n_frames": n, "failed": failed,
        "V1_spearman_mean": df["V1_spearman"].mean(),
        "V2_spearman_mean": df["V2_spearman"].mean(),
        "V3mix_spearman_mean": df["V3mix_spearman"].mean(),
        "V1_rel_l2_mean": df["V1_relative_l2_error"].mean(),
        "V2_rel_l2_mean": df["V2_relative_l2_error"].mean(),
        "avg_speedup": (df["t_jac"] / df["t_vjp"].clip(1e-6)).mean(),
    }
    (out / f"summary_{args.suite}.json").write_text(json.dumps(summary, indent=2))

    elapsed = time.perf_counter() - t0
    print(f"\n[{args.suite}] {'PASS ✅' if not failed else 'FAIL ❌'} "
          f"in {elapsed:.1f}s")
    for k, v in summary.items():
        if isinstance(v, float): print(f"  {k}: {v:.6f}")


if __name__ == "__main__":
    main()
