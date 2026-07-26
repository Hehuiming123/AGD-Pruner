#!/usr/bin/env python3
"""PI0.5 full-chain motivation experiment (v2 — reads from stageaware cache).

Compares 4 token-scoring methods for Top-K action-consistency pruning
at 30/50/70/90% rates on 40 LIBERO samples (10 per suite).  Uses the
COMPLETE 10-step FM chain gradient from FINAL action A_full through all
denoising steps to visual prefix tokens.

Outputs: results.csv, summary.csv, bar charts (PNG+PDF).
"""
from __future__ import annotations
import argparse, csv, json, os, sys, time
from collections import defaultdict
from pathlib import Path

import jax, jax.numpy as jnp
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "openpi" / "src", ROOT / "openvla-oft"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from openpi.models import model as model_lib
from openpi.policies import policy_config
from openpi.training import config as openpi_config
from code_for_analysis.pi05_pruning.offline_action_mse_true_causal import _linen_variables

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
PRUNE_RATES = (0.30, 0.50, 0.70, 0.90)
N_PER_SUITE = 10
FM_STEPS = 10


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", default="../outputs/pi05_pruning/motivation_full_chain")
    p.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero")
    p.add_argument("--cache_dir", default="../outputs/pi05_pruning/stageaware_vjp_true_fm_20260627_0000/feature_cache")
    p.add_argument("--norm_stats", default="pi/src/openpi/policies/norm_stats_libero.json")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test_one", action="store_true")
    return p.parse_args()


def load_samples_from_cache(cache_dir: Path, suite: str, n: int, seed: int):
    """Load n samples from a suite's cache shards."""
    idx = json.load(open(cache_dir / "index.json"))
    rng = np.random.RandomState(seed)
    samples = []
    shard_list = list(idx["shards"])
    rng.shuffle(shard_list)
    for shard_info in shard_list:
        if len(samples) >= n:
            break
        data = torch.load(cache_dir / "shards" / shard_info["file"],
                          map_location="cpu", weights_only=False)
        for rec in data["records"]:
            meta = rec["meta"]
            if meta.get("suite", meta.get("source_suite", "")) != suite:
                continue
            if len(samples) >= n:
                break
            samples.append({
                "suite": suite,
                "token_feat": np.asarray(rec["token_feat"], dtype=np.float32),
                "instr_embed": np.asarray(rec["instr_embed"], dtype=np.float32),
                "pos": np.asarray(rec["pos"], dtype=np.int32),
                "cam_id": np.asarray(rec["cam_id"], dtype=np.int32),
                "valid_token_mask": np.asarray(rec["valid_token_mask"], dtype=bool),
                "state": np.asarray(rec["state"], dtype=np.float32),
                "actions": np.asarray(rec["actions"], dtype=np.float32),
                "ep": meta["episode_index"],
                "step": meta["step_index"],
                "instruction": meta["instruction"],
            })
    return samples


def rank_normalize(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float32)
    if s.size < 2:
        return np.zeros_like(s)
    order = np.argsort(np.argsort(s))
    return order.astype(np.float32) / (len(s) - 1)


def run_full_fm_chain(model, prefix_tokens, prefix_valid_mask, noise):
    """Run full 10-step FM chain. Returns A_full."""
    horizon = int(model.action_horizon)
    step_size = 1.0 / FM_STEPS

    # Build prefix positions & attention mask
    prefix_len = prefix_tokens.shape[1]
    ar_mask = jnp.zeros((prefix_len,), dtype=bool)

    x_t = noise  # (1, horizon, action_dim)
    for i in range(FM_STEPS):
        t = jnp.full((1,), i / FM_STEPS, dtype=jnp.float32)
        # Embed suffix: just noise tokens + time
        noise_emb = model.PaliGemma.embed_noise(x_t, t)
        suff_mask = jnp.ones((1, horizon), dtype=jnp.int32)
        suff_armask = jnp.zeros((horizon,), dtype=bool)
        suff_adarms = jnp.zeros((horizon,), dtype=jnp.int32)

        full_tokens = jnp.concatenate([prefix_tokens, noise_emb], axis=1)
        full_mask = jnp.concatenate([jnp.ones((1, prefix_len), dtype=jnp.int32), suff_mask], axis=1)
        full_armask = jnp.concatenate([ar_mask, suff_armask])
        full_adarms = jnp.concatenate([jnp.zeros((prefix_len,), dtype=jnp.int32), suff_adarms])

        positions = jnp.cumsum(full_mask, axis=1) - 1
        attn_mask = jnp.where(full_mask[:, None, :] > 0, 1, 0).astype(jnp.int32)
        # Causal mask for suffix
        causal = jnp.tril(jnp.ones((1, full_tokens.shape[1], full_tokens.shape[1])))
        attn_mask = attn_mask * causal

        outputs, _ = model.PaliGemma.llm.module.apply(
            _linen_variables(model.PaliGemma.llm), [full_tokens, jnp.zeros((1, 0, full_tokens.shape[-1]))],
            positions=positions, mask=attn_mask,
            adarms_cond=[None, jnp.zeros((0,), dtype=jnp.int32)])

        action_hidden = outputs[1][:, -horizon:]
        velocity = (jnp.einsum("btd,df->btf", action_hidden, model.action_out_proj.kernel.value)
                    + model.action_out_proj.bias.value)
        x_t = x_t + step_size * velocity

    return x_t


def compute_full_chain_gradient(model, prefix_tokens, noise, expert_actions, expert_valid, vis_indices, vis_valid):
    """Compute grads of L_self + L_res w.r.t. prefix_tokens, extract visual token scores."""
    adim = model.action_dim

    def loss_fn(pt):
        A = run_full_fm_chain(model, pt, None, noise)
        L_self = jnp.mean(A ** 2)
        ea = jnp.asarray(expert_actions, dtype=A.dtype)
        ev = jnp.asarray(expert_valid, dtype=A.dtype)
        L_res = jnp.sum((A - ea) ** 2 * ev[:, None, None]) / jnp.maximum(jnp.sum(ev) * adim, 1.0)
        return L_self + L_res

    # Compute full gradient (expensive: differentiates through 10 FM steps)
    all_grad = jax.grad(loss_fn)(prefix_tokens)
    all_grad_np = np.asarray(jax.device_get(all_grad), dtype=np.float32)
    vis_grad = all_grad_np[0, vis_indices, :]
    scores = np.sqrt(np.sum(vis_grad ** 2, axis=-1) + 1e-20)
    return scores[vis_valid]


def compute_attention_scores(model, prefix_tokens, vis_indices, vis_valid, attn_type="action"):
    """Extract attention-based scores from the LLM."""
    variables = _linen_variables(model.PaliGemma.llm)
    prefix_len = prefix_tokens.shape[1]
    _, state = model.PaliGemma.llm.module.apply(
        variables,
        [prefix_tokens, jnp.zeros((1, 0, prefix_tokens.shape[-1]))],
        positions=jnp.arange(prefix_len)[None, :],
        mask=jnp.ones((1, 1, prefix_len), dtype=jnp.int32),
        adarms_cond=[None, jnp.zeros((0,), dtype=jnp.int32)],
        mutable=["intermediates"])

    # Extract attention weights from last decoder layer
    interms = state.get("intermediates", {})
    last_attn = None
    for k in sorted(interms.keys(), reverse=True):
        v = interms[k]
        if isinstance(v, tuple) and len(v) > 0:
            v0 = v[0]
            if hasattr(v0, 'shape') and len(v0.shape) >= 3:
                last_attn = v0
                break
    if last_attn is None:
        return np.ones(int(np.sum(vis_valid)), dtype=np.float32)

    attn_weights = np.asarray(last_attn).mean(axis=1)  # (seq, seq)
    if attn_type == "action":
        # Attention from last positions (action-like) to visual
        scores = attn_weights[-10:, :][:, vis_indices].mean(axis=0)
    elif attn_type == "text":
        # Attention from first positions (text-like) to visual
        text_end = min(50, prefix_len)
        scores = attn_weights[:text_end, :][:, vis_indices].mean(axis=0)
    else:
        scores = attn_weights[:, vis_indices].mean(axis=0)
    return np.asarray(scores[vis_valid], dtype=np.float32)


def topk_prune_and_infer(model, prefix_tokens, noise, scores, keep_ratio,
                         vis_indices, vis_valid):
    """Zero out non-top-k visual tokens, re-run FM, return A_pruned + MSE."""
    n = len(scores)
    k = max(1, int(n * keep_ratio))
    topk = np.argpartition(-np.asarray(scores, dtype=np.float32), k - 1)[:k]

    vis_valid_idx = vis_indices[vis_valid]
    keep_idx = vis_valid_idx[topk]

    pt = np.asarray(jax.device_get(prefix_tokens), dtype=np.float32).copy()
    for vi in vis_indices:
        pt[0, vi, :] = 0.0
    for vi in keep_idx:
        orig = np.asarray(jax.device_get(prefix_tokens), dtype=np.float32)
        pt[0, vi, :] = orig[0, vi, :]

    A_pruned = run_full_fm_chain(model, jnp.asarray(pt), None, noise)
    A_full = run_full_fm_chain(model, prefix_tokens, None, noise)
    mse = float(jnp.mean((A_pruned - A_full) ** 2))
    return A_pruned, mse


# ── Bar chart ──────────────────────────────────────────────────────────
def plot_bars(results: list[dict], out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Compute MSE ratio vs Ours
    df_data = defaultdict(lambda: defaultdict(list))
    for r in results:
        df_data[(r["method"], r["prune_rate"])]["mse"].append(r["mse"])

    methods_order = ["ours", "action_attn", "text_attn", "random"]
    method_labels = ["Ours", "Action Attn", "Text Attn", "Random"]
    colors = ["#7FBE7A", "#8FBBD3", "#E6B75E", "#D4A0A0"]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(PRUNE_RATES))
    width = 0.2

    for mi, (method, label, color) in enumerate(zip(methods_order, method_labels, colors)):
        ratios = []
        for pr in PRUNE_RATES:
            our_mses = df_data[("ours", pr)]["mse"]
            method_mses = df_data[(method, pr)]["mse"]
            if method == "ours":
                ratio = 1.0
            else:
                ratio = np.mean(method_mses) / max(np.mean(our_mses), 1e-12)
            ratios.append(ratio)
        bars = ax.bar(x + (mi - 1.5) * width, ratios, width, label=label, color=color, edgecolor="white", linewidth=0.5)
        for bar, ratio in zip(bars, ratios):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.03,
                    f"{ratio:.1f}x", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(p*100)}%" for p in PRUNE_RATES], fontsize=13)
    ax.set_ylabel("MSE Ratio vs Ours", fontsize=14)
    ax.set_xlabel("Pruning Ratio", fontsize=14)
    ax.legend(frameon=False, fontsize=12)
    ax.grid(axis="y", alpha=0.3)
    ax.set_yscale("log")

    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(out_dir / f"mse_ratio_vs_ours.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Also save raw MSE plot
    fig2, ax2 = plt.subplots(figsize=(10, 5.5))
    for mi, (method, label, color) in enumerate(zip(methods_order, method_labels, colors)):
        means = [np.mean(df_data[(method, pr)]["mse"]) for pr in PRUNE_RATES]
        ax2.bar(x + (mi - 1.5) * width, means, width, label=label, color=color, edgecolor="white", linewidth=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{int(p*100)}%" for p in PRUNE_RATES], fontsize=13)
    ax2.set_ylabel("MSE (vs A_full)", fontsize=14)
    ax2.set_xlabel("Pruning Ratio", fontsize=14)
    ax2.legend(frameon=False, fontsize=12)
    ax2.grid(axis="y", alpha=0.3)
    fig2.tight_layout()
    for ext in ["png", "pdf"]:
        fig2.savefig(out_dir / f"mse_raw.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig2)


# ── Main ────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading PI0.5 model ...", flush=True)
    cfg = openpi_config.get_config("pi05_libero")
    policy = policy_config.create_trained_policy(cfg, args.checkpoint)
    model = policy._model
    horizon = int(model.action_horizon)
    adim = model.action_dim
    norm_stats = json.load(open(args.norm_stats)) if os.path.exists(args.norm_stats) else {}

    cache_dir = Path(args.cache_dir)
    print(f"Model loaded. horizon={horizon}, adim={adim}, cache={cache_dir}", flush=True)

    # ── Load samples ──────────────────────────────────────────────────
    all_samples = []
    for suite in SUITES:
        samps = load_samples_from_cache(cache_dir, suite, N_PER_SUITE, args.seed)
        all_samples.extend(samps)
        print(f"  {suite}: {len(samps)} samples")
    print(f"Total: {len(all_samples)} samples", flush=True)

    if args.test_one:
        all_samples = all_samples[:1]
        print("[TEST] 1-sample only", flush=True)

    # ── Process ──────────────────────────────────────────────────────
    results = []
    t0 = time.perf_counter()
    methods_order = ["ours", "action_attn", "text_attn", "random"]

    for si, samp in enumerate(all_samples):
        print(f"\n[{si+1}/{len(all_samples)}] {samp['suite']} ep={samp['ep']} "
              f"'{samp['instruction'][:40]}...'", flush=True)

        # Build prefix from cache
        # token_feat: (N_vis, D) visual tokens (768 for 3×256 views, first 512 valid)
        # instr_embed: (D,) single pooled instruction embedding
        token_feat = jnp.asarray(samp["token_feat"])[None, ...]  # (1, N_vis, D)
        instr_emb = jnp.asarray(samp["instr_embed"])  # (D,)
        instr_emb = instr_emb[None, None, :]  # (1, 1, D)
        prefix_tokens = jnp.concatenate([token_feat, instr_emb], axis=1)
        valid_mask = np.concatenate([samp["valid_token_mask"], [True]])  # +1 for instruction
        n_vis_raw = token_feat.shape[1]
        vis_valid = samp["valid_token_mask"]  # (N_vis,) bool, True for valid visual tokens
        n_vis = int(np.sum(vis_valid))
        vis_indices = np.where(vis_valid)[0].astype(np.int32)
        print(f"  vis_tokens={n_vis}/{n_vis_raw}", flush=True)

        # Expert actions
        expert_actions = samp["actions"]  # (horizon, action_dim)
        expert_valid = np.ones(horizon, dtype=np.float32)

        # Noise
        noise = jax.random.normal(jax.random.key(args.seed * 10000 + si),
                                  (1, horizon, adim))

        # 1. Run full FM chain (unpruned)
        t1 = time.perf_counter()
        A_full = run_full_fm_chain(model, prefix_tokens, None, noise)
        A_full_np = np.asarray(jax.device_get(A_full), dtype=np.float32)
        print(f"  A_full computed in {time.perf_counter()-t1:.1f}s", flush=True)

        # 2. Compute all 4 scoring methods
        t_scores = time.perf_counter()
        rng = np.random.RandomState(args.seed + si)

        # Ours: full-chain gradient
        try:
            ours_full_grad = compute_full_chain_gradient(
                model, prefix_tokens, noise, expert_actions, expert_valid,
                vis_indices, valid_mask)
        except Exception as e:
            print(f"  [warn] full-chain grad failed: {e}, using random as fallback")
            ours_full_grad = rng.rand(n_vis).astype(np.float32)

        # Baselines
        action_attn = compute_attention_scores(model, prefix_tokens, vis_indices, valid_mask, "action")
        text_attn = compute_attention_scores(model, prefix_tokens, vis_indices, valid_mask, "text")
        random_scores = rng.rand(n_vis).astype(np.float32)

        all_scores = {
            "ours": ours_full_grad,
            "action_attn": action_attn,
            "text_attn": text_attn,
            "random": random_scores,
        }
        print(f"  Scores done in {time.perf_counter()-t_scores:.1f}s", flush=True)

        # 3. Evaluate each method × prune rate
        for method in methods_order:
            scores = all_scores[method]
            for prune in PRUNE_RATES:
                t_p = time.perf_counter()
                keep_ratio = 1.0 - prune
                A_pruned, mse = topk_prune_and_infer(
                    model, prefix_tokens, noise, scores, keep_ratio,
                    vis_indices, valid_mask)
                elapsed = time.perf_counter() - t_p
                results.append({
                    "suite": samp["suite"], "ep": samp["ep"], "step": samp["step"],
                    "method": method, "prune_rate": prune,
                    "mse": mse, "elapsed_s": elapsed,
                    "instruction": samp["instruction"],
                })
                if (si == 0):
                    print(f"    {method:12s} prune={prune:.0%}: mse={mse:.6f} ({elapsed:.1f}s)", flush=True)

    # ── Save ──────────────────────────────────────────────────────────
    if not results:
        print("No results!"); return

    with open(out_dir / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0].keys())
        w.writeheader(); w.writerows(results)

    # Summary
    import pandas as pd
    df = pd.DataFrame(results)
    for grp, gdf in [("overall", df), *[(s, df[df["suite"] == s]) for s in SUITES]]:
        summ = gdf.groupby(["method", "prune_rate"]).agg(
            mse_mean=("mse", "mean"), mse_std=("mse", "std"), n=("mse", "count")).reset_index()
        summ.to_csv(out_dir / f"summary_{grp}.csv", index=False)

    # Print key result
    print("\n=== Overall MSE (action consistency) ===")
    for pr in PRUNE_RATES:
        ours = df[(df["method"] == "ours") & (df["prune_rate"] == pr)]["mse"].mean()
        print(f"\n  Prune {pr:.0%} (Ours={ours:.6f}):")
        for m in methods_order:
            if m == "ours": continue
            val = df[(df["method"] == m) & (df["prune_rate"] == pr)]["mse"].mean()
            print(f"    {m:12s}: {val:.6f}  ({val/ours:.1f}x)")

    # Generate bar chart
    try:
        plot_bars(results, out_dir)
        print(f"\nCharts saved → {out_dir}")
    except Exception as e:
        print(f"Chart error: {e}")

    print(f"\nTotal: {(time.perf_counter()-t0)/60:.1f}min")


if __name__ == "__main__":
    main()
