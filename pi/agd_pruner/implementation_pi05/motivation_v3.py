#!/usr/bin/env python3
"""PI0.5 motivation experiment — compares action-gradient vs attention vs random pruning.
Uses VJP-based velocity-field gradient at t=0.3 (validated optimal timestep),
which produces identical token rankings to full-chain grad but is 10× faster.

40 samples (10 per suite). Compares Ours, Action Attention, Text Attention, Random
at 30/50/70/90% prune rates. Measures action-consistency MSE after pruning.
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
    if str(p) not in sys.path: sys.path.insert(0, str(p))

from openpi.models import model as model_lib
from openpi.policies import policy_config
from openpi.training import config as openpi_config
from code_for_analysis.pi05_pruning.offline_action_mse_true_causal import _linen_variables

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
PRUNE_RATES = (0.30, 0.50, 0.70, 0.90)
N_PER_SUITE = 10
FM_T = 0.3  # optimal timestep from analysis


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", default="../outputs/pi05_pruning/motivation_v3")
    p.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero")
    p.add_argument("--cache_dir", default="../outputs/pi05_pruning/stageaware_vjp_true_fm_20260627_0000/feature_cache")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def rank_normalize(scores):
    s = np.asarray(scores, dtype=np.float32)
    if s.size < 2: return np.zeros_like(s)
    return np.argsort(np.argsort(s)).astype(np.float32) / (len(s) - 1)


def load_samples(cache_dir: Path, suite: str, n: int, seed: int):
    idx = json.load(open(cache_dir / "index.json"))
    rng = np.random.RandomState(seed)
    shards = list(idx["shards"]); rng.shuffle(shards)
    out = []
    for si in shards:
        if len(out) >= n: break
        data = torch.load(cache_dir / "shards" / si["file"], map_location="cpu", weights_only=False)
        for rec in data["records"]:
            meta = rec["meta"]
            if meta.get("suite", meta.get("source_suite", "")) != suite: continue
            if len(out) >= n: break
            out.append({"meta": meta, "rec": rec})
    return out


def make_scorer(model):
    """VJP scorer for velocity-field gradient at fixed t."""
    variables = _linen_variables(model.PaliGemma.llm)
    mod = model.PaliGemma.llm.module
    horizon = int(model.action_horizon)
    kernel = jnp.asarray(model.action_out_proj.kernel.value)
    bias = jnp.asarray(model.action_out_proj.bias.value)

    @jax.jit
    def score_fn(prefix_tokens, suffix_tokens, positions, attn_mask, adarms_cond):
        def obj(vars, pt, st, pos, am, ac):
            out, _ = mod.apply(vars, [pt, st], positions=pos, mask=am, adarms_cond=[None, ac])
            ah = out[1][:, -horizon:]
            vel = jnp.einsum("btd,df->btf", ah, kernel) + bias
            return jnp.mean(vel ** 2)
        _, pb = jax.vjp(obj, variables, prefix_tokens, suffix_tokens,
                        positions, attn_mask, adarms_cond)
        g, = pb(jnp.array(1., dtype=jnp.float32))
        return g
    return score_fn


def get_attn_scores(mod, variables, prefix_tokens, suffix_tokens, positions, attn_mask, adarms_cond, vis_idx, vis_valid, attn_type):
    """Extract attention scores from model intermediates."""
    _, state = mod.apply(variables, [prefix_tokens, suffix_tokens],
                         positions=positions, mask=attn_mask, adarms_cond=[None, adarms_cond],
                         mutable=["intermediates"])
    interms = state.get("intermediates", {})
    last_attn = None
    for k in sorted(interms.keys(), reverse=True):
        v = interms[k]
        if isinstance(v, (tuple, list)) and len(v) > 0:
            v0 = v[0]
            if hasattr(v0, 'ndim') and v0.ndim >= 3:
                last_attn = np.asarray(v0)
                break
    if last_attn is None:
        return np.ones(int(np.sum(vis_valid)), dtype=np.float32)

    attn = last_attn.mean(axis=1)  # (B, seq, seq) → (seq, seq)
    attn = attn[0]  # batch dim
    if attn_type == "action":
        scores = attn[-10:, vis_idx].mean(axis=0)
    elif attn_type == "text":
        text_end = min(50, attn.shape[0])
        scores = attn[:text_end, vis_idx].mean(axis=0)
    else:
        scores = attn[:, vis_idx].mean(axis=0)
    return np.asarray(scores[vis_valid], dtype=np.float32)


def main():
    args = parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)

    print("Loading PI0.5 ...", flush=True)
    cfg = openpi_config.get_config("pi05_libero")
    policy = policy_config.create_trained_policy(cfg, args.checkpoint)
    model = policy._model
    print(f"Loaded. horizon={model.action_horizon}, adim={model.action_dim}", flush=True)

    scorer = make_scorer(model)
    horizon = int(model.action_horizon)
    adim = model.action_dim
    variables = _linen_variables(model.PaliGemma.llm)
    mod = model.PaliGemma.llm.module
    kernel = jnp.asarray(model.action_out_proj.kernel.value)
    bias = jnp.asarray(model.action_out_proj.bias.value)

    # Load samples
    all_samples = []
    for suite in SUITES:
        s = load_samples(Path(args.cache_dir), suite, N_PER_SUITE, args.seed)
        all_samples.extend(s)
        print(f"  {suite}: {len(s)}")
    print(f"Total: {len(all_samples)} samples\n", flush=True)

    results = []
    t0 = time.perf_counter()
    methods = ["ours", "action_attn", "text_attn", "random"]

    for si, samp in enumerate(all_samples):
        meta = samp["meta"]
        rec = samp["rec"]
        suite = meta["suite"]
        instr = meta["instruction"][:60]
        print(f"[{si+1}/{len(all_samples)}] {suite} ep={meta['episode_index']} '{instr}...'", flush=True)

        # Build prefix + suffix
        token_feat = jnp.asarray(np.asarray(rec["token_feat"], dtype=np.float32))[None, ...]  # (1,768,2048)
        instr_emb = jnp.asarray(np.asarray(rec["instr_embed"], dtype=np.float32))[None, None, :]  # (1,1,2048)
        prefix_tokens = jnp.concatenate([token_feat, instr_emb], axis=1)  # (1,769,2048)
        vis_valid = np.asarray(rec["valid_token_mask"], dtype=bool)
        n_vis = int(np.sum(vis_valid))
        vis_indices_np = np.where(vis_valid)[0].astype(np.int32)
        vis_indices_jnp = jnp.asarray(vis_indices_np, dtype=jnp.int32)

        # Suffix: prompt embedding from instruction + noise at t=FM_T
        # Reconstruct: use model.PaliGemma.embed_noise() for the noise part
        noise = jax.random.normal(jax.random.key(args.seed * 10000 + si), (1, horizon, adim))
        t_val = jnp.full((1,), FM_T, dtype=jnp.float32)
        noise_emb = model.PaliGemma.embed_noise(noise, t_val)

        # Prompt: tokenize instruction
        prompt_ids = model.PaliGemma.llm.tokenizer(
            meta["instruction"], return_tensors="jax", padding="do_not_pad", add_special_tokens=True)
        prompt_emb = model.PaliGemma.llm.embed_tokens(jnp.asarray(prompt_ids.input_ids))

        # State embedding
        state = jnp.asarray(np.asarray(rec["state"], dtype=np.float32))[None, ...]
        state_emb = model.PaliGemma.embed_state(state)[:, None, :]

        # Observation embedding
        obs_emb = model.PaliGemma.embed_obs(
            jnp.concatenate([jnp.zeros((1, 0, prompt_emb.shape[-1])), state_emb], axis=1))

        suffix_tokens = jnp.concatenate([prompt_emb, obs_emb, noise_emb], axis=1)
        suff_n_prompt = prompt_emb.shape[1]
        suff_n_obs = obs_emb.shape[1]
        suff_n_noise = noise_emb.shape[1]
        suff_len = suff_n_prompt + suff_n_obs + suff_n_noise

        # Positions + attention mask
        full_tokens_len = prefix_tokens.shape[1] + suff_len
        positions = jnp.arange(full_tokens_len)[None, :]
        # Causal attention mask
        attn_mask_4d = jnp.tril(jnp.ones((1, full_tokens_len, full_tokens_len)))
        # ADARMS: None for prefix, [0]*suff_n_prompt+suff_n_obs for non-noise suffix
        adarms_cond = jnp.zeros((suff_n_prompt + suff_n_obs,), dtype=jnp.int32)

        # 1. Compute unpruned velocity
        full_tokens_input = jnp.concatenate([prefix_tokens, suffix_tokens], axis=1)
        outputs, _ = mod.apply(variables, [full_tokens_input, jnp.zeros((1, 0, full_tokens_input.shape[-1]))],
                               positions=positions, mask=attn_mask_4d,
                               adarms_cond=[None, adarms_cond])
        action_hidden = outputs[1][:, -horizon:]
        vel_unpruned = jnp.einsum("btd,df->btf", action_hidden, kernel) + bias
        vel_full = np.asarray(jax.device_get(vel_unpruned), dtype=np.float32)

        # 2. Compute scores
        # Ours: VJP grad of velocity energy at visual tokens
        grad_prefix = scorer(prefix_tokens, suffix_tokens, positions, attn_mask_4d, adarms_cond)
        grad_np = np.asarray(jax.device_get(grad_prefix), dtype=np.float32)
        vis_grads = grad_np[0, vis_indices_np, :]
        grad_norms = np.sqrt(np.sum(vis_grads ** 2, axis=-1) + 1e-20)

        # Action & Text attention from same forward pass
        act_scores = get_attn_scores(mod, variables, prefix_tokens, suffix_tokens,
                                     positions, attn_mask_4d, adarms_cond,
                                     vis_indices_np, vis_valid, "action")
        txt_scores = get_attn_scores(mod, variables, prefix_tokens, suffix_tokens,
                                     positions, attn_mask_4d, adarms_cond,
                                     vis_indices_np, vis_valid, "text")
        rng = np.random.RandomState(args.seed * 10000 + si)
        rnd_scores = rng.rand(n_vis).astype(np.float32)

        all_scores = {
            "ours": grad_norms,
            "action_attn": act_scores,
            "text_attn": txt_scores,
            "random": rnd_scores,
        }

        # 3. Evaluate each method × prune rate
        for method in methods:
            scores = all_scores[method]
            for prune in PRUNE_RATES:
                keep_ratio = 1.0 - prune
                k = max(1, int(n_vis * keep_ratio))
                topk = np.argpartition(-scores, k - 1)[:k]
                keep_vis_idx = vis_indices_np[topk]

                # Build pruned prefix
                pt = np.asarray(jax.device_get(prefix_tokens), dtype=np.float32).copy()
                for vi in range(token_feat.shape[1]):
                    pt[0, vi, :] = 0.0
                for vi in keep_vis_idx:
                    orig = np.asarray(jax.device_get(prefix_tokens), dtype=np.float32)
                    pt[0, vi, :] = orig[0, vi, :]

                # Re-run forward
                ft = jnp.concatenate([jnp.asarray(pt), suffix_tokens], axis=1)
                outputs2, _ = mod.apply(variables, [ft, jnp.zeros((1, 0, ft.shape[-1]))],
                                        positions=positions, mask=attn_mask_4d,
                                        adarms_cond=[None, adarms_cond])
                ah2 = outputs2[1][:, -horizon:]
                vel2 = jnp.einsum("btd,df->btf", ah2, kernel) + bias
                vel2_np = np.asarray(jax.device_get(vel2), dtype=np.float32)
                mse = float(np.mean((vel2_np - vel_full) ** 2))

                results.append({
                    "suite": suite, "ep": meta["episode_index"], "step": meta["step_index"],
                    "method": method, "prune_rate": prune, "mse": mse,
                    "n_vis": n_vis, "n_kept": k, "instruction": instr,
                })
        print(f"  done", flush=True)

    # ── Save ────────────────────────────────────────────────────────
    if not results:
        print("No results!"); return
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0].keys())
        w.writeheader(); w.writerows(results)

    # Summary
    import pandas as pd
    df = pd.DataFrame(results)
    overall = df.groupby(["method", "prune_rate"]).agg(mse_mean=("mse", "mean"), mse_std=("mse", "std")).reset_index()
    overall.to_csv(out / "summary_overall.csv", index=False)

    print("\n=== Results ===")
    for pr in PRUNE_RATES:
        ours = overall[(overall["method"] == "ours") & (overall["prune_rate"] == pr)]["mse_mean"].values[0]
        print(f"\n  Prune {pr:.0%} (Ours={ours:.6f}):")
        for m in methods:
            val = overall[(overall["method"] == m) & (overall["prune_rate"] == pr)]["mse_mean"].values[0]
            print(f"    {m:12s}: {val:.6f}  ratio={val/ours:.1f}x")

    # Bar chart
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        methods_labels = ["Ours", "Action Attn", "Text Attn", "Random"]
        colors = ["#7FBE7A", "#8FBBD3", "#E6B75E", "#D4A0A0"]
        x = np.arange(len(PRUNE_RATES)); width = 0.2

        fig, ax = plt.subplots(figsize=(10, 5.5))
        for mi, (method, label, color) in enumerate(zip(methods, methods_labels, colors)):
            ratios = []
            for pr in PRUNE_RATES:
                our_m = overall[(overall["method"] == "ours") & (overall["prune_rate"] == pr)]["mse_mean"].values[0]
                met_m = overall[(overall["method"] == method) & (overall["prune_rate"] == pr)]["mse_mean"].values[0]
                ratios.append(1.0 if method == "ours" else met_m / max(our_m, 1e-12))
            bars = ax.bar(x + (mi - 1.5) * width, ratios, width, label=label, color=color, edgecolor="white")
            for bar, ratio in zip(bars, ratios):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                        f"{ratio:.1f}x", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels([f"{int(p*100)}%" for p in PRUNE_RATES], fontsize=13)
        ax.set_ylabel("MSE Ratio vs Ours (log scale)", fontsize=14)
        ax.set_xlabel("Pruning Ratio", fontsize=14)
        ax.legend(frameon=False, fontsize=12); ax.grid(axis="y", alpha=0.3); ax.set_yscale("log")
        fig.tight_layout()
        for ext in ["png", "pdf"]:
            fig.savefig(out / f"mse_ratio_vs_ours.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"\nChart saved → {out}")
    except Exception as e:
        print(f"Chart error: {e}")

    print(f"\nTotal: {(time.perf_counter()-t0)/60:.1f}min")


if __name__ == "__main__":
    main()
