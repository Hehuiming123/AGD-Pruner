#!/usr/bin/env python3
"""PI0.5 motivation: Ours vs Action Attn vs Text Attn vs Random Top-K pruning.
Reuses the working VJP pipeline from analyze_fm_timestep_prior.py.
40 samples from RLDS, full observation-based prefix+suffix via working embed functions.
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np, tensorflow as tf

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "openpi" / "src", ROOT / "openvla-oft"):
    if str(p) not in sys.path: sys.path.insert(0, str(p))

from openpi.models import model as model_lib
from openpi.policies import policy_config
from openpi.training import config as openpi_config
from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes, sample_indices
from code_for_analysis.pi05_pruning.extract_rlds_feature_cache import raw_to_policy_obs
from code_for_analysis.pi05_pruning.offline_action_mse_true_causal import _linen_variables
from code_for_analysis.pi05_pruning.openpi_adapter import embed_prefix_with_spans, make_attn_mask

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
PRUNE_RATES = (0.30, 0.50, 0.70, 0.90)
N_PER_SUITE = 10
FM_T = 0.3


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", default="../outputs/pi05_pruning/motivation_libero")
    p.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero")
    p.add_argument("--rlds_root", default="data/modified_libero_rlds")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def rank_normalize(scores):
    s = np.asarray(scores, dtype=np.float32)
    if s.size < 2: return np.zeros_like(s)
    return np.argsort(np.argsort(s)).astype(np.float32) / (len(s) - 1)


def sample_frames(episodes, suite: str, n: int, seed: int):
    """Sample n frames from a TFDS episode list."""
    rng = np.random.RandomState(seed)
    rng.shuffle(episodes)
    frames = []
    for ep in episodes:
        if len(frames) >= n: break
        steps = [step for step in iter(ep["steps"])]  # TFDS dataset iter
        T = len(steps)
        if T < 5: continue
        # Pick a middle step
        mid = int(T * 0.4 + rng.randint(0, int(T * 0.2)))
        mid = max(1, min(T - 2, mid))
        try:
            payload = extract_step_payload(steps[mid])
            if payload is None: continue
            # Get expert actions from next steps
            actions_list = []
            for i in range(10):
                si = min(mid + 1 + i, T - 1)
                actions_list.append(steps[si]["action"].numpy())
            frames.append({
                "payload": payload,
                "instr": steps[0]["language_instruction"].numpy().decode("utf-8")
                         if hasattr(steps[0]["language_instruction"], "numpy") else str(steps[0].get("language_instruction", "")),
                "suite": suite,
                "ep_len": T,
                "step": mid,
                "actions": np.array(actions_list, dtype=np.float32),
            })
        except Exception as e:
            continue
    return frames[:n]


def make_scorer(model):
    variables = _linen_variables(model.PaliGemma.llm)
    mod = model.PaliGemma.llm.module
    horizon = int(model.action_horizon)
    kernel = jnp.asarray(model.action_out_proj.kernel.value)
    bias = jnp.asarray(model.action_out_proj.bias.value)

    @jax.jit
    def fn(prefix_tokens, suffix_tokens, positions, attn_mask, adarms_cond):
        def obj(pt):
            out, _ = mod.apply(variables, [pt, suffix_tokens],
                               positions=positions, mask=attn_mask,
                               adarms_cond=[None, adarms_cond])
            ah = out[1][:, -horizon:]
            vel = jnp.einsum("btd,df->btf", ah, kernel) + bias
            return jnp.mean(vel ** 2).astype(jnp.float32)
        return jax.grad(obj)(prefix_tokens)
    return fn


def get_attn_from_pass(mod, variables, prefix_tokens, suffix_tokens, positions,
                       attn_mask, adarms_cond, vis_indices, vis_valid, attn_type):
    """Extract attention scores from a single forward pass."""
    _, state = mod.apply(variables, [prefix_tokens, suffix_tokens],
                         positions=positions, mask=attn_mask,
                         adarms_cond=[None, adarms_cond], mutable=["intermediates"])
    interms = state.get("intermediates", {})
    last = None
    for k in sorted(interms.keys(), reverse=True):
        v = interms[k]
        if isinstance(v, (tuple, list)) and len(v) > 0 and hasattr(v[0], 'ndim') and v[0].ndim >= 3:
            last = np.asarray(v[0]); break
    if last is None: return np.ones(int(np.sum(vis_valid)), dtype=np.float32)
    attn = last.mean(axis=1)[0]  # (seq, seq)
    if attn_type == "action":
        scores = attn[-10:, vis_indices].mean(axis=0)
    elif attn_type == "text":
        text_end = min(50, attn.shape[0])
        scores = attn[:text_end, vis_indices].mean(axis=0)
    else:
        scores = attn[:, vis_indices].mean(axis=0)
    return np.asarray(scores[vis_valid], dtype=np.float32)


def main():
    args = parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)

    print("Loading PI0.5 ...", flush=True)
    cfg = openpi_config.get_config("pi05_libero")
    policy = policy_config.create_trained_policy(cfg, args.checkpoint)
    model = policy._model
    scorer = make_scorer(model)
    horizon = int(model.action_horizon)
    adim = model.action_dim
    variables = _linen_variables(model.PaliGemma.llm)
    mod = model.PaliGemma.llm.module
    kernel = jnp.asarray(model.action_out_proj.kernel.value)
    bias = jnp.asarray(model.action_out_proj.bias.value)
    print(f"Loaded. horizon={horizon}, adim={adim}", flush=True)

    # Load norm stats
    norm_path = "pi/src/openpi/policies/norm_stats_libero.json"
    norm_stats = json.load(open(norm_path)) if os.path.exists(norm_path) else {"action": {"mean": [0]*7, "std": [1]*7}}
    act_mean = np.array(norm_stats["action"]["mean"], dtype=np.float32)
    act_std = np.array(norm_stats["action"]["std"], dtype=np.float32)

    rlds_base = Path(args.rlds_root)

    # Sample frames
    all_frames = []
    for suite in SUITES:
        _, _, ds = iter_rlds_episodes(str(rlds_base), suite)
        # TFDS dataset: iterate to collect episodes as lists
        episodes = []
        for ep in tf.data.Dataset.__iter__(ds):
            episodes.append(ep)
        frames = sample_frames(episodes, suite, N_PER_SUITE, args.seed)
        all_frames.extend(frames)
        print(f"  {suite}: {len(frames)} frames")
    print(f"Total: {len(all_frames)} samples\n", flush=True)

    results = []
    t0 = time.perf_counter()
    methods = ["ours", "action_attn", "text_attn", "random"]

    for si, frame in enumerate(all_frames):
        instr = frame["instr"][:60]
        suite = frame["suite"]
        print(f"[{si+1}/{len(all_frames)}] {suite} '{instr}...'", flush=True)

        t1 = time.perf_counter()
        # Build observation
        raw_obs = raw_to_policy_obs(frame["payload"])
        sample = policy._input_transform(dict(raw_obs))
        batched = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], sample)
        obs = model_lib.Observation.from_dict(batched)

        # Embed prefix & suffix
        prefix_bundle = embed_prefix_with_spans(model, obs)
        vis_valid = np.asarray(jax.device_get(prefix_bundle.visual_valid_mask[0]), dtype=bool)
        n_vis = int(np.sum(vis_valid))
        vis_indices_np = np.asarray(prefix_bundle.spans.visual_indices, dtype=np.int32)

        noise = jax.random.normal(jax.random.key(args.seed * 10000 + si),
                                  (1, horizon, adim))
        t_val = jnp.full((1,), FM_T, dtype=jnp.float32)
        st, sm, sa, ad = model.embed_suffix(obs, noise, t_val)

        # Full forward pass positions & attention
        im = jnp.concatenate([prefix_bundle.mask, sm], axis=1)
        am = jnp.concatenate([prefix_bundle.ar_mask, sa])
        atm = make_attn_mask(im, am)
        pos = jnp.cumsum(im, axis=1) - 1

        # 1. Compute unpruned velocity
        # PI0.5: prefix and suffix go as a LIST to the LLM (different dimensions)
        outputs, _ = mod.apply(variables,
                               [prefix_bundle.tokens, st],
                               positions=pos, mask=atm,
                               adarms_cond=[None, ad])
        ah = outputs[1][:, -horizon:]
        vel_full = jnp.einsum("btd,df->btf", ah, kernel) + bias
        vel_full_np = np.asarray(jax.device_get(vel_full), dtype=np.float32)

        # 2. Ours: VJP grad
        full_grad = scorer(prefix_bundle.tokens, st, pos, atm, ad)
        full_grad_np = np.asarray(jax.device_get(full_grad), dtype=np.float32)[0]
        grad_vis = full_grad_np[vis_indices_np, :].astype(np.float32)
        ours_scores_np = np.sqrt(np.sum(grad_vis ** 2, axis=-1) + 1e-20)

        # 3. Attention scores
        act_scores = get_attn_from_pass(mod, variables, prefix_bundle.tokens, st, pos,
                                        atm, ad, vis_indices_np, vis_valid, "action")
        txt_scores = get_attn_from_pass(mod, variables, prefix_bundle.tokens, st, pos,
                                        atm, ad, vis_indices_np, vis_valid, "text")
        rng = np.random.RandomState(args.seed * 10000 + si)
        rnd_scores = rng.rand(n_vis).astype(np.float32)

        all_scores = {"ours": ours_scores_np, "action_attn": act_scores,
                      "text_attn": txt_scores, "random": rnd_scores}

        # 4. Evaluate each method × prune rate
        for method in methods:
            scores = all_scores[method]
            for prune in PRUNE_RATES:
                keep_ratio = 1.0 - prune
                k = max(1, int(n_vis * keep_ratio))
                topk = np.argpartition(-scores, k - 1)[:k]

                # Zero-out non-kept visual tokens
                prefix_pruned = np.asarray(jax.device_get(prefix_bundle.tokens), dtype=np.float32).copy()
                for idx in vis_indices_np:
                    prefix_pruned[0, idx, :] = 0.0
                for idx in vis_indices_np[topk]:
                    orig = np.asarray(jax.device_get(prefix_bundle.tokens), dtype=np.float32)
                    prefix_pruned[0, idx, :] = orig[0, idx, :]

                # Re-run forward (LIST format for PI0.5)
                outputs2, _ = mod.apply(variables,
                                        [jnp.asarray(prefix_pruned), st],
                                        positions=pos, mask=atm,
                                        adarms_cond=[None, ad])
                ah2 = outputs2[1][:, -horizon:]
                vel2 = jnp.einsum("btd,df->btf", ah2, kernel) + bias
                vel2_np = np.asarray(jax.device_get(vel2), dtype=np.float32)
                mse = float(np.mean((vel2_np - vel_full_np) ** 2))

                # Also compute expert MSE
                expert_actions = frame["actions"]  # (horizon, 7)
                expert_norm = (expert_actions - act_mean) / (act_std + 1e-6)
                expert_padded = np.pad(expert_norm, ((0, 0), (0, adim - 7)))
                mse_expert = float(np.mean((vel2_np - expert_padded[None, ...]) ** 2))

                results.append({
                    "suite": suite, "step": frame["step"], "method": method,
                    "prune_rate": prune, "mse": mse, "mse_expert": mse_expert,
                    "n_vis": n_vis, "n_kept": k, "instruction": instr,
                })
        elapsed = time.perf_counter() - t1
        print(f"  done in {elapsed:.1f}s", flush=True)

    # ── Save ───────────────────────────────────────────────────────
    import csv as _csv
    if not results:
        print("No results!"); return
    with open(out / "results.csv", "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=results[0].keys())
        w.writeheader(); w.writerows(results)

    import pandas as pd
    df = pd.DataFrame(results)
    overall = df.groupby(["method", "prune_rate"]).agg(
        mse_mean=("mse", "mean"), mse_std=("mse", "std")).reset_index()
    overall.to_csv(out / "summary_overall.csv", index=False)

    print("\n=== Results ===")
    for pr in PRUNE_RATES:
        ours_m = overall[(overall["method"] == "ours") & (overall["prune_rate"] == pr)]["mse_mean"].values[0]
        print(f"\n  Prune {pr:.0%}:")
        for m in methods:
            vm = overall[(overall["method"] == m) & (overall["prune_rate"] == pr)]["mse_mean"].values[0]
            print(f"    {m:12s}: {vm:.6f}  ({vm/ours_m:.1f}x vs Ours)")

    # Bar chart
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        labels = ["Ours", "Action Attn", "Text Attn", "Random"]
        colors = ["#7FBE7A", "#8FBBD3", "#E6B75E", "#D4A0A0"]
        fig, ax = plt.subplots(figsize=(10, 5.5))
        x = np.arange(len(PRUNE_RATES)); w = 0.2
        for mi, (method, lb, c) in enumerate(zip(methods, labels, colors)):
            ratios = []
            for pr in PRUNE_RATES:
                om = overall[(overall["method"] == "ours") & (overall["prune_rate"] == pr)]["mse_mean"].values[0]
                vm = overall[(overall["method"] == method) & (overall["prune_rate"] == pr)]["mse_mean"].values[0]
                ratios.append(1.0 if method == "ours" else vm / max(om, 1e-12))
            bars = ax.bar(x + (mi - 1.5) * w, ratios, w, label=lb, color=c, edgecolor="white")
            for bar, r in zip(bars, ratios):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                        f"{r:.1f}x", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels([f"{int(p*100)}%" for p in PRUNE_RATES], fontsize=13)
        ax.set_ylabel("MSE Ratio vs Ours (log scale)", fontsize=14)
        ax.set_xlabel("Pruning Ratio", fontsize=14)
        ax.legend(frameon=False, fontsize=12); ax.grid(axis="y", alpha=0.3); ax.set_yscale("log")
        fig.tight_layout()
        for ext in ["png", "pdf"]:
            fig.savefig(out / f"mse_ratio.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Chart saved → {out}")
    except Exception as e:
        print(f"Chart error: {e}")

    print(f"\nTotal: {(time.perf_counter()-t0)/60:.1f}min")


if __name__ == "__main__":
    main()
