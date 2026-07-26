#!/usr/bin/env python3
"""PI0.5 stage-aware label generation — VJP + shard-balanced + checkpoint/resume.

Uses jax.vjp instead of jax.jacrev for ~1.5-2x speedup.  Shards are
evenly distributed across GPUs (not per-suite) so libero_10 doesn't
dominate total wall-clock.

Usage (one worker per GPU, 4 GPUs):
    CUDA_VISIBLE_DEVICES=X python generate_labels_vjp_sharded.py \
        --shard_index X --num_shards 4
"""
import argparse, json, math, os, pickle, sys, time
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "openpi" / "src", ROOT / "openvla-oft"):
    if str(p) not in sys.path: sys.path.insert(0, str(p))

from openpi.policies import policy_config
from openpi.training import config as openpi_config
from openpi.models import model as model_lib
from code_for_analysis.pi05_pruning.offline_action_mse_true_causal import _linen_variables
from code_for_analysis.pi05_pruning.openpi_adapter import (
    embed_prefix_with_spans, make_attn_mask)


# ═══════════════════════════════════════════════════════════════════════
# VJP label scorer  (replaces jacrev in TrueGradientKernel.scores)
# ═══════════════════════════════════════════════════════════════════════

class VJPLabelScorer:
    """Produces V1/V2 visual-token scores via jax.vjp (not jacrev)."""

    def __init__(self, model):
        self.model = model
        self.variables = _linen_variables(model.PaliGemma.llm)
        self.module = model.PaliGemma.llm.module
        self.horizon = int(model.action_horizon)
        self.kernel = jnp.asarray(model.action_out_proj.kernel.value)
        self.bias = jnp.asarray(model.action_out_proj.bias.value)

        def _objectives(vars, pt, st, pos, mask, ad, ev):
            outputs, _ = self.module.apply(
                vars, [pt, st], positions=pos,
                mask=mask, adarms_cond=[None, ad])
            v = jnp.einsum("btd,df->btf",
                           outputs[1][:, -self.horizon:],
                           self.kernel) + self.bias
            return jnp.stack((jnp.mean(v ** 2),
                              jnp.mean((v - ev) ** 2)))

        # Build vjp pullback: jax.vjp returns (values, pullback_fn)
        @jax.jit
        def _vjp_scores(vars, pt, st, pos, mask, ad, ev, vis):
            _values, pb = jax.vjp(_objectives, vars, pt, st,
                                   pos, mask, ad, ev)
            _, g1, _, _, _, _, _ = pb(
                jnp.array([1.0, 0.0], dtype=jnp.float32))
            _, g2, _, _, _, _, _ = pb(
                jnp.array([0.0, 1.0], dtype=jnp.float32))
            v1 = jnp.sum(g1[0, vis, :] ** 2, axis=-1)
            v2 = jnp.sum(g2[0, vis, :] ** 2, axis=-1)
            return v1, v2
        self._vjp_scores = _vjp_scores

    def scores(self, observation, noise, expert_actions):
        """Return (v1, v2, residual_error, meta).  Same signature as
        TrueGradientKernel.scores()."""
        obs = model_lib.preprocess_observation(
            None, observation, train=False)
        prefix = embed_prefix_with_spans(self.model, obs)
        vis = jnp.asarray(
            np.asarray(prefix.spans.visual_indices, dtype=np.int32),
            dtype=jnp.int32)
        valid = np.asarray(
            jax.device_get(prefix.visual_valid_mask[0]), dtype=bool)

        time_value = jnp.full((1,), 0.3, dtype=jnp.float32)
        adim = self.model.action_dim
        ea_pad = np.asarray(expert_actions, dtype=np.float32).reshape(-1)
        ea = np.zeros((self.horizon, adim), dtype=np.float32)
        n = min(len(ea_pad), self.horizon)
        ea[:n, :min(7, adim)] = ea_pad[:n, None]

        st, sm, sa, ad = self.model.embed_suffix(
            obs, noise, time_value)
        im = jnp.concatenate([prefix.mask, sm], axis=1)
        am = jnp.concatenate([prefix.ar_mask, sa], axis=0)
        atm = make_attn_mask(im, am)
        pos = jnp.cumsum(im, axis=1) - 1
        ev = noise - jnp.asarray(ea, dtype=noise.dtype)[None, :self.horizon, :]

        v1, v2 = self._vjp_scores(
            self.variables, prefix.tokens, st, pos, atm, ad, ev, vis)
        v1n = np.asarray(jax.device_get(v1), dtype=np.float32)
        v2n = np.asarray(jax.device_get(v2), dtype=np.float32)
        v1n[~valid] = -np.inf
        v2n[~valid] = -np.inf
        return v1n, v2n, 0.0, {
            "num_visual_tokens": int(valid.size),
            "num_valid_visual_tokens": int(valid.sum()),
        }


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--obs_dir", default=f"{ROOT}/outputs/pi05_pruning/cache_pi05_stageaware")
    p.add_argument("--output_dir", default=f"{ROOT}/outputs/pi05_pruning/cache_pi05_stageaware")
    p.add_argument("--shard_index", type=int, required=True,
                   help="Which shard group this worker processes (0-based)")
    p.add_argument("--num_workers", type=int, default=4,
                   help="Total workers (4 for GPU 0-3 or 4-7)")
    p.add_argument("--frames_per_shard", type=int, default=500)
    p.add_argument("--sanity_check", action="store_true",
                   help="Process only 3 shards total for verification")
    p.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero")
    args = p.parse_args()

    obs_dir = Path(args.obs_dir)
    out_dir = Path(args.output_dir) / "labels_vjp"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Collect all frames from all suites ----
    all_frames = []
    for suite in ["libero_spatial", "libero_object", "libero_goal", "libero_10"]:
        suite_dir = obs_dir / suite
        if not suite_dir.exists(): continue
        for shard_path in sorted(suite_dir.glob("obs_shard_*.pkl")):
            with open(shard_path, "rb") as f:
                obs_list = pickle.load(f)
            for obs_data in obs_list:
                if obs_data is not None:
                    obs_data["_suite"] = suite  # tag for output naming
                    all_frames.append(obs_data)

    print(f"Total frames collected: {len(all_frames)}", flush=True)

    # ---- Shard-balanced split ----
    # Assign frames to this worker in round-robin across all frames
    my_frames = all_frames[args.shard_index :: args.num_workers]
    print(f"Worker {args.shard_index}/{args.num_workers}: "
          f"{len(my_frames)} frames assigned", flush=True)

    if args.sanity_check:
        my_frames = my_frames[:1500]  # ~3 shards × 500
        print(f"[SANITY] reduced to {len(my_frames)} frames", flush=True)

    # ---- Sub-shard for checkpoint/resume ----
    sub_shards = []
    for i in range(0, len(my_frames), args.frames_per_shard):
        sub_shards.append(my_frames[i:i + args.frames_per_shard])

    print(f"Split into {len(sub_shards)} sub-shards "
          f"(~{args.frames_per_shard} frames each)", flush=True)

    # ---- Load model ----
    cfg = openpi_config.get_config("pi05_libero")
    policy = policy_config.create_trained_policy(cfg, args.checkpoint)
    scorer = VJPLabelScorer(policy._model)
    model = policy._model
    horizon = int(model.action_horizon)
    adim = model.action_dim

    t0 = time.perf_counter()
    total_frames = 0
    failed_shards = []

    for si, shard_frames in enumerate(sub_shards):
        # Checkpoint: skip if already done
        done_file = out_dir / f"done_worker{args.shard_index}_shard{si:04d}.json"
        out_file = out_dir / f"labels_worker{args.shard_index}_shard{si:04d}.pkl"
        if done_file.exists():
            with open(done_file) as f:
                meta = json.load(f)
            total_frames += meta["n_frames"]
            print(f"[skip] shard {si} already done ({meta['n_frames']} frames)",
                  flush=True)
            continue

        cur = []
        shard_ok = True
        for fi, obs_data in enumerate(shard_frames):
            suite = obs_data.get("_suite", "unknown")
            obs_dict = {
                "observation/image": np.asarray(obs_data["images"][0], dtype=np.uint8),
                "observation/wrist_image": np.asarray(obs_data["images"][1], dtype=np.uint8),
                "observation/state": np.asarray(obs_data["state"], dtype=np.float32)[:8],
                "prompt": obs_data.get("instruction", "test"),
            }
            sample = policy._input_transform(dict(obs_dict))
            batched = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], sample)
            obs = model_lib.Observation.from_dict(batched)
            noise = jax.random.normal(
                jax.random.key(int(total_frames + fi)),
                (1, horizon, adim))
            ea = np.zeros((horizon, adim), dtype=np.float32)

            try:
                v1, v2, _, info = scorer.scores(obs, noise, ea)
            except Exception as e:
                if fi < 3:
                    print(f"  shard {si} frame {fi} error: {e}", flush=True)
                shard_ok = False
                continue

            # ---- V3mix ----
            valid = v1 > -1e9  # -inf markers from scorer
            n1 = v1[valid].copy(); n2 = v2[valid].copy()
            n1 = (n1 - n1.min()) / max(n1.max() - n1.min(), 1e-8)
            n2 = (n2 - n2.min()) / max(n2.max() - n2.min(), 1e-8)
            v3 = np.zeros_like(v1)
            v3[valid] = 0.5 * n1 + 0.5 * n2

            # ---- Feature cache ----
            pref = embed_prefix_with_spans(model, obs)
            vis = np.asarray(pref.spans.visual_indices, dtype=np.int32)
            tokens = np.asarray(jax.device_get(pref.tokens[0]), dtype=np.float16)
            vt = tokens[vis, :]
            ls, le = (pref.spans.language_span
                      if pref.spans.language_span else (0, 0))
            tf = (tokens[ls:le, :].mean(axis=0).astype(np.float16)
                  if le > ls else np.zeros(tokens.shape[1], dtype=np.float16))
            pa, ca = [], []
            for vid, (_, (s, e)) in enumerate(pref.spans.image_spans.items()):
                npatch = e - s
                hh = max(1, int(round(math.sqrt(max(npatch, 1)))))
                ww = max(1, int(math.ceil(npatch / hh)))
                rows = np.arange(npatch, dtype=np.int64) // ww
                cols = np.arange(npatch, dtype=np.int64) % ww
                pa.append(np.stack([rows / max(hh - 1, 1),
                                    cols / max(ww - 1, 1)], axis=-1))
                ca.append(np.full(npatch, vid, dtype=np.int64))
            pos_np = np.concatenate(pa, axis=0).astype(np.float16)
            cam = np.concatenate(ca, axis=0).astype(np.int16)
            prop = np.asarray(jax.device_get(obs.state[0]), dtype=np.float16)

            cur.append({
                "suite": suite,
                "episode_id": obs_data["episode_id"],
                "frame_index": obs_data["frame_index"],
                "sampling_reason": obs_data.get("sampling_reason", "unknown"),
                "visual_tokens": vt,
                "text_feature": tf,
                "positions": pos_np,
                "cam_ids": cam,
                "proprio": prop,
                "v1_scores": v1.astype(np.float32),
                "v2_scores": v2.astype(np.float32),
                "v3mix_scores": v3.astype(np.float32),
            })

        # Save sub-shard
        with open(out_file, "wb") as f:
            pickle.dump(cur, f, protocol=pickle.HIGHEST_PROTOCOL)
        total_frames += len(cur)
        elapsed = time.perf_counter() - t0
        done_file.write_text(json.dumps({
            "n_frames": len(cur), "shard_index": si,
            "elapsed_s": elapsed, "ok": shard_ok,
        }))
        if not shard_ok:
            failed_shards.append(si)

        rate = total_frames / max(elapsed, 1)
        remaining = (len(my_frames) - total_frames) / max(rate, 1e-6)
        print(f"[w{args.shard_index}] shard {si}: {len(cur)} frames, "
              f"total {total_frames}/{len(my_frames)}, "
              f"{rate:.1f} f/s, ~{remaining/3600:.1f}h left",
              flush=True)

    elapsed = time.perf_counter() - t0
    print(f"\n[DONE] Worker {args.shard_index}: {total_frames} frames "
          f"in {elapsed:.0f}s ({total_frames/max(elapsed,1):.1f} f/s)")
    if failed_shards:
        print(f"  Failed shards: {failed_shards}")
    print(f"  -> {out_dir}/")


if __name__ == "__main__":
    main()
