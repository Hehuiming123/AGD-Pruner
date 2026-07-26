#!/usr/bin/env python3
"""PI0.5 label generation from pre-exported observation shards (no RLDS dependency).

Reads obs_shard_*.pkl (exported by export_rlds_frame_obs.py in project env),
reconstructs PI0.5 Observation, runs teacher forward + jacrev gradient,
outputs V1/V2/V3mix labels + Gate feature cache.

V1 = ||d mean(v_θ²)/d e_vis||²     (self-action sensitivity)
V2 = ||d mean((v_θ-u*)²)/d e_vis||² (expert-residual sensitivity)
V3 = 0.5*norm(V1) + 0.5*norm(V2)   (simple blend)
t=0.3 (optimal from diagnostic)

Usage (one suite per GPU):
    CUDA_VISIBLE_DEVICES=X python generate_labels_from_obs.py --suite libero_spatial
"""
import argparse, json, math, pickle, sys, time
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "openpi" / "src", ROOT / "openvla-oft"):
    if str(p) not in sys.path: sys.path.insert(0, str(p))

from openpi.models import model as model_lib
from openpi.policies import policy_config
from openpi.training import config as openpi_config
from code_for_analysis.pi05_pruning.offline_action_mse_true_causal import TrueGradientKernel
from code_for_analysis.pi05_pruning.openpi_adapter import embed_prefix_with_spans


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", required=True)
    p.add_argument("--data_dir", default=f"{ROOT}/outputs/pi05_pruning/cache_pi05_stageaware")
    p.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero")
    args = p.parse_args()

    out = Path(args.data_dir) / args.suite
    label_out = out / "labels"
    label_out.mkdir(parents=True, exist_ok=True)

    # Load model + scorer
    cfg = openpi_config.get_config("pi05_libero")
    policy = policy_config.create_trained_policy(cfg, args.checkpoint)
    scorer = TrueGradientKernel(policy._model)
    model = policy._model
    horizon = int(model.action_horizon)
    adim = model.action_dim

    # Load observation shards
    obs_shards = sorted(out.glob("obs_shard_*.pkl"))
    print(f"[{args.suite}] {len(obs_shards)} obs shards", flush=True)

    all_obs = []
    for shard_path in obs_shards:
        with open(shard_path, "rb") as f:
            all_obs.extend(pickle.load(f))
    n = len(all_obs)
    print(f"[{args.suite}] {n} frames to process", flush=True)

    # Process
    t0 = time.perf_counter()
    cur_shard = []; shard_idx = 0
    shard_size = 2000
    total = 0

    for fi, obs_data in enumerate(all_obs):
        if obs_data is None: continue
        # Reconstruct Observation
        obs_dict = {
            "observation/image": np.asarray(obs_data["images"][0], dtype=np.uint8),
            "observation/wrist_image": np.asarray(obs_data["images"][1], dtype=np.uint8),
            "observation/state": np.asarray(obs_data["state"], dtype=np.float32)[:8],
            "prompt": obs_data.get("instruction", "test"),
        }
        sample = policy._input_transform(dict(obs_dict))
        batched = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], sample)
        obs = model_lib.Observation.from_dict(batched)
        noise = jax.random.normal(jax.random.key(fi), (1, horizon, adim))
        # Expert actions padded to model shape
        ea_raw = obs_data.get("expert_actions",
                               np.zeros(horizon * adim, dtype=np.float32))
        ea = np.asarray(ea_raw, dtype=np.float32).reshape(-1)
        ea_pad = np.zeros((horizon, adim), dtype=np.float32)
        n_act = min(len(ea), horizon)
        ea_pad[:n_act, :min(7, adim)] = ea[:n_act, None]

        try:
            v1, v2, _, info = scorer.scores(obs, noise, ea_pad)
        except Exception as e:
            if fi < 5: print(f"  skip frame {fi}: {e}", flush=True)
            continue

        # Extract features
        pref = embed_prefix_with_spans(model, obs)
        vis = np.asarray(pref.spans.visual_indices, dtype=np.int32)
        valid = np.asarray(jax.device_get(pref.visual_valid_mask[0]), dtype=bool)
        tokens = np.asarray(jax.device_get(pref.tokens[0]), dtype=np.float16)
        vt = tokens[vis, :]
        ls, le = (pref.spans.language_span if pref.spans.language_span else (0, 0))
        tf = tokens[ls:le, :].mean(axis=0).astype(np.float16) if le > ls else np.zeros(tokens.shape[1], dtype=np.float16)
        v1[~valid] = -np.inf; v2[~valid] = -np.inf
        n1 = v1[valid].copy(); n2 = v2[valid].copy()
        n1 = (n1 - n1.min()) / max(n1.max() - n1.min(), 1e-8)
        n2 = (n2 - n2.min()) / max(n2.max() - n2.min(), 1e-8)
        v3 = np.zeros_like(v1); v3[valid] = 0.5 * n1 + 0.5 * n2

        cur_shard.append({
            "dataset_index": total, "suite": args.suite,
            "episode_index": obs_data["episode_id"],
            "step_index": obs_data["frame_index"],
            "sampling_reason": obs_data.get("sampling_reason", "unknown"),
            "visual_tokens": vt, "text_feature": tf,
            "v1_scores": v1.astype(np.float32),
            "v2_scores": v2.astype(np.float32),
            "v3mix_scores": v3.astype(np.float32),
        })
        total += 1

        if len(cur_shard) >= shard_size:
            with open(label_out / f"shard_{shard_idx:04d}.pkl", "wb") as f:
                pickle.dump(cur_shard, f, protocol=pickle.HIGHEST_PROTOCOL)
            cur_shard = []; shard_idx += 1
            e = time.perf_counter() - t0
            print(f"[{args.suite}] {total}/{n} frames, {total/e:.1f} f/s, "
                  f"~{(n-total)/(total/e)/3600:.1f}h left", flush=True)

    if cur_shard:
        with open(label_out / f"shard_{shard_idx:04d}.pkl", "wb") as f:
            pickle.dump(cur_shard, f, protocol=pickle.HIGHEST_PROTOCOL)

    elapsed = time.perf_counter() - t0
    (out / "label_manifest.json").write_text(json.dumps({
        "suite": args.suite, "num_records": total,
        "elapsed_s": elapsed, "avg_time_per_frame": elapsed / max(total, 1),
        "label_version": "v1_v2_v3mix_stageaware_jacrev",
        "timestep": 0.5,
        "gradient_method": "jacrev",
    }, indent=2))
    print(f"\n[DONE] {args.suite}: {total} labels in {elapsed:.0f}s "
          f"({elapsed/max(total,1):.1f}s/frame)", flush=True)


if __name__ == "__main__":
    main()
