#!/usr/bin/env python3
"""512-sample PI0.5 action drift MSE from streamed RLDS labels.

This runs the actual PI0.5 action sampler on the same RLDS frames for full and
pruned prefix-token inputs.  It is meant for the motivation experiment before
building the full Gate feature cache.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import einops
import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OPENPI_ROOT = ROOT / "openpi" / "src"
OPENVLA_OFT = ROOT / "openvla-oft"
for p in (ROOT, OPENPI_ROOT, OPENVLA_OFT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from causal_pruning.common.rlds_utils import extract_step_payload, iter_rlds_episodes  # noqa: E402
from openpi.models import model as _model  # noqa: E402
from openpi.policies import policy_config  # noqa: E402
from openpi.training import config as _config  # noqa: E402

from code_for_analysis.pi05_pruning.extract_rlds_feature_cache import raw_to_policy_obs  # noqa: E402
from code_for_analysis.pi05_pruning.openpi_adapter import (  # noqa: E402
    _apply_prellm_visual_mask,
    embed_prefix_with_spans,
    make_attn_mask,
)
from code_for_analysis.pi05_pruning.token_selectors import normalize01, target_keep_count  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--label_dir", required=True)
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--methods", default="ours_label,action_attn,text_attn,random")
    p.add_argument("--prune_rates", default="0.3,0.5,0.7,0.9")
    p.add_argument("--num_samples", type=int, default=512)
    p.add_argument("--num_steps", type=int, default=10)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    return p.parse_args()


def load_labels(label_dir: Path, suites: list[str]) -> list[dict]:
    all_path = label_dir / "gradient_labels_all.pkl"
    if all_path.exists():
        with all_path.open("rb") as f:
            rows = pickle.load(f)
    else:
        rows = []
        for suite in suites:
            with (label_dir / f"gradient_labels_{suite}.pkl").open("rb") as f:
                rows.extend(pickle.load(f))
    rows.sort(key=lambda r: (str(r.get("suite")), int(r.get("episode_index", 0)), int(r.get("step_index", 0))))
    return rows


def choose_rows(rows: list[dict], n: int, seed: int) -> list[dict]:
    if len(rows) <= n:
        return rows
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(rows), size=n, replace=False))
    return [rows[int(i)] for i in idx]


def topk_mask(scores: np.ndarray, prune_rate: float, valid: np.ndarray | None = None) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    valid_mask = np.ones(scores.size, dtype=bool)
    if valid is not None:
        candidate = np.asarray(valid, dtype=bool).reshape(-1)
        if candidate.size == scores.size:
            valid_mask = candidate
    k = target_keep_count(int(valid_mask.sum()), prune_rate)
    mask = np.zeros(scores.size, dtype=bool)
    valid_idx = np.where(valid_mask)[0]
    if valid_idx.size == 0:
        return mask
    if k >= valid_idx.size:
        mask[valid_idx] = True
        return mask
    keep = np.argpartition(-scores[valid_idx], k - 1)[:k]
    mask[valid_idx[keep]] = True
    return mask


def score_method(method: str, feat: np.ndarray, instr: np.ndarray | None, label_scores: np.ndarray, seed: int) -> np.ndarray:
    if method == "ours_label":
        return normalize01(label_scores)
    if method == "action_attn":
        return normalize01(np.linalg.norm(feat - feat.mean(axis=0, keepdims=True), axis=-1))
    if method == "text_attn":
        if instr is None:
            return normalize01(np.linalg.norm(feat, axis=-1))
        denom = np.linalg.norm(feat, axis=-1) * max(float(np.linalg.norm(instr)), 1e-8)
        return normalize01((feat @ instr[: feat.shape[1]]) / np.maximum(denom, 1e-8))
    if method == "random":
        return np.random.default_rng(seed).random(feat.shape[0], dtype=np.float32)
    raise ValueError(f"Unsupported method: {method}")


def output_actions(policy, inputs: dict, actions) -> np.ndarray:
    out = {"state": inputs["state"], "actions": actions}
    out = jax.tree.map(lambda x: np.asarray(x[0, ...]), out)
    out = policy._output_transform(out)
    return np.asarray(out["actions"], dtype=np.float32)


def sample_pruned_actions(model, rng, observation, visual_keep: np.ndarray, *, num_steps: int, noise):
    observation = _model.preprocess_observation(None, observation, train=False)
    dt = -1.0 / num_steps
    batch_size = observation.state.shape[0]
    prefix = embed_prefix_with_spans(model, observation)
    prefix_tokens, prefix_mask, prefix_ar_mask, keep_idx = _apply_prellm_visual_mask(prefix, visual_keep)
    prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
    # Preserve full-policy RoPE coordinates after physical token deletion.
    full_prefix_positions = jnp.cumsum(prefix.mask, axis=1) - 1
    positions = jnp.take(full_prefix_positions, jnp.asarray(keep_idx, dtype=jnp.int32), axis=1)
    _, kv_cache = model.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

    def step(carry):
        x_t, time = carry
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(
            observation, x_t, jnp.broadcast_to(time, batch_size)
        )
        suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
        cross_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
        full_attn_mask = jnp.concatenate([cross_mask, suffix_attn_mask], axis=-1)
        positions = jnp.sum(prefix.mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
        _, suffix_out = model.PaliGemma.llm(
            [None, suffix_tokens],
            mask=full_attn_mask,
            positions=positions,
            kv_cache=kv_cache,
            adarms_cond=[None, adarms_cond],
        )[0]
        v_t = model.action_out_proj(suffix_out[:, -model.action_horizon :])
        return x_t + dt * v_t, time + dt

    def cond(carry):
        _, time = carry
        return time >= -dt / 2

    x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
    return x_0, {"num_visual_kept": int(visual_keep.sum()), "kept_prefix_indices": np.asarray(keep_idx).tolist()}


def fetch_payloads(data_dir: str, rows: list[dict]) -> dict[int, dict]:
    wanted = defaultdict(lambda: defaultdict(set))
    by_id = {}
    for r in rows:
        suite = str(r["suite"])
        ep = int(r["episode_index"])
        step = int(r["step_index"])
        wanted[suite][ep].add(step)
    for suite, eps in wanted.items():
        _, _, ds = iter_rlds_episodes(data_dir, suite)
        max_ep = max(eps) if eps else -1
        for ep_idx, episode in enumerate(ds):
            if ep_idx > max_ep:
                break
            if ep_idx not in eps:
                continue
            steps = list(episode["steps"])
            for step_idx in sorted(eps[ep_idx]):
                payload = extract_step_payload(steps[int(step_idx)])
                if payload is not None:
                    by_id[int(next(r["dataset_index"] for r in rows if str(r["suite"]) == suite and int(r["episode_index"]) == ep_idx and int(r["step_index"]) == step_idx))] = payload
    return by_id


def main():
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    methods = [x.strip() for x in args.methods.replace(",", " ").split() if x.strip()]
    prune_rates = [float(x) for x in args.prune_rates.replace(",", " ").split() if x.strip()]
    rows = choose_rows(load_labels(Path(args.label_dir), args.suites), args.num_samples, args.seed)

    cfg = _config.get_config("pi05_libero")
    policy = policy_config.create_trained_policy(cfg, args.checkpoint)
    model = policy._model
    payloads = fetch_payloads(args.data_dir, rows)

    results = []
    t0 = time.time()
    for i, row in enumerate(rows):
        idx = int(row["dataset_index"])
        payload = payloads.get(idx)
        if payload is None:
            continue
        raw_obs = raw_to_policy_obs(payload)
        sample = policy._input_transform(dict(raw_obs))
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], sample)
        obs = _model.Observation.from_dict(inputs)
        rng = jax.random.PRNGKey(int(args.seed + idx % 1_000_000_007))
        noise = jax.random.normal(rng, (1, model.action_horizon, model.action_dim))
        full_actions = model.sample_actions(rng, obs, num_steps=args.num_steps, noise=noise)
        full_out = output_actions(policy, inputs, full_actions)

        prefix = embed_prefix_with_spans(model, _model.preprocess_observation(None, obs, train=False))
        visual_idx = np.asarray(prefix.spans.visual_indices, dtype=np.int64)
        feat = np.asarray(jax.device_get(prefix.tokens[0, visual_idx, :]), dtype=np.float32)
        valid = np.asarray(jax.device_get(prefix.visual_valid_mask[0]), dtype=bool)
        instr = None
        if prefix.spans.language_span is not None:
            s, e = prefix.spans.language_span
            instr = np.asarray(jax.device_get(prefix.tokens[0, s:e, :]), dtype=np.float32).mean(axis=0)
        label_scores = np.asarray(row.get("causal_scores_log1p_sum_norm", row["causal_scores"]), dtype=np.float32)

        for prune_rate in prune_rates:
            for method in methods:
                scores = score_method(method, feat, instr, label_scores, int(args.seed + idx))
                keep = topk_mask(scores, prune_rate, valid)
                pruned_actions, meta = sample_pruned_actions(model, rng, obs, keep, num_steps=args.num_steps, noise=noise)
                pruned_out = output_actions(policy, inputs, pruned_actions)
                results.append({
                    "dataset_index": idx,
                    "suite": row["suite"],
                    "episode_index": int(row["episode_index"]),
                    "step_index": int(row["step_index"]),
                    "method": method,
                    "prune_rate": float(prune_rate),
                    "mse": float(np.mean((pruned_out - full_out) ** 2)),
                    "mae": float(np.mean(np.abs(pruned_out - full_out))),
                    "full_norm": float(np.linalg.norm(full_out)),
                    "drift_norm": float(np.linalg.norm(pruned_out - full_out)),
                    "num_visual_tokens": int(keep.size),
                    "num_valid_visual_tokens": int(valid.sum()),
                    "num_visual_kept": int(meta["num_visual_kept"]),
                })
        if (i + 1) % 16 == 0:
            print(f"[PI05_ACTION_MSE] {i + 1}/{len(rows)}", flush=True)

    summary_rows = []
    for prune_rate in prune_rates:
        ours = None
        for method in methods:
            vals = [r["mse"] for r in results if r["method"] == method and abs(r["prune_rate"] - prune_rate) < 1e-9]
            if not vals:
                continue
            row = {
                "method": method,
                "prune_rate": float(prune_rate),
                "num_samples": len(vals),
                "action_mse": float(np.mean(vals)),
                "action_mse_std": float(np.std(vals)),
            }
            if method == "ours_label":
                ours = row["action_mse"]
            summary_rows.append(row)
        if ours is not None:
            for row in summary_rows:
                if abs(row["prune_rate"] - prune_rate) < 1e-9:
                    row["mse_ratio_vs_ours"] = float(row["action_mse"] / max(ours, 1e-12))
    summary = {
        "schema_version": "pi05_label_stream_action_mse_v1",
        "label_dir": args.label_dir,
        "checkpoint": args.checkpoint,
        "num_samples_requested": args.num_samples,
        "num_samples_completed": len({r["dataset_index"] for r in results}),
        "methods": methods,
        "prune_rates": prune_rates,
        "elapsed_s": time.time() - t0,
        "rows": summary_rows,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "per_sample.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results),
        encoding="utf-8",
    )
    try:
        import pandas as pd

        pd.DataFrame(summary_rows).to_csv(out / "summary.csv", index=False)
        pd.DataFrame(results).to_csv(out / "per_sample.csv", index=False)
    except Exception:
        pass
    print(f"[PI05_ACTION_MSE_DONE] {out}", flush=True)


if __name__ == "__main__":
    main()
