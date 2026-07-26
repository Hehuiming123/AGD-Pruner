#!/usr/bin/env python3
"""Benchmark/export PI0.5 labels from final 10-step action gradients.

This is the label-generation counterpart of ``motivation_final_action_gradient``:
it backpropagates from the final sampled action chunk through the complete
Flow-Matching denoising trajectory, then saves V1/V2/V3Mix-style label rows.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "openpi" / "src", ROOT / "openvla-oft"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from openpi.models import model as model_lib  # noqa: E402
from openpi.policies import policy_config  # noqa: E402
from openpi.training import config as openpi_config  # noqa: E402

from code_for_analysis.pi05_pruning.generate_stageaware_vjp_labels_cache import (  # noqa: E402
    make_common_meta,
    make_labels,
)
from code_for_analysis.pi05_pruning.motivation_final_action_gradient import (  # noqa: E402
    SUITES,
    load_selected_record,
    select_samples,
)
from code_for_analysis.pi05_pruning.openpi_adapter import _linen_variables, embed_prefix_with_spans, make_attn_mask  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", required=True)
    p.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero")
    p.add_argument("--obs_root", default=str(ROOT / "outputs/pi05_pruning/cache_pi05_stageaware"))
    p.add_argument(
        "--action_root",
        default=str(ROOT / "outputs/pi05_pruning/stageaware_vjp_true_fm_20260627_0000/action_sidecars"),
    )
    p.add_argument("--samples_per_suite", type=int, default=13)
    p.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    p.add_argument("--sample_start", type=int, default=0)
    p.add_argument("--sample_end", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_steps", type=int, default=10)
    p.add_argument("--shard_id", type=int, default=0)
    p.add_argument("--test_one", action="store_true")
    p.add_argument("--manifest_json", default="", help="Optional preselected sample_manifest.json")
    return p.parse_args()


def atomic_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def atomic_pickle(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_observation_and_sample(policy, obs_record: dict) -> tuple[model_lib.Observation, dict]:
    obs_dict = {
        "observation/image": np.asarray(obs_record["images"][0], dtype=np.uint8),
        "observation/wrist_image": np.asarray(obs_record["images"][1], dtype=np.uint8),
        "observation/state": np.asarray(obs_record["state"], dtype=np.float32),
        "prompt": str(obs_record["instruction"]),
    }
    sample = policy._input_transform(dict(obs_dict))
    batched = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], sample)
    return model_lib.Observation.from_dict(batched), sample


class FinalActionGradientScorer:
    def __init__(self, model, *, num_steps: int):
        self.model = model
        self.num_steps = int(num_steps)
        variables = _linen_variables(model.PaliGemma.llm)
        module = model.PaliGemma.llm.module
        action_kernel = jnp.asarray(model.action_out_proj.kernel.value)
        action_bias = jnp.asarray(model.action_out_proj.bias.value)
        action_horizon = int(model.action_horizon)
        action_dim = int(model.action_dim)
        num_steps_value = int(num_steps)

        def sample_from_prefix_kv(prefix_tokens, prefix_mask, prefix_ar_mask, observation, noise):
            dt = -1.0 / float(num_steps_value)
            batch_size = observation.state.shape[0]

            prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
            prefix_positions = jnp.cumsum(prefix_mask, axis=1) - 1
            _, kv_cache = module.apply(
                variables,
                [prefix_tokens, None],
                mask=prefix_attn_mask,
                positions=prefix_positions,
            )

            def step_fn(x_t, time_value):
                suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(
                    observation, x_t, jnp.broadcast_to(time_value, batch_size)
                )
                suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
                prefix_attn_for_suffix = jnp.broadcast_to(
                    prefix_mask[:, None, :],
                    (batch_size, suffix_tokens.shape[1], prefix_tokens.shape[1]),
                )
                full_attn_mask = jnp.concatenate([prefix_attn_for_suffix, suffix_attn_mask], axis=-1)
                suffix_positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
                (prefix_out, suffix_out), _ = module.apply(
                    variables,
                    [None, suffix_tokens],
                    mask=full_attn_mask,
                    positions=suffix_positions,
                    kv_cache=kv_cache,
                    adarms_cond=[None, adarms_cond],
                )
                del prefix_out
                v_t = jnp.einsum("btd,df->btf", suffix_out[:, -action_horizon:], action_kernel) + action_bias
                return x_t + dt * v_t

            times = jnp.asarray(1.0 + dt * jnp.arange(num_steps_value), dtype=jnp.float32)

            def scan_step(x_t, time_value):
                return step_fn(x_t, time_value), None

            x_t, _ = jax.lax.scan(scan_step, noise, times)
            return x_t

        @jax.jit
        def score_kernel(prefix_tokens, prefix_mask, prefix_ar_mask, observation, noise, expert, valid):
            expert_j = jnp.asarray(expert, dtype=noise.dtype)[None, ...]
            valid_j = jnp.asarray(valid, dtype=noise.dtype)[None, :, None]

            def objective_vec(pt):
                action = sample_from_prefix_kv(pt, prefix_mask, prefix_ar_mask, observation, noise)
                self_value = jnp.mean(jnp.square(action))
                denom = jnp.maximum(jnp.sum(valid_j) * action.shape[-1], 1.0)
                res_value = jnp.sum(jnp.square(action - expert_j) * valid_j) / denom
                return jnp.stack([self_value, res_value])

            values, pullback = jax.vjp(objective_vec, prefix_tokens)
            grad_self = pullback(jnp.asarray([1.0, 0.0], dtype=jnp.float32))[0]
            grad_res = pullback(jnp.asarray([0.0, 1.0], dtype=jnp.float32))[0]
            return values, grad_self, grad_res

        self._score_kernel = score_kernel

    def scores(self, observation, prefix, noise, expert, valid) -> dict:
        values, grad_self, grad_res = self._score_kernel(
            prefix.tokens,
            prefix.mask,
            prefix.ar_mask,
            observation,
            noise,
            jnp.asarray(expert, dtype=noise.dtype),
            jnp.asarray(valid, dtype=noise.dtype),
        )
        visual_indices = np.asarray(prefix.spans.visual_indices, dtype=np.int32)
        valid_visual = np.asarray(jax.device_get(prefix.visual_valid_mask[0]), dtype=bool)
        g_self = np.asarray(jax.device_get(grad_self), dtype=np.float32)[0, visual_indices, :]
        g_res = np.asarray(jax.device_get(grad_res), dtype=np.float32)[0, visual_indices, :]
        s_self = np.sum(np.square(g_self), axis=-1).astype(np.float32)
        s_res = np.sum(np.square(g_res), axis=-1).astype(np.float32)
        s_self[~valid_visual] = -np.inf
        s_res[~valid_visual] = -np.inf
        return {
            "self_scores": s_self,
            "res_scores": s_res,
            "self_loss": float(jax.device_get(values[0])),
            "res_loss": float(jax.device_get(values[1])),
            "grad_self_sum": float(np.nansum(np.where(valid_visual, s_self, 0.0))),
            "grad_res_sum": float(np.nansum(np.where(valid_visual, s_res, 0.0))),
            "score_meta": {
                "num_visual_tokens": int(valid_visual.size),
                "num_valid_visual_tokens": int(valid_visual.sum()),
                "valid_tokens_per_view": [
                    int(valid_visual[:256].sum()),
                    int(valid_visual[256:512].sum()),
                    int(valid_visual[512:].sum()),
                ],
                "prefix_len": int(prefix.spans.prefix_len),
                "gradient_target_detail": f"final_action_full_{self.num_steps}step_reverse_vjp",
            },
        }


def finalize_versions(out_dir: Path, labels: list[dict]) -> None:
    by_version = {"v1": [], "v2": [], "v3mix": []}
    by_suite: dict[str, dict[str, list[dict]]] = {v: defaultdict(list) for v in by_version}
    for row in labels:
        for version in by_version:
            item = row[version]
            by_version[version].append(item)
            by_suite[version][str(item["suite"])].append(item)

    for version, rows in by_version.items():
        label_dir = out_dir / f"labels_{version}"
        label_dir.mkdir(parents=True, exist_ok=True)
        atomic_pickle(label_dir / "gradient_labels_all.pkl", rows)
        for suite, suite_rows in sorted(by_suite[version].items()):
            atomic_pickle(label_dir / f"gradient_labels_{suite}.pkl", suite_rows)
            atomic_json(
                label_dir / f"gradient_labels_{suite}_summary.json",
                {
                    "schema_version": "pi05_final_action_gradient_label_summary_v1",
                    "label_version": version,
                    "suite": suite,
                    "num_records": len(suite_rows),
                },
            )
        atomic_json(
            label_dir / "summary.json",
            {
                "schema_version": "pi05_final_action_gradient_label_summary_v1",
                "label_version": version,
                "num_records": len(rows),
                "suites": {suite: len(suite_rows) for suite, suite_rows in sorted(by_suite[version].items())},
            },
        )


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    for name in ("labels_shards", "summaries", "labels_v1", "labels_v2", "labels_v3mix"):
        (out_dir / name).mkdir(parents=True, exist_ok=True)

    if args.manifest_json:
        manifest = json.loads(Path(args.manifest_json).read_text(encoding="utf-8"))["samples"]
        if args.sample_start or args.sample_end:
            end = int(args.sample_end) if int(args.sample_end) > 0 else None
            manifest = manifest[int(args.sample_start):end]
    else:
        manifest = select_samples(args)
    atomic_json(out_dir / "sample_manifest.json", {"seed": args.seed, "samples": manifest})
    print(f"[SELECT] {len(manifest)} samples -> {out_dir}", flush=True)

    cfg = openpi_config.get_config("pi05_libero")
    policy = policy_config.create_trained_policy(cfg, args.checkpoint)
    model = policy._model
    scorer = FinalActionGradientScorer(model, num_steps=args.num_steps)
    print(f"[MODEL] horizon={model.action_horizon} action_dim={model.action_dim} num_steps={args.num_steps}", flush=True)

    labels = []
    timing_rows = []
    started = time.perf_counter()
    for sample_id, row in enumerate(manifest):
        sample_t0 = time.perf_counter()
        obs_record, action_record = load_selected_record(row)
        observation_raw, sample = build_observation_and_sample(policy, obs_record)
        observation = model_lib.preprocess_observation(None, observation_raw, train=False)
        prefix = embed_prefix_with_spans(model, observation)
        expert_norm = np.asarray(action_record["expert_action_norm"], dtype=np.float32)
        expert_raw = np.asarray(action_record["expert_action_raw"], dtype=np.float32)
        expert_valid = np.asarray(action_record["expert_action_valid_mask"], dtype=np.float32)
        noise = jax.random.normal(
            jax.random.key(int(row["noise_seed"])),
            (1, int(model.action_horizon), int(model.action_dim)),
        )

        grad_t0 = time.perf_counter()
        score = scorer.scores(observation, prefix, noise, expert_norm, expert_valid)
        gradient_s = time.perf_counter() - grad_t0
        if not np.isfinite(score["self_scores"][np.isfinite(score["self_scores"])]).all():
            raise RuntimeError(f"non-finite self scores at sample {sample_id}")
        if score["grad_self_sum"] <= 0.0 or score["grad_res_sum"] <= 0.0:
            raise RuntimeError(f"zero gradients at sample {sample_id}: {score['grad_self_sum']}, {score['grad_res_sum']}")

        meta = make_common_meta(args, obs_record, action_record, prefix, sample, score["score_meta"])
        meta["noise_seed"] = int(row["noise_seed"])
        meta["gradient_implementation"] = "final_action_full_denoising_reverse_vjp"
        meta["num_denoising_steps"] = int(args.num_steps)
        meta["self_gradient_sum"] = score["grad_self_sum"]
        meta["residual_gradient_sum"] = score["grad_res_sum"]
        label_rows = make_labels(
            meta,
            score["self_scores"],
            score["res_scores"],
            score["self_loss"],
            score["res_loss"],
            expert_raw,
            expert_norm,
            expert_valid,
        )
        labels.append(label_rows)
        elapsed = time.perf_counter() - sample_t0
        timing_rows.append(
            {
                "sample_id": sample_id,
                "suite": row["suite"],
                "episode_id": row["episode_id"],
                "step_index": row["step_index"],
                "dataset_index": row["dataset_index"],
                "gradient_s": gradient_s,
                "elapsed_s": elapsed,
                "self_loss": score["self_loss"],
                "res_loss": score["res_loss"],
                "grad_self_sum": score["grad_self_sum"],
                "grad_res_sum": score["grad_res_sum"],
            }
        )
        print(
            f"[LABEL] {sample_id + 1}/{len(manifest)} {row['suite']} "
            f"grad={gradient_s:.2f}s elapsed={elapsed:.2f}s",
            flush=True,
        )

    labels_path = out_dir / "labels_shards" / f"labels_shard_{int(args.shard_id):05d}.pkl"
    atomic_pickle(labels_path, labels)
    write_csv(out_dir / "timing.csv", timing_rows)
    finalize_versions(out_dir, labels)
    elapsed_s = time.perf_counter() - started
    mean_elapsed = float(np.mean([r["elapsed_s"] for r in timing_rows])) if timing_rows else float("nan")
    mean_grad = float(np.mean([r["gradient_s"] for r in timing_rows])) if timing_rows else float("nan")
    atomic_json(
        out_dir / "benchmark_summary.json",
        {
            "schema_version": "pi05_final_action_gradient_label_benchmark_v1",
            "num_records": len(labels),
            "num_denoising_steps": int(args.num_steps),
            "elapsed_s": elapsed_s,
            "mean_elapsed_s_per_label": mean_elapsed,
            "mean_gradient_s_per_label": mean_grad,
            "labels_path": str(labels_path),
        },
    )
    print(f"[DONE] {len(labels)} labels -> {labels_path}", flush=True)
    print(f"[DONE] mean elapsed {mean_elapsed:.2f}s/label; mean gradient {mean_grad:.2f}s/label", flush=True)


if __name__ == "__main__":
    main()
