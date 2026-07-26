#!/usr/bin/env python3
"""Quick CogACT SIMPLER policy-latency and pruning-efficiency benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch


STARVLA_ROOT = Path("..")
SIMPLER_ROOT = Path("sim_cogact")
COGACT_ROOT = Path(os.environ.get("COGACT_ROOT", str(STARVLA_ROOT / "openvla-oft" / "CogACT")))

for path in (str(STARVLA_ROOT), str(COGACT_ROOT), str(SIMPLER_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from code_for_analysis.cogact_pruning.train_cogact_gate_from_cache_singleview import (  # noqa: E402
    CogACTSingleViewGate,
)
from code_for_analysis.cogact_pruning.visualize_simpler_vm_v1_masks import (  # noqa: E402
    iter_trials,
    run_rollout,
)


DEFAULT_CKPT = "checkpoints/CogACT-Base/checkpoints/CogACT-Base.pt"
DEFAULT_LABEL_ROOT = (
    ".._outputs/cogact_simpler/labels/"
    "fractal_google_robot_task10k_final_action_20260712_1448_task10k_gpu46_incremental"
)
DEFAULT_GATE = f"{DEFAULT_LABEL_ROOT}/training/h512_lr5e5_e20_v3mix_singleview/best.pt"
DEFAULT_CACHE = f"{DEFAULT_LABEL_ROOT}/feature_cache"


class TimedPolicy:
    def __init__(self, inner):
        self.inner = inner
        self.step_times_ms: list[float] = []

    def reset(self, *args, **kwargs):
        return self.inner.reset(*args, **kwargs)

    def step(self, *args, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = self.inner.step(*args, **kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.step_times_ms.append((time.perf_counter() - t0) * 1000.0)
        return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--gate_checkpoint", default=DEFAULT_GATE)
    p.add_argument("--cache_dir", default=DEFAULT_CACHE)
    p.add_argument("--tasks", nargs="+", default=["pick", "move", "drawer", "apple"])
    p.add_argument("--rollouts_per_task", type=int, default=1)
    p.add_argument("--warmup_steps", type=int, default=5)
    p.add_argument("--max_episode_steps_override", type=int, default=None)
    p.add_argument("--cfg_scale", type=float, default=1.5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--gate_repeats", type=int, default=1000)
    p.add_argument("--full_flops_t", type=float, default=1.825)
    p.add_argument("--paper_baseline_ms", type=float, default=173.7)
    p.add_argument("--text_token_offset", type=int, default=32)
    p.add_argument("--hidden_dim", type=int, default=4096)
    p.add_argument("--ffn_dim", type=int, default=11008)
    p.add_argument("--ffn_gamma", type=float, default=3.0)
    p.add_argument("--output_dir", default="../outputs/cogact_simpler/efficiency_latency_quick")
    return p.parse_args()


def summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {"n": 0, "mean_ms": float("nan"), "median_ms": float("nan"), "p90_ms": float("nan"), "std_ms": float("nan")}
    vals = sorted(float(v) for v in values)
    p90_idx = min(len(vals) - 1, int(np.ceil(0.9 * len(vals))) - 1)
    return {
        "n": len(vals),
        "mean_ms": float(statistics.mean(vals)),
        "median_ms": float(statistics.median(vals)),
        "p90_ms": float(vals[p90_idx]),
        "std_ms": float(statistics.pstdev(vals)) if len(vals) > 1 else 0.0,
    }


def load_gate(path: str | Path, device: torch.device) -> CogACTSingleViewGate:
    ckpt = torch.load(path, map_location="cpu")
    train_args = ckpt.get("args", {})
    hidden_dim = int(train_args.get("hidden_dim", 512))
    dropout = float(train_args.get("dropout", 0.1))
    token_dim = int(train_args.get("token_dim", 4096))
    gate = CogACTSingleViewGate(token_dim=token_dim, hidden_dim=hidden_dim, dropout=dropout).to(device)
    gate.load_state_dict(ckpt["model_state_dict"], strict=True)
    gate.eval()
    return gate


def first_cache_record(cache_dir: Path) -> dict:
    index = json.loads((cache_dir / "index.json").read_text())
    for shard in index["shards"]:
        path = cache_dir / "shards" / shard["file"]
        if path.exists():
            data = torch.load(path, map_location="cpu", weights_only=False)
            if data.get("records"):
                return data["records"][0]
    raise FileNotFoundError(f"No cache records found under {cache_dir}")


@torch.no_grad()
def measure_gate_overhead(args: argparse.Namespace, device: torch.device) -> dict[str, float]:
    gate = load_gate(args.gate_checkpoint, device)
    rec = first_cache_record(Path(args.cache_dir))
    token = rec["token_feat"].float().unsqueeze(0).to(device)
    pos = rec["pos"].float().unsqueeze(0).to(device)
    instr = rec["instr_embed"].float().unsqueeze(0).to(device)
    repeats = int(args.gate_repeats)
    warmup = min(50, max(5, repeats // 10))
    times = []
    for i in range(warmup + repeats):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        scores = gate(token, pos, instr)
        _ = torch.topk(scores, k=max(1, int(0.3 * scores.shape[-1])), dim=-1)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1000.0)
    stats = summarize(times)
    stats["token_count"] = int(token.shape[1])
    return stats


def transformer_cost(n: int, d: int, m: int, gamma: float) -> float:
    return 4.0 * n * d * d + 2.0 * n * n * d + gamma * n * d * m


def estimate_pruned_rows(args: argparse.Namespace, baseline_ms: float, gate_ms: float) -> list[dict]:
    full_visual = 256
    offset = int(args.text_token_offset)
    n_full = full_visual + offset
    c_full = transformer_cost(n_full, args.hidden_dim, args.ffn_dim, args.ffn_gamma)
    rows = []
    for prune_rate in (0.70, 0.90):
        keep_visual = max(1, int(np.floor((1.0 - prune_rate) * full_visual)))
        n_pruned = keep_visual + offset
        ratio = transformer_cost(n_pruned, args.hidden_dim, args.ffn_dim, args.ffn_gamma) / c_full
        flops = float(args.full_flops_t) * ratio
        estimated_ms = float(baseline_ms) * ratio + float(gate_ms)
        rows.append(
            {
                "method": "Ours-Gate",
                "prune_rate": prune_rate,
                "keep_visual_tokens": keep_visual,
                "effective_seq_len": n_pruned,
                "flops_t": flops,
                "flops_ratio": ratio,
                "gate_topk_ms": gate_ms,
                "estimated_policy_latency_ms": estimated_ms,
                "speedup_vs_baseline": float(baseline_ms) / estimated_ms if estimated_ms > 0 else float("nan"),
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    os.chdir(SIMPLER_ROOT)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2) + "\n")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[load] CogACT checkpoint: {args.ckpt}", flush=True)
    from simpler_env.policies.sim_cogact import CogACTInference

    policy = CogACTInference(
        saved_model_path=args.ckpt,
        policy_setup="google_robot",
        action_scale=1.0,
        action_model_type="DiT-B",
        cfg_scale=float(args.cfg_scale),
        use_bf16=True,
    )
    timed = TimedPolicy(policy)

    rollout_rows: list[dict] = []
    measured_steps: list[float] = []
    for task in args.tasks:
        trials = iter_trials(task, args.ckpt, int(args.rollouts_per_task))
        for local_idx, (cfg, trial) in enumerate(trials):
            timed.step_times_ms = []
            rollout_id = f"{task}_cfg{trial.config_index:03d}_trial{trial.trial_index:03d}_local{local_idx:02d}"
            print(f"[rollout] {rollout_id} config={trial.config_name}", flush=True)
            t0 = time.perf_counter()
            result = run_rollout(
                timed,
                cfg,
                trial,
                verbose_steps=False,
                max_episode_steps_override=args.max_episode_steps_override,
            )
            elapsed = time.perf_counter() - t0
            used = timed.step_times_ms[int(args.warmup_steps) :]
            measured_steps.extend(used)
            stats = summarize(used)
            row = {
                "task": task,
                "rollout_id": rollout_id,
                "success": bool(result["success"]),
                "truncated": bool(result["truncated"]),
                "steps": int(result["steps"]),
                "elapsed_s": float(elapsed),
                **stats,
            }
            rollout_rows.append(row)
            print(
                f"[rollout] done {rollout_id} success={row['success']} "
                f"steps={row['steps']} policy_mean={row['mean_ms']:.2f}ms",
                flush=True,
            )

    vanilla_stats = summarize(measured_steps)
    print(f"[gate] measuring MLP+TopK overhead on cached 256-token features", flush=True)
    gate_stats = measure_gate_overhead(args, device)
    measured_rows = estimate_pruned_rows(args, vanilla_stats["mean_ms"], gate_stats["mean_ms"])
    paper_rows = estimate_pruned_rows(args, float(args.paper_baseline_ms), gate_stats["mean_ms"])

    summary = {
        "vanilla_policy_latency_ms": vanilla_stats,
        "gate_topk_latency_ms": gate_stats,
        "flops_full_t": float(args.full_flops_t),
        "paper_baseline_ms": float(args.paper_baseline_ms),
        "measured_baseline_estimates": measured_rows,
        "paper_baseline_estimates": paper_rows,
        "rollouts": rollout_rows,
        "notes": [
            "Policy latency measures model.step only, with CUDA synchronization before/after.",
            "Gate overhead measures only integrated Gate MLP + TopK on cached 256-token features; it does not include an extra VLM encode pass.",
            "Pruned FLOPs are calibrated to full CogACT FLOPs and use C(n)=4nd^2+2n^2d+gamma*ndm with a 32-token non-visual offset.",
        ],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_csv(out / "rollout_latency.csv", rollout_rows)
    write_csv(out / "estimates_measured_baseline.csv", measured_rows)
    write_csv(out / "estimates_paper_baseline.csv", paper_rows)
    print(f"[done] output={out}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
