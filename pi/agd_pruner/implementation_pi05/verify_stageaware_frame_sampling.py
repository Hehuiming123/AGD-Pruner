#!/usr/bin/env python3
"""Verify stage-aware frame sampling (no model needed — pure numpy/RLDS).

Outputs: sampling_manifest.jsonl, sampling_summary.csv, sampling_errors.json,
         figures/*.png

Usage: python verify_stageaware_frame_sampling.py
"""
from __future__ import annotations
import json, math, os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "openvla-oft"))

from causal_pruning.common.rlds_utils import iter_rlds_episodes, sample_indices

# ── config ──────────────────────────────────────────────────────────────
EVENT_CONFIGS = {
    "libero_spatial": {"uniform": 20, "n_action": 2, "n_gripper": 2, "n_dir": 1, "n_tail": 0},
    "libero_object":  {"uniform": 20, "n_action": 2, "n_gripper": 2, "n_dir": 1, "n_tail": 0},
    "libero_goal":    {"uniform": 20, "n_action": 3, "n_gripper": 3, "n_dir": 1, "n_tail": 3},
    "libero_10":      {"uniform": 30, "n_action": 6, "n_gripper": 5, "n_dir": 3, "n_tail": 6},
}
MAX_EPISODES = {"libero_spatial": 50, "libero_object": 50, "libero_goal": 50, "libero_10": 60
}
DATA_DIR = "data/modified_libero_rlds"
OUT = Path("../outputs/pi05_pruning/verify_sampling")
MAX_EPISODES = {"libero_spatial": 100, "libero_object": 100, "libero_goal": 100, "libero_10": 200}


# ── event signals ───────────────────────────────────────────────────────
def _action_change(a):
    if a.ndim < 2 or a.shape[1] < 3: return np.zeros(len(a))
    return np.linalg.norm(np.diff(a[:, :6], axis=0, prepend=a[:1, :6]), axis=-1)

def _gripper_change(a):
    if a.ndim < 2 or a.shape[1] < 7: return np.zeros(len(a))
    return np.abs(np.diff(a[:, -1], prepend=a[-1:, -1]))

def _direction_change(a):
    if a.ndim < 2 or a.shape[1] < 6: return np.zeros(len(a))
    v = a[:, :6] + 1e-8; n = np.linalg.norm(v, axis=-1, keepdims=True)
    vn = v / n; vp = np.roll(vn, 1, axis=0); vp[0] = vn[0]
    return 1.0 - np.sum(vn * vp, axis=-1)


def event_indices(steps, cfg):
    """Return {idx: reason} dict for event frames (dedup, sorted, with
    neighbours t-1,t,t+1)."""
    T = len(steps)
    pool = {}
    a = np.array([s["action"] for s in steps], dtype=np.float32)

    for key, fn, label in [("n_action", _action_change, "action_change"),
                            ("n_gripper", _gripper_change, "gripper_change"),
                            ("n_dir", _direction_change, "direction_change")]:
        n = cfg.get(key, 0)
        if n > 0:
            scores = fn(a)
            for i in np.argsort(scores)[::-1][: n * 3]:
                if i not in pool: pool[int(i)] = label

    n_tail = cfg.get("n_tail", 0)
    if n_tail > 0:
        tail_start = int(T * 0.7)
        tail_idxs = np.linspace(tail_start, T - 1, n_tail * 2, dtype=int)
        for i in tail_idxs:
            if i not in pool: pool[int(i)] = "tail"

    # Expand with neighbours
    expanded = {}
    for i in sorted(pool):
        for d in (-1, 0, 1):
            if 0 <= i + d < T:
                expanded[i + d] = pool[i]
    return dict(sorted(expanded.items()))


def sample_frames(steps, cfg):
    """Return sorted dedup list of (idx, reason) tuples."""
    T = len(steps)
    uniform_n = cfg["uniform"]
    target = uniform_n + sum(v for k, v in cfg.items() if k.startswith("n_"))
    uniform_idx = set(int(i) for i in sample_indices(T, uniform_n, 0, 0))

    events = event_indices(steps, cfg)
    all_idx = set(uniform_idx) | set(events.keys())

    # Time-bucket fair culling if over target
    if len(all_idx) > target:
        buckets = np.array_split(range(T), 5)
        kept = set()
        per_bucket = max(1, target // 5)
        for b in buckets:
            b_set = [(i, i in uniform_idx, events.get(i, ""))
                     for i in all_idx if b[0] <= i <= b[-1]]
            b_set.sort(key=lambda x: (not x[1], x[2] == ""))
            kept.update(i for i, _, _ in b_set[:per_bucket])
        all_idx = kept

    result = []
    for i in sorted(all_idx)[:target]:
        reason = "uniform" if i in uniform_idx else events.get(i, "overflow")
        result.append((i, reason))
    return result


# ── main ────────────────────────────────────────────────────────────────
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    manifest_lines = []
    all_stats = []
    errors = []
    overall_pass = True

    for suite, cfg in EVENT_CONFIGS.items():
        print(f"\n{'='*60}\n{suite}\n{'='*60}")
        _, _, dataset = iter_rlds_episodes(Path(DATA_DIR), suite)
        suite_stats = defaultdict(list)

        ep_list = list(dataset)[:MAX_EPISODES.get(suite, 100)]
        n_eps = len(ep_list)
        target_frames = cfg["uniform"] + sum(v for k, v in cfg.items() if k.startswith("n_"))

        for ep_idx, ep in enumerate(tqdm(ep_list, desc=suite)):
            try:
                steps = list(ep["steps"])
            except Exception:
                continue
            T = len(steps)
            if T < 5: continue
            try:
                instr = str(steps[0].get("language_instruction", "")) if steps else ""
            except Exception:
                instr = "unknown"

            frames = sample_frames(steps, cfg)
            idxs = [f[0] for f in frames]
            reasons = [f[1] for f in frames]

            # Checks
            checks_ok = True
            if len(set(idxs)) != len(idxs):
                errors.append(f"{suite} ep{ep_idx}: duplicates found")
                checks_ok = False
            if sorted(idxs) != idxs:
                errors.append(f"{suite} ep{ep_idx}: not sorted")
                checks_ok = False
            if idxs and (min(idxs) < 0 or max(idxs) >= T):
                errors.append(f"{suite} ep{ep_idx}: out of bounds")
                checks_ok = False

            n_uniform = sum(1 for r in reasons if r == "uniform")
            n_event = len(frames) - n_uniform
            n_action = sum(1 for r in reasons if "action" in r)
            n_gripper = sum(1 for r in reasons if "gripper" in r)
            n_dir = sum(1 for r in reasons if "direction" in r)
            n_tail = sum(1 for r in reasons if r == "tail")
            # tail coverage: frames in last 30%
            tail_start = int(T * 0.7)
            n_tail_coverage = sum(1 for i in idxs if i >= tail_start)

            shortage = target_frames - len(frames)
            if shortage > 0:
                reason_str = f"gripper={n_gripper}(need {cfg.get('n_gripper',0)})"
                errors.append(f"{suite} ep{ep_idx}: {shortage} frames short "
                              f"({reason_str})")
                checks_ok = False

            suite_stats["T"].append(T)
            suite_stats["actual"].append(len(frames))
            suite_stats["uniform"].append(n_uniform)
            suite_stats["event"].append(n_event)
            suite_stats["action"].append(n_action)
            suite_stats["gripper"].append(n_gripper)
            suite_stats["dir"].append(n_dir)
            suite_stats["tail"].append(n_tail)
            suite_stats["tail_cov"].append(n_tail_coverage)
            suite_stats["shortage"].append(shortage)
            suite_stats["pass"].append(int(checks_ok))

            manifest_lines.append({
                "suite": suite, "episode": ep_idx, "T": T,
                "target": target_frames, "n_frames": len(frames),
                "idxs": idxs, "reasons": reasons,
                "instr": instr[:80], "pass": checks_ok,
            })

            # Visualize 5 random episodes per suite
            if ep_idx < 5 or (suite == "libero_10" and any(
                kw in instr.lower() for kw in
                ["microwave", "moka pot", "drawer", "close", "both", "stove"])):
                if ep_idx < 5 or len(os.listdir(OUT / "figures")) < 10 + (5 if suite == "libero_10" else 0):
                    fig, ax = plt.subplots(figsize=(14, 3))
                    ax.set_xlim(0, T); ax.set_ylim(0, 1.5)
                    colors = {"uniform": "C0", "action_change": "C3",
                              "gripper_change": "C2", "direction_change": "C4",
                              "tail": "C1", "overflow": "gray"}
                    for reason in set(reasons):
                        pts = [i for i, r in zip(idxs, reasons) if r == reason]
                        if pts:
                            ax.scatter(pts, [1]*len(pts), c=colors.get(reason, "gray"),
                                       label=reason, s=30, zorder=2)
                    ax.set_yticks([1]); ax.set_yticklabels(["frames"])
                    ax.set_title(f"{suite} ep{ep_idx} T={T} target={target_frames} "
                                 f"actual={len(frames)} — {instr[:60]}")
                    ax.legend(ncol=6, fontsize=7, loc='lower right')
                    plt.tight_layout()
                    tag = instr[:30].replace(" ", "_").replace("/", "_")[:40]
                    plt.savefig(OUT / "figures" / f"{suite}_ep{ep_idx}_{tag}.png",
                                dpi=120, bbox_inches='tight')
                    plt.close()

        # ── suite summary ──
        print(f"\n  Episodes: {n_eps}")
        print(f"  Target frames/ep: {target_frames}")
        print(f"  Actual mean:  {np.mean(suite_stats['actual']):.1f}")
        print(f"  Actual range: {np.min(suite_stats['actual'])}–{np.max(suite_stats['actual'])}")
        print(f"  Uniform mean: {np.mean(suite_stats['uniform']):.1f}")
        print(f"  Event mean:   {np.mean(suite_stats['event']):.1f}")
        print(f"  Action/Grip/Dir/Tail: {np.mean(suite_stats['action']):.1f}/"
              f"{np.mean(suite_stats['gripper']):.1f}/"
              f"{np.mean(suite_stats['dir']):.1f}/"
              f"{np.mean(suite_stats['tail']):.1f}")
        print(f"  Tail coverage: {np.mean(suite_stats['tail_cov']):.1f}")
        print(f"  Shortage mean: {np.mean(suite_stats['shortage']):.1f}")
        pass_rate = np.mean(suite_stats['pass'])
        print(f"  Pass rate: {pass_rate:.1%}")
        if pass_rate < 1.0: overall_pass = False

        all_stats.append({
            "suite": suite, "n_eps": n_eps,
            "target": target_frames,
            "actual_mean": np.mean(suite_stats['actual']),
            "actual_min": np.min(suite_stats['actual']),
            "actual_max": np.max(suite_stats['actual']),
            "uniform_mean": np.mean(suite_stats['uniform']),
            "event_mean": np.mean(suite_stats['event']),
            "action_mean": np.mean(suite_stats['action']),
            "gripper_mean": np.mean(suite_stats['gripper']),
            "dir_mean": np.mean(suite_stats['dir']),
            "tail_mean": np.mean(suite_stats['tail']),
            "tail_cov_mean": np.mean(suite_stats['tail_cov']),
            "shortage_mean": np.mean(suite_stats['shortage']),
            "pass_rate": pass_rate,
            "T_mean": np.mean(suite_stats['T']),
        })

    # ── save ──
    with open(OUT / "sampling_manifest.jsonl", "w") as f:
        for line in manifest_lines:
            f.write(json.dumps(line) + "\n")
    pd.DataFrame(all_stats).to_csv(OUT / "sampling_summary.csv", index=False)
    with open(OUT / "sampling_errors.json", "w") as f:
        json.dump(errors, f, indent=2)

    print(f"\n{'='*60}")
    print(f"{'PASS ✅' if overall_pass else 'FAIL ❌'}: stage-aware sampling "
          f"{'matches' if overall_pass else 'MISMATCH'} required policy")
    print(f"Results: {OUT}/")
    import pandas as pd
    print(pd.DataFrame(all_stats).to_string())


if __name__ == "__main__":
    import pandas as pd
    main()
