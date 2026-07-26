#!/usr/bin/env python3
"""Export stage-aware sampling manifest from RLDS — CPU only, no JAX/GPU.

Usage (one suite at a time):
    python export_rlds_sampling_manifest.py --suite libero_spatial
"""
import argparse, json, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "openvla-oft"))
from causal_pruning.common.rlds_utils import iter_rlds_episodes, sample_indices

EVENT_CONFIGS = {
    "libero_spatial": {"uniform": 20, "n_action": 2, "n_gripper": 2, "n_dir": 1, "n_tail": 0},
    "libero_object":  {"uniform": 20, "n_action": 2, "n_gripper": 2, "n_dir": 1, "n_tail": 0},
    "libero_goal":    {"uniform": 20, "n_action": 3, "n_gripper": 3, "n_dir": 1, "n_tail": 3},
    "libero_10":      {"uniform": 30, "n_action": 6, "n_gripper": 5, "n_dir": 3, "n_tail": 6},
}

# ── event signals (pure numpy) ──────────────────────────────────────────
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

def event_indices(act_arr, cfg):
    T = len(act_arr)
    pool = {}
    for key, fn, label in [("n_action", _action_change, "action_change"),
                            ("n_gripper", _gripper_change, "gripper_change"),
                            ("n_dir", _direction_change, "direction_change")]:
        n = cfg.get(key, 0)
        if n > 0:
            scores = fn(act_arr)
            for i in np.argsort(scores)[::-1][: n * 3]:
                if int(i) not in pool: pool[int(i)] = label
    n_tail = cfg.get("n_tail", 0)
    if n_tail > 0:
        tail_start = int(T * 0.7)
        for i in np.linspace(tail_start, T - 1, n_tail * 2, dtype=int):
            if int(i) not in pool: pool[int(i)] = "tail"
    expanded = {}
    for i in sorted(pool):
        for d in (-1, 0, 1):
            ni = i + d
            if 0 <= ni < T and ni not in expanded:
                expanded[ni] = pool[i]
    return expanded  # {idx: reason}


def sample_frames(act_arr, cfg):
    T = len(act_arr)
    uniform_n = cfg["uniform"]
    target = uniform_n + sum(v for k, v in cfg.items() if k.startswith("n_"))
    uni = set(int(i) for i in sample_indices(T, uniform_n, 0, 0))
    events = event_indices(act_arr, cfg)
    all_idx = sorted(uni | set(events.keys()))

    # Cull if over
    if len(all_idx) > target:
        buckets = np.array_split(range(T), 5)
        kept = set()
        per_bucket = max(1, target // 5)
        for b in buckets:
            b_set = [(i, i in uni, events.get(i, "")) for i in all_idx if b[0] <= i <= b[-1]]
            b_set.sort(key=lambda x: (not x[1], x[2] == ""))
            kept.update(i for i, _, _ in b_set[:per_bucket])
        all_idx = sorted(kept)[:target]

    # Backfill if under
    used = set(all_idx)
    if len(all_idx) < target and T >= target:
        for fn, label in [(_action_change, "bf_action"), (_gripper_change, "bf_gripper"),
                            (_direction_change, "bf_direction")]:
            if len(all_idx) >= target: break
            scores = fn(act_arr)
            for i in np.argsort(scores)[::-1]:
                if i not in used and 0 <= i < T:
                    all_idx.append(int(i)); used.add(i)
                    if len(all_idx) >= target: break
        if len(all_idx) < target:
            ts = int(T * 0.7); rc = sorted(set(range(ts, T)) - used)
            need = target - len(all_idx)
            step = max(1, len(rc) // need) if rc else 1
            for i in rc[::step]:
                if len(all_idx) >= target: break
                all_idx.append(i); used.add(i)
        if len(all_idx) < target:
            for uni_i in sorted(uni):
                if len(all_idx) >= target: break
                for d in (1, -1, 2, -2):
                    ni = uni_i + d
                    if 0 <= ni < T and ni not in used:
                        all_idx.append(ni); used.add(ni)
                        if len(all_idx) >= target: break
        if len(all_idx) < target:
            rem = sorted(set(range(T)) - used); need = target - len(all_idx)
            step = max(1, len(rem) // need) if rem else 1
            for i in rem[::step]:
                if len(all_idx) >= target: break
                all_idx.append(i)

    all_idx = sorted(all_idx)[:target]
    # Assign reasons
    result = []
    for i in all_idx:
        if i in uni: reason = "uniform"
        elif i in events: reason = events[i]
        else: reason = "backfill"
        result.append((int(i), reason))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", required=True, choices=list(EVENT_CONFIGS))
    p.add_argument("--data_dir", default="data/modified_libero_rlds")
    p.add_argument("--output_dir", default="../outputs/pi05_pruning/cache_pi05_stageaware")
    args = p.parse_args()
    cfg = EVENT_CONFIGS[args.suite]
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    manifest_path = out / f"manifest_{args.suite}.jsonl"
    stats = {"n_eps": 0, "T": [], "actual": [], "short": 0, "target": cfg["uniform"] +
             sum(v for k, v in cfg.items() if k.startswith("n_"))}
    t0 = time.perf_counter()
    lines = []
    _, _, ds = iter_rlds_episodes(Path(args.data_dir), args.suite)

    for ep_idx, ep in enumerate(ds):
        try: steps = list(ep["steps"])
        except: continue
        T = len(steps)
        if T < 5: continue
        try:
            act_arr = np.array([np.asarray(s["action"]) for s in steps], dtype=np.float32)
        except Exception:
            act_arr = np.zeros((T, 7), dtype=np.float32)
        instr = str(steps[0].get("language_instruction", "")) if steps else ""

        frames = sample_frames(act_arr, cfg)
        stats["n_eps"] += 1; stats["T"].append(T); stats["actual"].append(len(frames))
        if len(frames) < stats["target"]: stats["short"] += 1

        for fi, (si, reason) in enumerate(frames):
            lines.append(json.dumps({
                "suite": args.suite, "episode_id": ep_idx,
                "frame_index": si, "frame_rank": fi,
                "sampling_reason": reason,
                "episode_length": T,
                "instruction": instr[:120],
                "target_count": stats["target"],
                "actual_count": len(frames),
                "short_trajectory": len(frames) < stats["target"],
            }))

        if len(lines) >= 5000:
            with open(manifest_path, "a") as f:
                for line in lines: f.write(line + "\n")
            lines = []
            print(f"[{args.suite}] {stats['n_eps']} eps, {stats['n_eps']/(time.perf_counter()-t0)*3600:.0f} eps/h",
                  flush=True)

    if lines:
        with open(manifest_path, "a") as f:
            for line in lines: f.write(line + "\n")

    elapsed = time.perf_counter() - t0
    summary = {
        "suite": args.suite, "n_episodes": stats["n_eps"],
        "target_frames": stats["target"],
        "actual_mean": np.mean(stats["actual"]), "actual_min": np.min(stats["actual"]),
        "actual_max": np.max(stats["actual"]), "short_count": stats["short"],
        "T_mean": np.mean(stats["T"]), "elapsed_s": elapsed,
    }
    (out / f"summary_{args.suite}.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[DONE] {args.suite}: {stats['n_eps']} eps in {elapsed:.0f}s")
    print(f"  Frames: target={stats['target']}, actual mean={np.mean(stats['actual']):.1f}, "
          f"short={stats['short']}/{stats['n_eps']}")
    print(f"  -> {manifest_path}")


if __name__ == "__main__":
    main()
