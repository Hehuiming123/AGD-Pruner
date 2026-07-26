#!/usr/bin/env python3
"""Train a causal Gate while label/cache shards are still being produced.

This is the streaming/rolling-buffer counterpart of ``train_gate_streaming.py``.
It consumes shard files directly instead of waiting for a merged ``index.json``:

* OpenVLA-OFT shards written by ``generate_openvla_oft_stageaware_unified_labels_cache.py``
  are tensorized dictionaries with ``token_feat/teacher/...`` tensors.
* PI0.5 VJP shards written by ``generate_stageaware_vjp_labels_cache.py`` store
  a ``records`` list.  Each record contains tensors and the V3Mix score is read
  from ``record["meta"]["causal_scores_log1p_sum_norm"]``.

The trainer keeps a recent rolling buffer and reuses each expensive gradient
label for a few optimization steps.  Optionally, it also keeps a small global
historical replay buffer.  The replay buffer approximates the old full-cache
epoch training property that older samples remain visible across the whole run,
without reintroducing a huge merged cache and repeated random disk reads.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import sys
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, Iterable, List, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.gate import GateConfig, GateMLP, gate_loss, overlap_at_keep, save_checkpoint, write_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Rolling-buffer Gate training from live feature-cache shards.")
    p.add_argument("--shard_dirs", nargs="+", required=True, help="Directories containing shard_*.pt files.")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--run_name", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=20260704)
    p.add_argument("--poll_interval", type=float, default=30.0)
    p.add_argument("--stop_when_done", action="store_true")
    p.add_argument("--done_files", nargs="*", default=[])
    p.add_argument("--expected_shards", type=int, default=0)
    p.add_argument("--max_records", type=int, default=0, help="Stop after consuming this many records; 0 means no cap.")
    p.add_argument("--buffer_records", type=int, default=256)
    p.add_argument("--replay_records", type=int, default=0, help="Reservoir size for historical replay samples; 0 disables replay.")
    p.add_argument("--replay_ratio", type=float, default=0.0, help="Fraction of each batch sampled from the historical replay buffer.")
    p.add_argument("--val_records", type=int, default=512)
    p.add_argument("--val_fraction", type=float, default=0.08)
    p.add_argument("--updates_per_shard", type=int, default=64)
    p.add_argument("--min_buffer_to_train", type=int, default=16)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--dist_weight", type=float, default=0.0)
    p.add_argument("--subset_weight", type=float, default=0.0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--pairs_per_camera", type=int, default=512)
    p.add_argument("--rank_margin", type=float, default=0.05)
    p.add_argument("--rank_strategy", choices=["hard_pairwise", "multi_keep_boundary", "all_rank_pairwise"], default="all_rank_pairwise")
    p.add_argument("--rank_scope", choices=["global", "per_camera"], default="global")
    p.add_argument("--keep_ratios", default="0.9,0.7,0.5,0.3,0.1")
    p.add_argument("--keep_weights", default="0.08,0.18,0.24,0.25,0.25")
    p.add_argument("--rank_temperature", type=float, default=0.2)
    p.add_argument("--boundary_width", type=float, default=0.15)
    p.add_argument("--boundary_boost", type=float, default=4.0)
    p.add_argument("--gap_weight", type=float, default=1.0)
    p.add_argument("--eval_every_shards", type=int, default=4)
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--torch_load_mmap", action="store_true")
    p.add_argument("--exit_if_no_new_after", type=float, default=0.0, help="Seconds to wait for new shards before exiting; 0 disables.")
    return p.parse_args()


def append_jsonl(path: Path, row: Dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def shard_files(shard_dirs: Sequence[str]) -> List[Path]:
    per_dir: List[List[Path]] = []
    for d in shard_dirs:
        files = sorted(Path(d).glob("shard_*.pt"))
        if files:
            per_dir.append(files)
    out: List[Path] = []
    max_len = max((len(x) for x in per_dir), default=0)
    # Round-robin across suite/platform shard dirs.  This keeps 2K/5K/10K
    # ablations much closer to suite-balanced sampling than plain path sort.
    for i in range(max_len):
        for files in per_dir:
            if i < len(files):
                out.append(files[i])
    return sorted(set(out), key=lambda p: out.index(p))


def done_ready(args: argparse.Namespace, processed: int) -> bool:
    if args.expected_shards and processed >= int(args.expected_shards):
        return True
    if args.done_files and all(Path(p).exists() for p in args.done_files):
        return True
    return False


def _clone_tensor(x, dtype=None) -> torch.Tensor:
    if not torch.is_tensor(x):
        x = torch.as_tensor(x)
    if dtype is not None:
        x = x.to(dtype=dtype)
    return x.detach().cpu().clone()


def _teacher_from_meta(meta: Dict, n_tok: int) -> torch.Tensor:
    for key in ("causal_scores_log1p_sum_norm", "causal_scores_sum_norm", "causal_scores", "causal_scores_raw"):
        if key in meta:
            arr = np.asarray(meta[key], dtype=np.float32).reshape(-1)
            if arr.size == n_tok:
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                arr[~np.isfinite(arr)] = 0.0
                arr[arr < 0] = 0.0
                s = float(arr.sum())
                if s > 0:
                    arr = arr / s
                return torch.from_numpy(arr.astype(np.float32, copy=False))
    raise KeyError("No V3Mix/causal teacher score found in record meta.")


def _install_numpy_pickle_compat() -> None:
    """Allow numpy-2 pickles to be read from older numpy environments."""
    try:
        import numpy as _np
        import numpy.core as _np_core
        import numpy.core.multiarray as _np_multiarray
        import numpy.core.numeric as _np_numeric

        sys.modules.setdefault("numpy._core", _np_core)
        sys.modules.setdefault("numpy._core.multiarray", _np_multiarray)
        sys.modules.setdefault("numpy._core.numeric", _np_numeric)
        sys.modules.setdefault("numpy._core._multiarray_umath", getattr(_np_core, "_multiarray_umath", _np_multiarray))
    except Exception:
        pass


def _label_path_for_cache_shard(path: Path) -> Path | None:
    # PI0.5 live cache:
    #   .../feature_cache_shards/shard_00042.pt
    #   .../labels_shards/labels_shard_00042.pkl
    if path.parent.name == "feature_cache_shards" and path.name.startswith("shard_"):
        sid = path.stem.split("_")[-1]
        cand = path.parent.parent / "labels_shards" / f"labels_shard_{sid}.pkl"
        if cand.exists():
            return cand
    # PI0.5 finalized cache hard-links the same shard files under feature_cache/shards.
    if path.parent.name == "shards" and path.parent.parent.name == "feature_cache":
        sid = path.stem.split("_")[-1]
        cand = path.parent.parent.parent / "labels_shards" / f"labels_shard_{sid}.pkl"
        if cand.exists():
            return cand
    return None


def _load_pi05_label_teachers(path: Path, expected: int) -> List[torch.Tensor] | None:
    label_path = _label_path_for_cache_shard(path)
    if label_path is None:
        return None
    _install_numpy_pickle_compat()
    with label_path.open("rb") as f:
        rows = pickle.load(f)
    if len(rows) != expected:
        raise RuntimeError(f"{label_path}: label/cache length mismatch {len(rows)} != {expected}")
    teachers: List[torch.Tensor] = []
    for row in rows:
        meta = row.get("v3mix", row)
        scores = np.asarray(meta["causal_scores_log1p_sum_norm"], dtype=np.float32).reshape(-1)
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        scores[scores < 0] = 0.0
        s = float(scores.sum())
        if s > 0:
            scores = scores / s
        teachers.append(torch.from_numpy(scores.astype(np.float32, copy=False)))
    return teachers


def normalize_record(rec: Dict) -> Dict:
    meta = dict(rec.get("meta", {}))
    token_feat = _clone_tensor(rec["token_feat"], torch.float16)
    n_tok = int(token_feat.shape[0])
    if "teacher" in rec:
        teacher = _clone_tensor(rec["teacher"], torch.float32)
    else:
        teacher = _teacher_from_meta(meta, n_tok)
    out = {
        "token_feat": token_feat,
        "pos": _clone_tensor(rec["pos"], torch.float32),
        "cam_id": _clone_tensor(rec["cam_id"], torch.long),
        "instr_embed": _clone_tensor(rec["instr_embed"], torch.float16),
        "state": _clone_tensor(rec.get("state", torch.zeros(8)), torch.float32),
        "teacher": teacher.float(),
        "meta": meta,
    }
    if "subset_teacher" in rec:
        out["subset_teacher"] = _clone_tensor(rec["subset_teacher"], torch.float32)
    return out


def records_from_tensor_shard(shard: Dict) -> Iterable[Dict]:
    n = int(shard["teacher"].shape[0])
    metas = shard.get("meta", [{} for _ in range(n)])
    for i in range(n):
        rec = {
            "token_feat": shard["token_feat"][i],
            "pos": shard["pos"][i],
            "cam_id": shard["cam_id"][i],
            "instr_embed": shard["instr_embed"][i],
            "state": shard["state"][i],
            "teacher": shard["teacher"][i],
            "meta": metas[i] if isinstance(metas, list) else {},
        }
        if "subset_teacher" in shard:
            rec["subset_teacher"] = shard["subset_teacher"][i]
        yield normalize_record(rec)


def load_records(path: Path, args: argparse.Namespace) -> List[Dict]:
    kwargs = {"map_location": "cpu", "weights_only": False}
    if args.torch_load_mmap:
        kwargs["mmap"] = True
    shard = torch.load(path, **kwargs)
    if isinstance(shard, dict) and "records" in shard:
        teachers = _load_pi05_label_teachers(path, len(shard["records"]))
        records = []
        for i, rec in enumerate(shard["records"]):
            if teachers is not None:
                rec = dict(rec)
                rec["teacher"] = teachers[i]
            records.append(normalize_record(rec))
        return records
    if isinstance(shard, dict) and "token_feat" in shard:
        return list(records_from_tensor_shard(shard))
    raise ValueError(f"Unsupported shard schema: {path}")


def stack_batch(records: Sequence[Dict], device: torch.device) -> Dict[str, torch.Tensor]:
    batch = {
        "token_feat": torch.stack([r["token_feat"] for r in records]).to(device=device, dtype=torch.float32, non_blocking=True),
        "pos": torch.stack([r["pos"] for r in records]).to(device=device, dtype=torch.float32, non_blocking=True),
        "cam_id": torch.stack([r["cam_id"] for r in records]).to(device=device, dtype=torch.long, non_blocking=True),
        "instr_embed": torch.stack([r["instr_embed"] for r in records]).to(device=device, dtype=torch.float32, non_blocking=True),
        "state": torch.stack([r["state"] for r in records]).to(device=device, dtype=torch.float32, non_blocking=True),
        "teacher": torch.stack([r["teacher"] for r in records]).to(device=device, dtype=torch.float32, non_blocking=True),
    }
    if all("subset_teacher" in r for r in records):
        batch["subset_teacher"] = torch.stack([r["subset_teacher"] for r in records]).to(device=device, dtype=torch.float32, non_blocking=True)
    return batch


def compute_loss(model: GateMLP, batch: Dict[str, torch.Tensor], args: argparse.Namespace):
    logits = model(batch["token_feat"], batch["pos"], batch["cam_id"], batch["instr_embed"], batch["state"])
    return gate_loss(
        logits,
        batch["teacher"],
        batch["cam_id"],
        subset_teacher=batch.get("subset_teacher"),
        dist_weight=args.dist_weight,
        subset_weight=args.subset_weight,
        temperature=args.temperature,
        pairs_per_camera=args.pairs_per_camera,
        margin=args.rank_margin,
        rank_strategy=args.rank_strategy,
        keep_ratios=args.keep_ratios,
        keep_weights=args.keep_weights,
        rank_temperature=args.rank_temperature,
        boundary_width=args.boundary_width,
        boundary_boost=args.boundary_boost,
        gap_weight=args.gap_weight,
        rank_scope=args.rank_scope,
    )


@torch.no_grad()
def evaluate(model: GateMLP, val_records: Sequence[Dict], args: argparse.Namespace, device: torch.device) -> Dict[str, float]:
    model.eval()
    if not val_records:
        model.train()
        return {"val_loss": float("nan"), "val_samples": 0, "overlap_mean": float("nan")}
    losses = []
    overlaps = {0.9: [], 0.7: [], 0.5: [], 0.3: [], 0.1: []}
    for start in range(0, len(val_records), args.batch_size):
        batch = stack_batch(val_records[start : start + args.batch_size], device)
        logits = model(batch["token_feat"], batch["pos"], batch["cam_id"], batch["instr_embed"], batch["state"])
        loss, _ = compute_loss(model, batch, args)
        losses.append(float(loss.detach().cpu()))
        for keep in overlaps:
            overlaps[keep].append(overlap_at_keep(logits, batch["teacher"], batch["cam_id"], keep))
    out = {"val_loss": float(np.mean(losses)), "val_samples": int(len(val_records))}
    for keep, vals in overlaps.items():
        out[f"overlap_keep_{keep:.1f}"] = float(np.mean(vals)) if vals else float("nan")
    out["overlap_mean"] = float(np.nanmean([v for k, v in out.items() if k.startswith("overlap_keep_")]))
    model.train()
    return out


def add_records(
    records: Sequence[Dict],
    train_buffer: Deque[Dict],
    val_buffer: Deque[Dict],
    replay_buffer: List[Dict],
    args: argparse.Namespace,
    rng: random.Random,
    consumed: int,
    replay_seen: int,
) -> tuple[int, int]:
    cap = int(args.max_records or 0)
    replay_cap = int(args.replay_records or 0)
    for rec in records:
        if cap and consumed >= cap:
            break
        if rng.random() < float(args.val_fraction):
            val_buffer.append(rec)
        else:
            train_buffer.append(rec)
            if replay_cap > 0:
                replay_seen += 1
                if len(replay_buffer) < replay_cap:
                    replay_buffer.append(rec)
                else:
                    j = rng.randrange(replay_seen)
                    if j < replay_cap:
                        replay_buffer[j] = rec
        consumed += 1
    return consumed, replay_seen


def sample_batch(train_buffer: Sequence[Dict], batch_size: int, rng: random.Random) -> List[Dict]:
    n = len(train_buffer)
    if n <= batch_size:
        return list(train_buffer)
    idxs = rng.sample(range(n), batch_size)
    return [train_buffer[i] for i in idxs]


def sample_mixed_batch(
    train_buffer: Sequence[Dict],
    replay_buffer: Sequence[Dict],
    batch_size: int,
    replay_ratio: float,
    rng: random.Random,
) -> List[Dict]:
    """Sample a batch from recent rolling data plus historical replay.

    The replay part is intentionally simple reservoir replay.  It addresses the
    main failure mode of pure rolling training: once an old shard leaves the
    recent buffer, it can no longer regularize later updates.  A small replay
    fraction keeps old suites/tasks/frame types visible while preserving the
    speed advantage of streaming label generation.
    """

    if not replay_buffer or replay_ratio <= 0:
        return sample_batch(train_buffer, batch_size, rng)
    replay_n = int(round(batch_size * float(replay_ratio)))
    replay_n = max(1, min(replay_n, batch_size - 1, len(replay_buffer)))
    recent_n = max(1, batch_size - replay_n)
    recent = sample_batch(train_buffer, recent_n, rng)
    if len(replay_buffer) <= replay_n:
        replay = list(replay_buffer)
    else:
        replay = [replay_buffer[i] for i in rng.sample(range(len(replay_buffer)), replay_n)]
    batch = recent + replay
    rng.shuffle(batch)
    return batch


def main() -> None:
    args = parse_args()
    thread_cap = int(os.environ.get("GATE_TORCH_NUM_THREADS", os.environ.get("OMP_NUM_THREADS", "8")))
    if thread_cap > 0:
        torch.set_num_threads(thread_cap)
        try:
            torch.set_num_interop_threads(max(1, min(4, thread_cap)))
        except RuntimeError:
            pass
    rng = random.Random(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.output_dir) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "args.json", vars(args))
    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    processed: set[str] = set()
    train_buffer: Deque[Dict] = deque(maxlen=int(args.buffer_records))
    replay_buffer: List[Dict] = []
    val_buffer: Deque[Dict] = deque(maxlen=int(args.val_records))
    model = None
    opt = None
    best_metric = -1.0
    consumed = 0
    replay_seen = 0
    step = 0
    last_new_time = time.time()
    started = time.time()

    print("[ROLLING_START] " + json.dumps(vars(args), ensure_ascii=False), flush=True)
    while True:
        candidates = [p for p in shard_files(args.shard_dirs) if str(p) not in processed and not str(p).endswith(".tmp")]
        if candidates:
            last_new_time = time.time()
        for path in candidates:
            if int(args.max_records or 0) and consumed >= int(args.max_records):
                break
            t0 = time.time()
            try:
                records = load_records(path, args)
            except Exception as exc:
                print(f"[WARN] failed to load {path}: {exc!r}", flush=True)
                continue
            before = consumed
            consumed, replay_seen = add_records(records, train_buffer, val_buffer, replay_buffer, args, rng, consumed, replay_seen)
            processed.add(str(path))
            if model is None and train_buffer:
                token_dim = int(train_buffer[0]["token_feat"].shape[-1])
                proprio_dim = int(train_buffer[0]["state"].numel())
                num_cameras = int(max(int(r["cam_id"].max().item()) for r in list(train_buffer)[: min(8, len(train_buffer))]) + 1)
                model = GateMLP(
                    GateConfig(
                        token_dim=token_dim,
                        hidden_dim=args.hidden_dim,
                        dropout=args.dropout,
                        proprio_dim=proprio_dim,
                        num_cameras=max(2, num_cameras),
                    )
                ).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
                print(f"[MODEL_INIT] token_dim={token_dim} proprio_dim={proprio_dim} num_cameras={max(2, num_cameras)} device={device}", flush=True)
            shard_train_steps = 0
            if model is not None and len(train_buffer) >= int(args.min_buffer_to_train):
                for _ in range(int(args.updates_per_shard)):
                    batch_recs = sample_mixed_batch(
                        train_buffer,
                        replay_buffer,
                        int(args.batch_size),
                        float(args.replay_ratio),
                        rng,
                    )
                    batch = stack_batch(batch_recs, device)
                    loss, parts = compute_loss(model, batch, args)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    step += 1
                    shard_train_steps += 1
                    if step % int(args.log_every) == 0:
                        row = {
                            "type": "train_step",
                            "step": step,
                            "consumed_records": consumed,
                            "processed_shards": len(processed),
                            "buffer_records": len(train_buffer),
                            "replay_records": len(replay_buffer),
                            "replay_seen": replay_seen,
                            "replay_ratio": float(args.replay_ratio),
                            **parts,
                            "time_unix": time.time(),
                        }
                        append_jsonl(metrics_path, row)
                        print("[TRAIN] " + json.dumps(row, ensure_ascii=False), flush=True)
            row = {
                "type": "shard_done",
                "path": str(path),
                "records_loaded": len(records),
                "records_used": consumed - before,
                "consumed_records": consumed,
                "processed_shards": len(processed),
                "buffer_records": len(train_buffer),
                "replay_records": len(replay_buffer),
                "replay_seen": replay_seen,
                "train_steps": shard_train_steps,
                "load_train_elapsed_s": time.time() - t0,
                "time_unix": time.time(),
            }
            append_jsonl(metrics_path, row)
            print("[SHARD_DONE] " + json.dumps(row, ensure_ascii=False), flush=True)

            if model is not None and len(processed) % max(1, int(args.eval_every_shards)) == 0:
                metrics = evaluate(model, list(val_buffer), args, device)
                metrics.update({"type": "eval", "step": step, "consumed_records": consumed, "processed_shards": len(processed), "time_unix": time.time()})
                append_jsonl(metrics_path, metrics)
                print("[EVAL] " + json.dumps(metrics, ensure_ascii=False), flush=True)
                if float(metrics.get("overlap_mean", -1.0)) > best_metric:
                    best_metric = float(metrics["overlap_mean"])
                    save_checkpoint(out_dir / "best.pt", model, opt, step, metrics, extra={"args": vars(args)})
                save_checkpoint(out_dir / "latest.pt", model, opt, step, metrics, extra={"args": vars(args)})

        cap_reached = int(args.max_records or 0) and consumed >= int(args.max_records)
        if cap_reached:
            break
        if args.stop_when_done and done_ready(args, len(processed)) and not candidates:
            break
        if args.exit_if_no_new_after and (time.time() - last_new_time) > float(args.exit_if_no_new_after):
            break
        time.sleep(float(args.poll_interval))

    if model is None:
        raise RuntimeError("No records consumed; no model trained.")
    final_metrics = evaluate(model, list(val_buffer), args, device)
    final_metrics.update({
        "type": "final",
        "step": step,
        "consumed_records": consumed,
        "processed_shards": len(processed),
        "buffer_records": len(train_buffer),
        "replay_records": len(replay_buffer),
        "replay_seen": replay_seen,
        "elapsed_s": time.time() - started,
        "best_overlap_mean": best_metric,
        "time_unix": time.time(),
    })
    append_jsonl(metrics_path, final_metrics)
    save_checkpoint(out_dir / "final.pt", model, opt, step, final_metrics, extra={"args": vars(args)})
    if not (out_dir / "best.pt").exists():
        save_checkpoint(out_dir / "best.pt", model, opt, step, final_metrics, extra={"args": vars(args)})
    write_json(out_dir / "summary.json", final_metrics)
    print("[ROLLING_DONE] " + json.dumps(final_metrics, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
