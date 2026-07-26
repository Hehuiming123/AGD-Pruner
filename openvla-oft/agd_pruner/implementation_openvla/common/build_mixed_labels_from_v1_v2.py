#!/usr/bin/env python3
"""Build V3 mixed labels by strictly merging complete V1 and V2 labels.

This is the preferred path when full V1 self-action labels and full V2
expert-residual labels already exist.  It avoids recomputing expensive
gradient labels and guarantees that the mixed label uses exactly the same
RLDS episode/step/image alignment as the two source label sets.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

from mixed_label_utils import mixed_scores, rank_corr, topk_overlap
from rlds_utils import normalize_scores


EXPECTED = {
    "libero_spatial": 8640,
    "libero_object": 9080,
    "libero_goal": 8560,
    "libero_10": 7580,
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--v1_dir", default="outputs/causal_pruning_v1_self_action_labels_full")
    p.add_argument("--v2_dir", default="outputs/causal_pruning_v2_expert_residual_labels_full")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--calibration_json_split12", default="outputs/v3_mixed_label_pipeline_split12/calibration/mixed_label_calibration_summary.json")
    p.add_argument("--calibration_json_split34", default="outputs/v3_mixed_label_pipeline_split34/calibration/mixed_label_calibration_summary.json")
    p.add_argument("--suites", nargs="+", default=list(EXPECTED))
    p.add_argument("--lambda_max", type=float, default=0.3)
    p.add_argument("--mid_weight", type=float, default=0.2)
    p.add_argument("--outlier_weight", type=float, default=0.05)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def read_pickle(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def write_pickle(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_calibration(args, suite: str) -> tuple[float, float, str]:
    calib_path = Path(args.calibration_json_split12 if suite in {"libero_spatial", "libero_object"} else args.calibration_json_split34)
    calib = json.loads(calib_path.read_text())
    q = calib["suite_summaries"][suite]["residual_error_quantiles"]
    return float(q["q50"]), float(q["q90"]), str(calib_path)


def assert_summary(root: Path, suite: str, expected: int, objective: str) -> dict:
    p = root / f"gradient_labels_{suite}_summary.json"
    if not p.exists():
        raise FileNotFoundError(p)
    obj = json.loads(p.read_text())
    n = int(obj.get("num_labels", -1))
    fail = int(obj.get("num_failures", -1))
    if n != expected or fail != 0:
        raise RuntimeError(f"{suite} {root}: num_labels={n}, expected={expected}, failures={fail}")
    if objective and obj.get("objective") != objective:
        raise RuntimeError(f"{suite} {root}: objective={obj.get('objective')} expected={objective}")
    return obj


def assert_aligned(suite: str, idx: int, a: dict, b: dict) -> None:
    keys = [
        "suite",
        "source_suite",
        "dataset_name",
        "episode_index",
        "episode_id",
        "step_index",
        "sample_rank_in_episode",
        "samples_per_episode",
        "task_id",
        "instruction",
        "language_instruction",
        "num_vis_tokens",
    ]
    for k in keys:
        if a.get(k) != b.get(k):
            raise RuntimeError(f"{suite} record {idx} mismatch key={k}: {a.get(k)!r} vs {b.get(k)!r}")
    if a.get("image_sha1") != b.get("image_sha1"):
        raise RuntimeError(f"{suite} record {idx} image_sha1 mismatch")
    if np.asarray(a.get("state"), dtype=np.float32).shape != np.asarray(b.get("state"), dtype=np.float32).shape:
        raise RuntimeError(f"{suite} record {idx} state shape mismatch")
    if not np.allclose(np.asarray(a.get("state"), dtype=np.float32), np.asarray(b.get("state"), dtype=np.float32), atol=1e-6):
        raise RuntimeError(f"{suite} record {idx} state mismatch")


def build_record(args, suite: str, idx: int, v1: dict, v2: dict, q50: float, q90: float, calib_path: str) -> tuple[dict, float]:
    assert_aligned(suite, idx, v1, v2)
    self_scores = np.asarray(v1["causal_scores_raw"], dtype=np.float32)
    residual_scores = np.asarray(v2["causal_scores_raw"], dtype=np.float32)
    residual_error = float(v2.get("objective_value", 0.0))
    mixed, info = mixed_scores(
        self_scores,
        residual_scores,
        residual_error,
        q50,
        q90,
        lambda_max=float(args.lambda_max),
        mid_weight=float(args.mid_weight),
        outlier_weight=float(args.outlier_weight),
    )
    norms = normalize_scores(mixed)
    rec = dict(v1)
    rec.update(
        {
            "schema_version": "openvla_oft_gradient_causal_v4_mixed_self_residual_merged",
            "label_type": "mixed_self_action_and_expert_residual_gradient",
            "label_version": "v3_mixed_self_residual_merged_from_v1_v2",
            "objective": "mixed_self_l2_sum_plus_weighted_expert_residual_l2_sum",
            "objective_value": float((1.0 - info["lambda_t"]) * float(v1["objective_value"]) + info["lambda_t"] * residual_error),
            "causal_scores": norms["raw"],
            "causal_scores_raw": norms["raw"],
            "causal_scores_sum_norm": norms["sum_norm"],
            "causal_scores_max_norm": norms["max_norm"],
            "causal_scores_log1p_sum_norm": norms["log1p_sum_norm"],
            "teacher_action": v1["teacher_action"],
            "full_action": v1["full_action"],
            "gradient_target": v1.get("gradient_target", "projected_vision_embeddings"),
            "hidden_alignment": v1.get("hidden_alignment"),
            "created_at_unix": time.time(),
            "causal_scores_self_raw": self_scores,
            "causal_scores_residual_raw": residual_scores,
            "self_objective_value": float(v1["objective_value"]),
            "residual_objective_value": residual_error,
            "residual_error": residual_error,
            "mixed_label_info": {
                **info,
                "suite_q50": float(q50),
                "suite_q90": float(q90),
                "calibration_json": calib_path,
                "source_v1_objective": v1.get("objective"),
                "source_v2_objective": v2.get("objective"),
                "self_res_rank_corr": rank_corr(self_scores, residual_scores),
                "self_res_overlap_keep_0.3": topk_overlap(self_scores, residual_scores, 0.3),
                "self_res_overlap_keep_0.1": topk_overlap(self_scores, residual_scores, 0.1),
            },
            "expert_action_raw": v2.get("expert_action_raw"),
            "expert_action_norm": v2.get("expert_action_norm"),
            "expert_action_valid_mask": v2.get("expert_action_valid_mask"),
            "residual_action_norm": v2.get("residual_action_norm"),
            "source_label_dirs": {
                "v1_self_action": str(args.v1_dir),
                "v2_expert_residual": str(args.v2_dir),
            },
            "merge_alignment_keys": [
                "episode_index",
                "step_index",
                "sample_rank_in_episode",
                "instruction",
                "image_sha1",
                "state",
            ],
        }
    )
    return rec, float(info["lambda_t"])


def main() -> None:
    args = parse_args()
    v1_dir = Path(args.v1_dir)
    v2_dir = Path(args.v2_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    validation = {}
    for suite in args.suites:
        expected = EXPECTED[suite]
        label_path = out_dir / f"gradient_labels_{suite}.pkl"
        summary_path = out_dir / f"gradient_labels_{suite}_summary.json"
        if (label_path.exists() or summary_path.exists()) and not args.overwrite:
            raise FileExistsError(f"{label_path} exists; pass --overwrite")

        v1_summary = assert_summary(v1_dir, suite, expected, "self_l2_sum")
        v2_summary = assert_summary(v2_dir, suite, expected, "expert_residual_l2_sum")
        v1_records = read_pickle(v1_dir / f"gradient_labels_{suite}.pkl")
        v2_records = read_pickle(v2_dir / f"gradient_labels_{suite}.pkl")
        if len(v1_records) != expected or len(v2_records) != expected:
            raise RuntimeError(f"{suite}: source pkl len mismatch: v1={len(v1_records)} v2={len(v2_records)} expected={expected}")

        q50, q90, calib_path = load_calibration(args, suite)
        records = []
        lambda_vals = []
        for i, (r1, r2) in enumerate(zip(v1_records, v2_records)):
            rec, lam = build_record(args, suite, i, r1, r2, q50, q90, calib_path)
            records.append(rec)
            lambda_vals.append(lam)

        write_pickle(label_path, records)
        summary = {
            "schema_version": "openvla_oft_gradient_causal_v4_mixed_self_residual_merged",
            "suite": suite,
            "num_labels": len(records),
            "num_failures": 0,
            "num_candidates": expected,
            "objective": "mixed_self_l2_sum_plus_weighted_expert_residual_l2_sum",
            "source_v1_summary": v1_summary,
            "source_v2_summary": v2_summary,
            "calibration_json": calib_path,
            "q50": float(q50),
            "q90": float(q90),
            "lambda_max": float(args.lambda_max),
            "lambda_t_mean": float(np.mean(lambda_vals)) if lambda_vals else 0.0,
            "lambda_t_min": float(np.min(lambda_vals)) if lambda_vals else 0.0,
            "lambda_t_max": float(np.max(lambda_vals)) if lambda_vals else 0.0,
            "strict_alignment_checked": True,
            "built_from_existing_v1_v2_labels": True,
        }
        write_json(summary_path, summary)
        validation[suite] = {
            "num_labels": len(records),
            "num_failures": 0,
            "source_v1": str(v1_dir),
            "source_v2": str(v2_dir),
        }
        print(f"[MERGE_DONE] {suite}: {len(records)} -> {label_path}")

    write_json(out_dir / "STRICT_VALIDATION.json", validation)
    print(f"[MERGE_DONE] strict validation -> {out_dir / 'STRICT_VALIDATION.json'}")


if __name__ == "__main__":
    main()
