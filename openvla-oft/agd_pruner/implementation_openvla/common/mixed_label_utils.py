"""Utilities for self/residual mixed action-gradient labels."""

from __future__ import annotations

import numpy as np


def robust01(scores: np.ndarray, q_low: float = 10.0, q_high: float = 90.0) -> np.ndarray:
    """Per-frame robust normalization to [0, 1].

    We normalize self and residual gradients independently before mixing them.
    This prevents one very sharp residual frame from dominating the label
    scale.
    """
    s = np.nan_to_num(np.asarray(scores, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    s = np.maximum(s, 0.0)
    if s.size == 0:
        return s
    lo = float(np.percentile(s, q_low))
    hi = float(np.percentile(s, q_high))
    if hi - lo < 1e-8:
        mx = float(s.max())
        return (s / (mx + 1e-12)).astype(np.float32) if mx > 0 else np.zeros_like(s, dtype=np.float32)
    return np.clip((s - lo) / (hi - lo + 1e-8), 0.0, 1.0).astype(np.float32)


def residual_weight(
    residual_error: float,
    q50: float,
    q90: float,
    *,
    mid_weight: float = 0.2,
    outlier_weight: float = 0.05,
) -> float:
    """Piecewise confidence weight for residual-gradient labels.

    If the policy prediction is close to the expert action, residual gradients
    are trusted.  If the residual is large, we down-weight it because it may
    describe how to fix a bad prediction rather than which visual evidence is
    needed for the current policy manifold.
    """
    e = float(residual_error)
    q50 = float(q50)
    q90 = max(float(q90), q50 + 1e-8)
    if e <= q50:
        return 1.0
    if e >= q90:
        return float(outlier_weight)
    t = (e - q50) / (q90 - q50 + 1e-8)
    return float((1.0 - t) * 1.0 + t * float(mid_weight))


def mixed_scores(
    self_scores: np.ndarray,
    residual_scores: np.ndarray,
    residual_error: float,
    q50: float,
    q90: float,
    *,
    lambda_max: float = 0.3,
    mid_weight: float = 0.2,
    outlier_weight: float = 0.05,
) -> tuple[np.ndarray, dict]:
    """Blend self-action and expert-residual gradient labels."""
    s_self = robust01(self_scores)
    s_res = robust01(residual_scores)
    w = residual_weight(residual_error, q50, q90, mid_weight=mid_weight, outlier_weight=outlier_weight)
    lam = float(lambda_max) * float(w)
    mix = (1.0 - lam) * s_self + lam * s_res
    return mix.astype(np.float32), {
        "lambda_t": float(lam),
        "residual_weight": float(w),
        "residual_error": float(residual_error),
        "lambda_max": float(lambda_max),
        "q50": float(q50),
        "q90": float(q90),
    }


def rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Small Spearman-style rank correlation without scipy."""
    a = np.asarray(a).reshape(-1)
    b = np.asarray(b).reshape(-1)
    if a.size != b.size or a.size <= 1:
        return 0.0
    ra = np.argsort(np.argsort(a)).astype(np.float32)
    rb = np.argsort(np.argsort(b)).astype(np.float32)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    return float((ra * rb).sum() / (denom + 1e-12))


def topk_overlap(a: np.ndarray, b: np.ndarray, keep_ratio: float) -> float:
    a = np.asarray(a).reshape(-1)
    b = np.asarray(b).reshape(-1)
    k = max(1, min(a.size, int(round(a.size * float(keep_ratio)))))
    ia = set(np.argpartition(-a, k - 1)[:k].tolist())
    ib = set(np.argpartition(-b, k - 1)[:k].tolist())
    return float(len(ia & ib) / max(1, k))
