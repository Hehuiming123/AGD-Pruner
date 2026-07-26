#!/usr/bin/env python3
"""Shared schema for PI0.5 pruning experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
PRUNE_RATES = (0.3, 0.5, 0.7, 0.9)


class PruningPosition(str, Enum):
    PRE_LLM = "pre-LLM"
    LAYER = "layer pruning"
    KV_CACHE = "KV cache"


class Method(str, Enum):
    FULL = "full"
    OURS_GATE_V1 = "ours_gate_v1"
    OURS_V3MIX_GUARDED = "ours_v3mix_guarded"
    OURS_V3MIX_RISK = "ours_v3mix_risk"
    ACTION_ATTN = "action_attn"
    TEXT_ATTN = "text_attn"
    RANDOM = "random"
    VLA_IAP = "vla_iap"
    VLA_ADP = "vla_adp"
    SPECPRUNE_VLA = "specprune_vla"
    VLA_PRUNER_PRELLM = "vla_pruner_prellm"
    VLA_PRUNER_LAYER = "vla_pruner_layer"
    FASTV_PRELLM = "fastv_prellm"
    FASTV_LAYER = "fastv_layer"
    VLA_CACHE_PRELLM = "vla_cache_prellm"
    VLA_CACHE_KV = "vla_cache_kv"


METHOD_POSITION: dict[Method, PruningPosition] = {
    Method.FULL: PruningPosition.PRE_LLM,
    Method.OURS_GATE_V1: PruningPosition.PRE_LLM,
    Method.OURS_V3MIX_GUARDED: PruningPosition.PRE_LLM,
    Method.OURS_V3MIX_RISK: PruningPosition.PRE_LLM,
    Method.ACTION_ATTN: PruningPosition.PRE_LLM,
    Method.TEXT_ATTN: PruningPosition.PRE_LLM,
    Method.RANDOM: PruningPosition.PRE_LLM,
    Method.VLA_IAP: PruningPosition.PRE_LLM,
    Method.VLA_ADP: PruningPosition.PRE_LLM,
    # SpecPrune-VLA requires real early-layer attention plus progressive
    # in-backbone deletion.  It is deliberately fail-closed until the unrolled
    # Gemma implementation passes numerical equivalence; a pre-LLM proxy must
    # never be reported as the paper method.
    Method.SPECPRUNE_VLA: PruningPosition.PRE_LLM,
    Method.VLA_PRUNER_PRELLM: PruningPosition.PRE_LLM,
    Method.VLA_PRUNER_LAYER: PruningPosition.LAYER,
    Method.FASTV_PRELLM: PruningPosition.PRE_LLM,
    Method.FASTV_LAYER: PruningPosition.LAYER,
    Method.VLA_CACHE_PRELLM: PruningPosition.PRE_LLM,
    Method.VLA_CACHE_KV: PruningPosition.KV_CACHE,
}


@dataclass(frozen=True)
class Pi05Paths:
    root: Path = Path("..")
    openpi_root: Path = Path("pi")
    source_openpi_root: Path = Path("pi")
    python: Path = Path("python")
    output_root: Path = Path("../outputs/pi05_pruning")
    default_checkpoint: str = "gs://openpi-assets/checkpoints/pi05_libero"
    local_assets: Path = Path("assets/pi05_libero")
    local_base_params: Path = Path("checkpoints/pi05_base/params")


@dataclass(frozen=True)
class LabelConfig:
    label_version: str
    output_dir: Path
    suites: tuple[str, ...] = SUITES
    max_samples_per_suite: int | None = None
    subset_fraction: float | None = None
    seed: int = 7
    overwrite: bool = False


@dataclass(frozen=True)
class SelectorConfig:
    method: Method
    prune_rate: float
    position: PruningPosition | None = None
    gate_checkpoint: Path | None = None
    risk_checkpoint: Path | None = None
    seed: int = 7
    view_min_budget_share: float = 0.40
    view_max_budget_share: float = 0.60
    semantic_anchor_ratio: float = 0.05
    candidate_ratio: float = 1.5
    lambda_redundancy: float = 0.04
    enable_guard: bool = False
    enable_risk: bool = False
    allow_proxy_for_unimplemented: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def resolved_position(self) -> PruningPosition:
        return self.position or METHOD_POSITION[self.method]

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        out["method"] = self.method.value
        out["position"] = self.resolved_position().value
        out["gate_checkpoint"] = str(self.gate_checkpoint) if self.gate_checkpoint else None
        out["risk_checkpoint"] = str(self.risk_checkpoint) if self.risk_checkpoint else None
        return out


@dataclass
class TokenSpans:
    image_spans: dict[str, tuple[int, int]]
    language_span: tuple[int, int] | None
    prefix_len: int

    @property
    def visual_indices(self) -> list[int]:
        idx: list[int] = []
        for start, end in self.image_spans.values():
            idx.extend(range(start, end))
        return idx

    def view_ids(self) -> list[int]:
        ids: list[int] = []
        for view_id, (_, (start, end)) in enumerate(self.image_spans.items()):
            ids.extend([view_id] * (end - start))
        return ids
