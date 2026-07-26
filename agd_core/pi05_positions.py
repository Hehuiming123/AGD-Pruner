"""PI0.5/OpenPI token gathering helpers.

AGD-Pruner physically gathers retained visual prefix tokens for speedup, while
preserving their original prefix position ids.  Action/suffix tokens use the
full unpruned prefix offset, rather than being appended after the shortened
prefix.  This avoids RoPE position drift after pruning.
"""

from __future__ import annotations

import torch


def gather_prefix_with_original_positions(
    prefix_embeddings: torch.Tensor,
    prefix_mask: torch.Tensor,
    prefix_position_ids: torch.Tensor,
    keep_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather prefix tokens and keep their original position ids."""

    keep_indices = keep_indices.long()
    return (
        prefix_embeddings.index_select(1, keep_indices),
        prefix_mask.index_select(1, keep_indices),
        prefix_position_ids.index_select(1, keep_indices),
    )


def suffix_position_ids_from_full_prefix(
    full_prefix_mask: torch.Tensor,
    suffix_mask: torch.Tensor,
) -> torch.Tensor:
    """Create suffix position ids using the unpruned prefix length."""

    full_offsets = full_prefix_mask.long().sum(dim=1, keepdim=True)
    suffix_increments = torch.cumsum(suffix_mask.long(), dim=1) - 1
    return full_offsets + suffix_increments
