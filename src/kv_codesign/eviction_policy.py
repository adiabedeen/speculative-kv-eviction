from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class EvictionStats:
    retained_indices: np.ndarray
    retained_attention_mass: float
    estimated_acceptance_drop: float


class SpeculativeKVManager:
    """Heavy-hitter + attention-sink KV eviction penalized by draft-target alignment."""

    def __init__(self, sink_tokens: int = 4, kl_alignment_weight: float = 0.35) -> None:
        self.sink_tokens = sink_tokens
        self.kl_alignment_weight = kl_alignment_weight

    def select_retained_keys(
        self,
        target_cum_attention: np.ndarray,
        draft_cum_attention: np.ndarray,
        budget: int,
    ) -> EvictionStats:
        seq_len = len(target_cum_attention)
        if budget >= seq_len:
            return EvictionStats(
                retained_indices=np.arange(seq_len, dtype=int),
                retained_attention_mass=1.0,
                estimated_acceptance_drop=0.0,
            )

        sink_count = min(self.sink_tokens, budget)
        sink_idx = np.arange(sink_count, dtype=int)

        if budget == sink_count:
            retained = sink_idx
        else:
            # Hybrid utility: target heavy-hitter score + draft-target agreement
            hybrid_score = (
                (1.0 - self.kl_alignment_weight) * target_cum_attention
                + self.kl_alignment_weight * draft_cum_attention
            )
            candidate_idx = np.arange(sink_count, seq_len, dtype=int)
            k_heavy = budget - sink_count
            top_rel = np.argpartition(-hybrid_score[candidate_idx], k_heavy - 1)[:k_heavy]
            heavy_idx = np.sort(candidate_idx[top_rel])
            retained = np.concatenate([sink_idx, heavy_idx])

        total_mass = float(np.sum(target_cum_attention)) + 1e-12
        retained_mass = float(np.sum(target_cum_attention[retained])) / total_mass
        evicted_mass = max(0.0, 1.0 - retained_mass)
        est_drop = float(min(1.0, np.sqrt(0.5 * evicted_mass)))

        return EvictionStats(
            retained_indices=retained,
            retained_attention_mass=retained_mass,
            estimated_acceptance_drop=est_drop,
        )
