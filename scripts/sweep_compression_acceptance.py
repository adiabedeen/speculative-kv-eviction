from __future__ import annotations
import numpy as np
from kv_codesign.attention_entropy import allocate_layer_budgets, compute_layer_entropy
from kv_codesign.eviction_policy import SpeculativeKVManager


def main() -> None:
    rng = np.random.default_rng(19)
    n_layers, n_heads, seq_len = 16, 8, 2048

    # Simulate heterogeneous layer sparsity (early/late layers denser, middle layers sharper)
    attn = rng.dirichlet(np.full(seq_len, 0.15), size=(n_layers, n_heads, 32))
    entropies = compute_layer_entropy(attn)

    target_scores = np.mean(attn, axis=(1, 2))
    draft_scores = np.clip(target_scores + rng.normal(0.0, 0.002, size=target_scores.shape), 0.0, None)

    manager = SpeculativeKVManager(sink_tokens=4, kl_alignment_weight=0.35)
    print("ratio,uniform_drop,entropy_aware_drop")
    for ratio in [0.25, 0.40, 0.50, 0.65, 0.80]:
        total_budget = int(n_layers * seq_len * ratio)
        unif_budgets = np.full(n_layers, total_budget // n_layers, dtype=int)
        ent_budgets = allocate_layer_budgets(entropies, total_budget, min_tokens_per_layer=32)

        unif_drops = [
            manager.select_retained_keys(target_scores[l], draft_scores[l], int(unif_budgets[l])).estimated_acceptance_drop
            for l in range(n_layers)
        ]
        ent_drops = [
            manager.select_retained_keys(target_scores[l], draft_scores[l], int(ent_budgets[l])).estimated_acceptance_drop
            for l in range(n_layers)
        ]
        print(f"{ratio:.2f},{np.mean(unif_drops):.4f},{np.mean(ent_drops):.4f}")


if __name__ == "__main__":
    main()
