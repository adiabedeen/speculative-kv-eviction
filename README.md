# speculative-kv-eviction

Layer-wise KV-cache eviction co-designed for speculative decoding. Standard heavy-hitter eviction policies allocate identical cache budgets across transformer layers and optimize solely for target-model attention mass, degrading speculative draft acceptance rates at high compression ratios.

## Method Overview
1. **Entropy-Proportional Layer Budgeting (`attention_entropy.py`):** Measures normalized Shannon entropy per layer and distributes global KV token budgets to high-entropy layers.
2. **Draft-Target Alignment Eviction (`eviction_policy.py`):** Preserves initial attention sinks while scoring candidate keys using a convex combination of target heavy-hitter mass and draft attention overlap.
3. **Acceptance Bound Analysis (`notes/derivation_acceptance_bound.md`):** Bounds speculative acceptance degradation via total-variation distance between full-cache and compressed-cache target distributions.

## Reproduction
```bash
pip install -e ".[dev]"
pytest -v
python scripts/sweep_compression_acceptance.py
```
