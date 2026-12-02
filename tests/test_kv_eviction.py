import numpy as np
from kv_codesign import SpeculativeKVManager, allocate_layer_budgets


def test_budget_allocation_sums_exactly() -> None:
    entropies = np.array([0.2, 0.8, 0.5, 0.9])
    budgets = allocate_layer_budgets(entropies, total_budget_tokens=400, min_tokens_per_layer=20)
    assert int(np.sum(budgets)) == 400
    assert budgets[3] > budgets[0]


def test_sink_tokens_always_preserved() -> None:
    mgr = SpeculativeKVManager(sink_tokens=4, kl_alignment_weight=0.3)
    target = np.linspace(0.001, 0.1, 64)
    draft = target.copy()
    stats = mgr.select_retained_keys(target, draft, budget=10)
    assert list(stats.retained_indices[:4]) == [0, 1, 2, 3]
    assert len(stats.retained_indices) == 10
