from .attention_entropy import compute_layer_entropy, allocate_layer_budgets
from .eviction_policy import SpeculativeKVManager, EvictionStats

__all__ = ["compute_layer_entropy", "allocate_layer_budgets", "SpeculativeKVManager", "EvictionStats"]
