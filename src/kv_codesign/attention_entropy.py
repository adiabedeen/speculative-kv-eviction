from __future__ import annotations
import numpy as np


def compute_layer_entropy(attention_weights: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Computes mean normalized Shannon entropy per layer from shape (L, H, T_q, T_k)."""
    probs = np.clip(attention_weights, eps, 1.0)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    token_entropy = -np.sum(probs * np.log(probs), axis=-1)
    max_entropy = np.log(max(2, attention_weights.shape[-1]))
    return np.mean(token_entropy / max_entropy, axis=(1, 2))


def allocate_layer_budgets(
    layer_entropies: np.ndarray,
    total_budget_tokens: int,
    min_tokens_per_layer: int = 16,
    temperature: float = 1.0,
) -> np.ndarray:
    """Distributes a global KV token budget across layers proportional to attention entropy."""
    n_layers = len(layer_entropies)
    if total_budget_tokens < n_layers * min_tokens_per_layer:
        raise ValueError("total_budget_tokens is smaller than n_layers * min_tokens_per_layer")

    logits = layer_entropies / max(1e-6, temperature)
    weights = np.exp(logits - np.max(logits))
    weights /= np.sum(weights)

    remaining = total_budget_tokens - n_layers * min_tokens_per_layer
    extra = np.floor(weights * remaining).astype(int)
    budgets = np.full(n_layers, min_tokens_per_layer, dtype=int) + extra

    deficit = total_budget_tokens - int(np.sum(budgets))
    if deficit > 0:
        top_indices = np.argsort(-weights)[:deficit]
        budgets[top_indices] += 1
    return budgets
