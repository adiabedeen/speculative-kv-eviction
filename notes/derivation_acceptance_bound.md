# Speculative Acceptance Bound Under Compressed KV Caches

Let $p(\cdot \mid x_{<t}, \mathcal{C})$ denote the target model next-token distribution under full KV cache $\mathcal{C}$ and $\tilde{p}(\cdot \mid x_{<t}, \tilde{\mathcal{C}})$ denote the distribution under evicted cache $\tilde{\mathcal{C}}$. For a draft distribution $q(\cdot \mid x_{<t})$, the single-step speculative acceptance probability is:
$$\alpha(p, q) = 1 - \mathrm{TV}(p, q) = \sum_{v \in \mathcal{V}} \min\big(p(v), q(v)\big)$$

By the triangle inequality on total variation distance, cache eviction induces an acceptance degradation bounded by:
$$|\alpha(p, q) - \alpha(\tilde{p}, q)| \le \mathrm{TV}(p, \tilde{p}) \le \sqrt{\frac{1}{2} D_{\mathrm{KL}}(p \,\|\, \tilde{p})}$$

Allocating layer-wise retention budgets $B_\ell$ proportional to normalized attention entropy $H_\ell / \sum_j H_j$ minimizes worst-case layer attention mass loss $\Delta A_\ell$, tightening the upper bound on $D_{\mathrm{KL}}(p \,\|\, \tilde{p})$.
