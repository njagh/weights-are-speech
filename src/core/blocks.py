import torch.nn as nn
from src.core.attention import GroupedQueryAttention
from src.core.norm import RMSNorm
from src.core.ff import FeedForward
from typing import Optional, Tuple
import torch

# Transformer Block (Pre-Norm variant with residual connections)
#
# Each block applies two sub-layers in sequence, both wrapped with:
#   1. a pre-normalization (RMSNorm applied to the input before the sub-layer)
#   2. a residual (skip) connection (adds the block's input to its output)
#
# For an input x ∈ ℝ^{b × n × d} the full block computes:
#
#   x  ←  x + Attention( RMSNorm(x) )      [attention sub-layer]
#   x  ←  x + FFN( RMSNorm(x) )            [feed-forward sub-layer]
#
# Pre-norm (normalize before the sub-layer) is used instead of post-norm
# because it keeps the residual stream unscaled, which improves gradient
# flow and training stability at depth.
#
# Notation:
#   b — batch size
#   n — sequence length
#   d — embedding dimension  (cfg["emb_dim"])

class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        # Grouped Query Attention sub-layer:
        # maps x ∈ ℝ^{b × n × d} → ℝ^{b × n × d}
        # (see attention.py for the full mathematical description)
        self.att = GroupedQueryAttention(
            d_in=cfg["emb_dim"],
            num_heads=cfg["n_heads"],
            head_dim=cfg["head_dim"],
            num_kv_groups=cfg["n_kv_groups"],
            qk_norm=cfg["qk_norm"],
            dtype=cfg["dtype"]
        )

        # SwiGLU Feed-Forward sub-layer:
        # maps x ∈ ℝ^{b × n × d} → ℝ^{b × n × d}
        # (see ff.py for the full mathematical description)
        self.ff = FeedForward(cfg)

        # norm1: RMSNorm applied to x before the attention sub-layer.
        # Normalises each token embedding vector independently: x̂ = γ ⊙ (x / RMS(x))
        self.norm1 = RMSNorm(cfg["emb_dim"], eps=1e-6)

        # norm2: RMSNorm applied to x before the feed-forward sub-layer.
        # Separate learnable scale γ from norm1; same formula.
        self.norm2 = RMSNorm(cfg["emb_dim"], eps=1e-6)

    def forward(self, x, mask, cos, sin, start_pos=0, cache=None):
        # x:        (b, n, d)  — token embeddings entering this block
        # mask:     causal attention mask (see attention.py)
        # cos, sin: (T, dₕ)   — precomputed RoPE rotation tables
        # start_pos: int       — KV-cache position offset for autoregressive inference
        # cache:    (K_prev, V_prev) | None  — cached key/value tensors from prior steps
        #            This is the cache for THIS specific layer (not the full cache)

        # --- Attention sub-layer with residual connection ---

        # shortcut: (b, n, d) — save the un-normalised input to form the residual
        shortcut = x

        # Pre-norm: x̂ = RMSNorm(x) ∈ ℝ^{b × n × d}
        x = self.norm1(x)

        # Attention: x = Attention(x̂) ∈ ℝ^{b × n × d}
        # next_cache stores updated (K, V) tensors for the next decoding step
        x, next_cache = self.att(
            x, mask, cos, sin, start_pos=start_pos, cache=cache
        )

        # Residual addition: x ← Attention(RMSNorm(shortcut)) + shortcut
        # Keeps the original information flow intact; prevents vanishing gradients.
        x = x + shortcut

        # --- Feed-forward sub-layer with residual connection ---

        # shortcut: (b, n, d) — save the post-attention embedding as the next residual
        shortcut = x

        # Pre-norm: x̂ = RMSNorm(x) ∈ ℝ^{b × n × d}
        x = self.norm2(x)

        # FFN: x = SwiGLU-FFN(x̂) ∈ ℝ^{b × n × d}
        x = self.ff(x)

        # Residual addition: x ← FFN(RMSNorm(shortcut)) + shortcut
        x = x + shortcut

        # x:         (b, n, d)  — output embeddings for the next block
        # next_cache: (K, V)    — updated KV cache to be passed to the next decoding step
        return x, next_cache
