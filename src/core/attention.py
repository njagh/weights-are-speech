import torch.nn as nn
from src.core.norm import RMSNorm
from src.core.rope import compute_rope_params, apply_rope
import torch

# Grouped Query Attention (GQA)
#
# GQA is a generalisation of Multi-Head Attention (MHA) that reduces the memory
# cost of the KV cache by sharing key/value heads across groups of query heads.
#
# Notation used throughout:
#   b   — batch size
#   n   — sequence length (number of tokens being processed)
#   d   — input/output embedding dimension  (d_in)
#   H   — number of query heads             (num_heads)
#   G   — number of KV groups               (num_kv_groups);  G divides H
#   g   — group size = H / G               (group_size); each KV head is shared by g query heads
#   dₕ  — head dimension                   (head_dim);  H·dₕ = d_out
#
# The full attention computation is:
#
#   Q = x Wq  ∈ ℝ^{n × H·dₕ}   → reshape to (H, n, dₕ)
#   K = x Wk  ∈ ℝ^{n × G·dₕ}   → reshape to (G, n, dₕ),  then tile to (H, n, dₕ)
#   V = x Wv  ∈ ℝ^{n × G·dₕ}   → reshape to (G, n, dₕ),  then tile to (H, n, dₕ)
#
#   Aₕ = softmax( (Qₕ Kₕᵀ) / √dₕ )  ∈ ℝ^{n × n}    (masked for causal models)
#   out = concat_h( Aₕ Vₕ ) Wo       ∈ ℝ^{n × d}
#
# When G = H this reduces to standard MHA; when G = 1 it is Multi-Query Attention (MQA).

class GroupedQueryAttention(nn.Module):
    def __init__(self, d_in, num_heads, num_kv_groups, head_dim=None,
                 qk_norm=False, dtype=None):
        super().__init__()
        assert num_heads % num_kv_groups == 0

        # H — total number of query heads
        self.num_heads = num_heads

        # G — number of distinct KV heads (one per group)
        self.num_kv_groups = num_kv_groups

        # g = H / G — how many query heads share each single KV head
        self.group_size = num_heads // num_kv_groups

        if head_dim is None:
            assert d_in % num_heads == 0
            head_dim = d_in // num_heads

        # dₕ — dimension of each individual attention head
        self.head_dim = head_dim

        # d_out = H · dₕ — total dimension of the concatenated multi-head output
        self.d_out = num_heads * head_dim

        # Wq ∈ ℝ^{d × (H·dₕ)} — query projection; produces all H query heads at once
        self.W_query = nn.Linear(
            d_in, self.d_out, bias=False, dtype=dtype
        )

        # Wk ∈ ℝ^{d × (G·dₕ)} — key projection; produces only G key heads (one per group)
        self.W_key = nn.Linear(
            d_in, num_kv_groups * head_dim, bias=False, dtype=dtype
        )

        # Wv ∈ ℝ^{d × (G·dₕ)} — value projection; produces only G value heads
        self.W_value = nn.Linear(
            d_in, num_kv_groups * head_dim, bias=False, dtype=dtype
        )

        # Wo ∈ ℝ^{(H·dₕ) × d} — output projection; maps concatenated head outputs back to ℝ^d
        self.out_proj = nn.Linear(
            self.d_out, d_in, bias=False, dtype=dtype
        )

        # Optional per-head RMSNorm applied to Q and K before RoPE.
        # Qwen3 uses qk_norm=True; it stabilises training at large scale by
        # preventing attention logit explosion.
        if qk_norm:
            self.q_norm = RMSNorm(head_dim, eps=1e-6)  # normalises each query head vector
            self.k_norm = RMSNorm(head_dim, eps=1e-6)  # normalises each key   head vector
        else:
            self.q_norm = self.k_norm = None

    def forward(self, x, mask, cos, sin, start_pos=0, cache=None):
        # x:    (b, n, d)   — input token embeddings
        # mask: (1, 1, n, n) or (1, 1, 1, n_cached+n) — causal mask; True where attention is forbidden
        # cos, sin: (T, dₕ) — precomputed RoPE tables (from compute_rope_params)
        # start_pos: int    — position offset for KV-cache inference (0 during training)
        # cache: ((b, G, n_past, dₕ), (b, G, n_past, dₕ)) | None — cached K and V from prior steps
        b, num_tokens, _ = x.shape

        # Project input to query, key, value spaces
        # queries: (b, n, H·dₕ)  — all query heads concatenated
        # keys:    (b, n, G·dₕ)  — all key   heads concatenated (G ≤ H)
        # values:  (b, n, G·dₕ)  — all value heads concatenated
        queries = self.W_query(x)
        keys    = self.W_key(x)
        values  = self.W_value(x)

        # Reshape and transpose so the head dimension comes before the sequence dimension,
        # which is the conventional layout for batched attention:
        # queries: (b, H, n, dₕ)  — H query  heads, each a sequence of n vectors in ℝ^{dₕ}
        # keys_new:(b, G, n, dₕ)  — G key    heads
        # values_new:(b,G,n, dₕ)  — G value  heads
        queries   = queries.view(b, num_tokens, self.num_heads,
                                 self.head_dim).transpose(1, 2)
        keys_new  = keys.view(b, num_tokens, self.num_kv_groups,
                              self.head_dim).transpose(1, 2)
        values_new = values.view(b, num_tokens, self.num_kv_groups,
                                 self.head_dim).transpose(1, 2)

        # Optional QK-norm: apply RMSNorm independently to each head vector
        # before rotation so that head norms don't explode with depth.
        if self.q_norm:
            queries  = self.q_norm(queries)
        if self.k_norm:
            keys_new = self.k_norm(keys_new)

        # Apply RoPE: rotate each (query, key) head vector by its position's angle.
        # After this, the dot product Qₕ · Kₕᵀ encodes relative position information.
        # offset=start_pos shifts the angle lookup for cached (autoregressive) inference.
        # Only apply RoPE if we have tokens to process
        if num_tokens > 0:
            queries  = apply_rope(queries,  cos, sin, offset=start_pos)
            keys_new = apply_rope(keys_new, cos, sin, offset=start_pos)

        # KV-cache: prepend previously computed keys/values so the model attends
        # over the full context [0, start_pos + n) without recomputing past tokens.
        if cache is not None:
            prev_k, prev_v = cache
            # DEBUG: Check shapes
#            print(f"DEBUG: start_pos={start_pos}, num_tokens={num_tokens}")
#            print(f"DEBUG: prev_k.shape={prev_k.shape}, keys_new.shape={keys_new.shape}")
            # keys:   (b, G, n_past + n, dₕ)  — full key   sequence including history
            # values: (b, G, n_past + n, dₕ)  — full value sequence including history
            keys   = torch.cat([prev_k, keys_new],   dim=2)
            values = torch.cat([prev_v, values_new], dim=2)
            
            # DEBUG: Check concatenated shape
#            print(f"DEBUG: keys.shape after cat={keys.shape}")
            
            # DEBUG: Check mask shape
#            if mask is not None:
#                print(f"DEBUG: mask.shape={mask.shape}")
            
            # For the cache update, we pass the FULL concatenated tensors
            # The cache will store them (and may concatenate further if needed)
            next_cache = (keys, values)
        else:
            # No cache: reset start_pos to 0 for RoPE
            # keys, values are already set to keys_new, values_new above
            keys, values = keys_new, values_new
            next_cache = (keys, values)

        # Expand K and V from G heads to H heads by repeating each KV head g = H/G times.
        # keys:   (b, H, n_ctx, dₕ)  — each of the G key   heads is copied g times
        # values: (b, H, n_ctx, dₕ)  — each of the G value heads is copied g times
        # After expansion the layout matches queries so standard batched matmuls apply.
        # Note: We expand AFTER caching so the cache stores the G-head version
        keys_expanded   = keys.repeat_interleave(self.group_size, dim=1)
        values_expanded = values.repeat_interleave(self.group_size, dim=1)

        # Scaled dot-product attention logits:
        # attn_scores[b, h, i, j] = Qₕ[i] · Kₕ[j]  ∈ ℝ^{b × H × n × n_ctx}
        attn_scores = queries @ keys_expanded.transpose(2, 3)

        # DEBUG: Print attn_scores shape for specific steps if debug_steps is set
        # We check if we are in a debug context by looking for a specific environment variable or just always print for now
        # For now, let's just print if the sequence length is small enough to not spam too much
        # Or we can check if the user passed a debug flag. Since we can't easily pass flags here,
        # let's just print for the first few steps of any sequence.
        # We'll use a simple heuristic: if num_tokens <= 3 or total_keys <= 10, print.
        # But the user wants specific steps. Let's assume we are in a debug run if the sequence is short.
        # Actually, the user wants to see this in the demo script. The demo script can set an env var.
        # Let's check for an env var.
        import os
        if os.environ.get("DEBUG_ATTN_SHAPES", "0") == "1":
            total_keys = attn_scores.shape[-1]
            num_query_tokens = attn_scores.shape[-2]
            # Print for first 3 steps and every 10th step
            # We can't easily know the global step count here without passing it.
            # Let's just print if the total_keys is small or a multiple of 10
            if total_keys <= 3 or total_keys % 10 == 0:
                print(f"[DEBUG Attn] attn_scores.shape={attn_scores.shape} (num_query={num_query_tokens}, total_keys={total_keys})")

        # Causal mask: set forbidden positions to −∞ so softmax assigns them weight 0.
        # mask is True where position j should be invisible to position i (future tokens).
        # mask=None means no masking (e.g. encoder-style or test contexts without a mask).
        attn_scores = attn_scores / (self.head_dim ** 0.5)
        if mask is not None and mask.numel() > 0:
            # Ensure mask has the right shape for broadcasting
            # attn_scores: (b, H, n_query, n_key)
            # mask: (1, 1, n_query, n_key) or (1, 1, 1, n_key) for cached decoding
            if mask.dim() == 4:
                # Expand mask to match batch and head dimensions if needed
                if mask.shape[0] == 1 and attn_scores.shape[0] > 1:
                    mask = mask.expand(attn_scores.shape[0], -1, -1, -1)
                if mask.shape[1] == 1 and attn_scores.shape[1] > 1:
                    mask = mask.expand(-1, attn_scores.shape[1], -1, -1)
            attn_scores = attn_scores.masked_fill(mask, float("-inf"))

        # Attention weights: softmax over the key dimension, scaled by 1/√dₕ to
        # keep the dot-product variance independent of head dimension.
        # attn_weights[b, h, i, :] ∈ Δ^{n_ctx}  (probability simplex over keys)
        attn_weights = torch.softmax(attn_scores.float(), dim=-1).to(attn_scores.dtype)
#        attn_weights = torch.softmax(
#            attn_scores / self.head_dim**0.5, dim=-1)

        # Weighted sum over value vectors:
        # context[b, h, i, :] = Σⱼ attn_weights[b,h,i,j] · Vₕ[j]
        # context: (b, H, n, dₕ)
        context = attn_weights @ values_expanded

        # Merge all heads back into a single embedding vector:
        # transpose: (b, H, n, dₕ) → (b, n, H, dₕ)
        # contiguous + view: (b, n, H·dₕ) = (b, n, d_out)
        context = context.transpose(1, 2).contiguous().view(b, num_tokens, self.d_out)

        # Output projection: Wo ∈ ℝ^{d_in × d_out}
        # maps the concatenated head outputs back to the residual-stream dimension d_in
        # output: (b, n, d_in)
        output = self.out_proj(context)

        return output, next_cache


# Production-ready KV Cache implementation for autoregressive decoding
class KVCache:
    """
    A simple KV Cache implementation that stores K and V tensors in a list.
    This class is used by the Model for caching key/value states during autoregressive decoding.
    
    It supports:
    - get(layer_idx): Retrieve cached (k, v) for a layer
    - update(layer_idx, value): Update cache for a layer (stores the full (k, v) tuple)
    - get_all(): Return the full internal cache list (for testing/debugging)
    - reset(): Clear all cached tensors
    """
    def __init__(self, n_layers):
        self.cache = [None] * n_layers

    def get(self, layer_idx):
        try:
            return self.cache[layer_idx]
        except IndexError:
            return None

    def update(self, layer_idx, value):
        self.cache[layer_idx] = value

    def get_all(self):
        return self.cache

    def reset(self):
        for i in range(len(self.cache)):
            self.cache[i] = None

    def __getitem__(self, idx):
        return self.cache[idx]

    def __setitem__(self, idx, value):
        self.cache[idx] = value
