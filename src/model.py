import torch.nn as nn
import torch
import src.core.attention
import src.core.blocks
import src.core.ff
import src.core.norm
from src.core.rope import compute_rope_params
from src.core.blocks import TransformerBlock
from src.core.norm import RMSNorm
from src.cache.preallocated import PreAllocatedKVCache

# Qwen3Model — full decoder-only Transformer
#
# The model maps a sequence of token indices to a distribution over the
# next token at each position.  The full computation is:
#
#   E  = Embedding(idx)                        ∈ ℝ^{b × n × d}
#   x  = TransformerBlock_L( ... TransformerBlock_1(E) ... )
#   x  = RMSNorm(x)                            ∈ ℝ^{b × n × d}
#   logits = x · Wᵤₙₑₘᵦ^T                     ∈ ℝ^{b × n × V}
#
# where:
#   b — batch size
#   n — sequence length (number of input tokens)
#   d — embedding dimension  (cfg["emb_dim"])
#   L — number of transformer blocks (cfg["n_layers"])
#   V — vocabulary size (cfg["vocab_size"])
#
# logits[b, i, :] is the unnormalised log-probability vector over the
# vocabulary for the token at position i+1 in sequence b.

class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        # tok_emb: embedding matrix E ∈ ℝ^{V × d}
        # Maps each integer token id ∈ {0, …, V−1} to a learned vector in ℝ^d.
        # Lookup: tok_emb(idx) selects rows of E → output ∈ ℝ^{b × n × d}
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"],
                                    dtype=cfg["dtype"])

        # trf_blocks: ordered list of L independent TransformerBlock modules.
        # Each block applies:  x ← x + Attention(RMSNorm(x))
        #                      x ← x + FFN(RMSNorm(x))
        # The output of block ℓ is the input to block ℓ+1 (residual stream).
        self.trf_blocks = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )

        # final_norm: RMSNorm applied once to the residual stream after all blocks.
        # Stabilises the magnitude of x before the linear output projection.
        self.final_norm = RMSNorm(cfg["emb_dim"])

        # out_head: unembedding matrix Wᵤₙₑₘᵦ ∈ ℝ^{V × d} (stored transposed by nn.Linear).
        # Projects each normalised token embedding back to vocabulary logits:
        #   logits = x · Wᵤₙₑₘᵦ^T  ∈ ℝ^{b × n × V}
        # No bias; weight tying with tok_emb is sometimes applied but not here.
        self.out_head = nn.Linear(
            cfg["emb_dim"], cfg["vocab_size"],
            bias=False, dtype=cfg["dtype"]
        )

        # Precompute RoPE rotation tables once and register as non-persistent buffers
        # so they move with the model across devices but are not saved in checkpoints.
        # cos, sin ∈ ℝ^{T × dₕ}  where T = context_length, dₕ = head_dim.
        # Each block's attention module slices the relevant rows at forward time.
        if cfg["head_dim"] is None:
            head_dim = cfg["emb_dim"] // cfg["n_heads"]
        else:
            head_dim = cfg["head_dim"]
        print("head_dim:", cfg["head_dim"])
        print("rope_base:", cfg["rope_base"])
        print("context_length:", cfg["context_length"])
        cos, sin = compute_rope_params(
            head_dim=cfg["head_dim"],
            theta_base=cfg["rope_base"],
            context_length=cfg["context_length"],
            dtype = cfg["dtype"]
        )
        # self.cos, self.sin: (T, dₕ) — RoPE cosine/sine tables, device-tracked buffers
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        self.cfg = cfg

        # current_pos: int — absolute position counter for the KV cache.
        # During autoregressive decoding it tracks how many tokens have been
        # processed so far, so each new token is assigned the correct RoPE angle.
        self.current_pos = 0

    def forward(self, in_idx, cache=None):
        # in_idx: (b, n)  — integer token indices ∈ {0, …, V−1}
        # cache:  dict[int → (K, V)] | None
        #         Maps block index → cached (K, V) tensors from prior decoding steps.
        #         None during training / prefill without incremental decoding.

        # tok_embeds: (b, n, d)  — dense embedding for each input token
        tok_embeds = self.tok_emb(in_idx)
        x = tok_embeds   # x will carry the residual stream through all blocks

        num_tokens = x.shape[1]

        # Build the causal attention mask M ∈ {0,1}^{n × n_ctx} (True = masked out).
        # M[i, j] = True means position i cannot attend to position j.
        # Upper-triangular structure enforces causality: token i sees only tokens ≤ i.
        if cache is not None:
            # Cached (autoregressive) decoding:
            # pos_start — index of the first new token in the full context
            # pos_end   — index one past the last new token
            # The mask covers the full context window [0, pos_end) on the key axis
            # but only the new token rows [pos_start, pos_end) on the query axis,
            # because past tokens are already captured in the KV cache.
            pos_start = self.current_pos
            pos_end   = pos_start + num_tokens

            # Handle edge case: if pos_start >= pos_end, we have no new tokens
            if pos_start >= pos_end:
                # Create an empty mask for zero new tokens
                mask = torch.empty(
                    (0, pos_end), device=x.device, dtype=torch.bool
                )
            else:
                # Full upper-triangular matrix of size (pos_end × pos_end), then slice
                # to shape (num_tokens, pos_end) to keep only the new query rows.
                mask = torch.triu(
                    torch.ones(
                        pos_end, pos_end, device=x.device, dtype=torch.bool
                    ),
                    diagonal=1
                )[pos_start:pos_end, :pos_end]
            
            # Update current_pos AFTER calculating the mask
            self.current_pos = pos_end
        else:
            # Prefill (no cache): all n tokens are new queries attending over n keys.
            # mask: (n, n)  — standard causal mask for full-sequence processing.
            pos_start = 0
            if num_tokens > 0:
                mask = torch.triu(
                    torch.ones(num_tokens, num_tokens, device=x.device,
                               dtype=torch.bool),
                    diagonal=1
                )
            else:
                mask = torch.empty((0, 0), device=x.device, dtype=torch.bool)
            # Do NOT update current_pos when cache is None.
            # current_pos is only for tracking incremental decoding with a cache.

        # Add batch and head broadcast dimensions:
        # mask: (1, 1, n_query, n_key)
        # Broadcasts across (b, H, n_query, n_key) attention score tensors in each block.
        mask = mask[None, None, :, :]

        # Pass the residual stream x through each TransformerBlock in sequence.
        # Each block reads/writes its own slice of the KV cache (keyed by block index i).
        
        # Determine cache type to handle interface differences
        is_preallocated = isinstance(cache, PreAllocatedKVCache) if cache is not None else False

        for i, block in enumerate(self.trf_blocks):
            # If cache is provided, retrieve the cached K/V for this layer.
            blk_cache = None
            if cache is not None:
                if is_preallocated:
                    # Stateless cache requires explicit start_pos
                    blk_cache = cache.get(i, pos_start)
                else:
                    # Dynamic cache uses old interface
                    try:
                        blk_cache = cache.get(i)
                    except ValueError:
                        blk_cache = None
            
            x, new_blk_cache = block(x, mask, self.cos, self.sin,
                                     start_pos=pos_start,
                                     cache=blk_cache)
            
            if cache is not None:
                if is_preallocated:
                    # Stateless cache: extract new tokens and write with explicit start_pos
                    k, v = new_blk_cache
                    # new_blk_cache contains the FULL concatenated tensor (past + new)
                    # We need to extract only the NEW tokens (from pos_start onwards)
                    new_k = k[:, :, pos_start:, :]
                    new_v = v[:, :, pos_start:, :]
                    cache.update(i, pos_start, new_k, new_v)
                else:
                    # Dynamic cache: update with full (k, v) tuple
                    cache.update(i, new_blk_cache)

        # Final layer normalisation of the residual stream before projection.
        # x: (b, n, d)
        x = self.final_norm(x)

        # Unembedding: project each position's d-dimensional vector to V logits.
        # logits: (b, n, V)  — unnormalised log-probabilities over the vocabulary.
        # Cast to model dtype in case intermediate computation promoted precision.
        logits = self.out_head(x.to(self.cfg["dtype"]))
        return logits

    def reset_decode_state(self):
        # Reset the position counter so the next forward pass starts from position 0.
        # Must be called between independent generation sequences when reusing the model.
        self.current_pos = 0
