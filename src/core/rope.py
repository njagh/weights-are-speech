import torch

# Rotary Position Embedding (RoPE)
#
# RoPE encodes token position by rotating query/key vectors in 2D subspaces.
# For a head vector x ∈ ℝ^d (d = head_dim, must be even), the vector is split
# into d/2 consecutive pairs (x_{2i}, x_{2i+1}) and each pair is rotated by
# angle m·θᵢ, where m is the token position and θᵢ is a frequency:
#
#   θᵢ = 1 / θ_base^(2i / d),   i = 0, 1, ..., d/2 - 1
#
# The rotation of pair i at position m is:
#
#   [ x_{2i}   ]   [ cos(m·θᵢ)  -sin(m·θᵢ) ] [ x_{2i}   ]
#   [ x_{2i+1} ] = [ sin(m·θᵢ)   cos(m·θᵢ) ] [ x_{2i+1} ]
#
# Crucially, RoPE makes the dot product q·k depend only on the *relative*
# position (m - n) between query position m and key position n, not on
# absolute positions, giving the model translation-equivariant attention.
#
# Implementation trick: instead of building explicit 2×2 rotation matrices,
# the rotation is applied via element-wise ops using the "rotate-half" identity:
#
#   RoPE(x) = x ⊙ cos + rotate_half(x) ⊙ sin
#
# where rotate_half(x) = [-x₂ ; x₁]  (swap halves, negate the first).
# This is equivalent to the per-pair 2D rotation above.
# RoPE does not operate across tokens, it operates within each token vector

def compute_rope_params(
    head_dim,                    # d: dimensionality of each attention head
    theta_base=10_000,           # θ_base: base for the geometric frequency schedule
    context_length=4096,         # T: maximum sequence length to precompute
    dtype=torch.float32,
):
    assert head_dim % 2 == 0, "Embedding dim must be even"

    # inv_freq ∈ ℝ^{d/2}
    # inv_freq[i] = θᵢ = 1 / θ_base^(2i / d)
    # These are the per-pair angular frequencies; lower indices → higher frequency.
    #inv_freq = 1.0 / (
    #    theta_base
    #    ** (
    #        torch.arange(0, head_dim, 2, dtype=dtype)[: head_dim // 2]
    #        .float()
    #        / head_dim
    #    )
    #)

    inv_freq = 1.0 / (
        theta_base ** (
            torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
        )
    )

    
    # positions ∈ ℝ^T  — integer token positions m = 0, 1, ..., T-1
    positions = torch.arange(context_length, dtype=torch.float32)

    # angles ∈ ℝ^{T × d/2}
    # angles[m, i] = m · θᵢ  — the rotation angle for position m, pair i
    angles = positions[:, None] * inv_freq[None, :]

    # Duplicate along the last dimension to cover both halves of the head vector.
    # angles ∈ ℝ^{T × d}  so that cos/sin broadcast directly against x ∈ ℝ^{..., d}
    angles = torch.cat([angles, angles], dim=1)

    
    # cos ∈ ℝ^{T × d},  cos[m, i] = cos(m · θᵢ)
    cos = torch.cos(angles).to(dtype)

    # sin ∈ ℝ^{T × d},  sin[m, i] = sin(m · θᵢ)
    sin = torch.sin(angles).to(dtype)

    return cos, sin


def apply_rope(x, cos, sin, offset=0):
    # x: (batch, num_heads, seq_len, d)  — query or key tensor to be rotated
    batch_size, num_heads, seq_len, head_dim = x.shape
    assert head_dim % 2 == 0, "Head dimension must be even"

    # Split x into its two halves along the head dimension:
    # x₁ ∈ ℝ^{..., d/2}  — first  half of each head vector
    # x₂ ∈ ℝ^{..., d/2}  — second half of each head vector
    x1 = x[..., : head_dim // 2]
    x2 = x[..., head_dim // 2:]

    # Slice the precomputed tables to the current sequence window [offset, offset+seq_len)
    # and broadcast over the batch and head dimensions.
    # cos, sin: (1, 1, seq_len, d)  — ready to broadcast against x
    cos = cos[offset:offset + seq_len, :].unsqueeze(0).unsqueeze(0)
    sin = sin[offset:offset + seq_len, :].unsqueeze(0).unsqueeze(0)

    #x_even = x[...,::2]
    #x_odd  = x[..., 1::2]

    #x_rot_even = x_even * cos[..., ::2] - x_odd * sin[..., ::2]
    #x_rot_odd = x_odd * cos[..., ::2] + x_even * sin[..., ::2]

    #x_out = torch.empty_like(x)
    #x_out[...,::2] = x_rot_even
    #x_out[...,1::2] = x_rot_odd

    #return x_out

    
    # rotate_half(x) = [-x₂ ; x₁] ∈ ℝ^{..., d}
    # Concatenating -x₂ then x₁ implements the 90° rotation component of RoPE:
    # each pair (x₁ᵢ, x₂ᵢ) maps to (-x₂ᵢ, x₁ᵢ), which is a 90° CCW rotation.
    rotated = torch.cat((-x2, x1), dim=-1)

    # RoPE(x) = x ⊙ cos + rotate_half(x) ⊙ sin
    # This is the fused form of the per-pair 2D rotation:
    #   x_{2i}'   = x_{2i}  · cos(m·θᵢ) − x_{2i+1} · sin(m·θᵢ)
    #   x_{2i+1}' = x_{2i+1}· cos(m·θᵢ) + x_{2i}   · sin(m·θᵢ)
    x_rotated = (x * cos) + (rotated * sin)

    # Restore the original dtype (computation may have promoted to float32)
    return x_rotated.to(dtype=x.dtype)

