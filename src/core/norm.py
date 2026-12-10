import torch
import torch.nn as nn

# RMSNorm (Root Mean Square Layer Normalization)
#
# Given an input vector x ∈ ℝ^d, RMSNorm computes:
#
#   RMSNorm(x) = γ ⊙ (x / RMS(x)) + β
#
# where:
#   RMS(x) = sqrt( (1/d) Σᵢ xᵢ² )   — root mean square of x
#   γ ∈ ℝ^d                            — learnable per-dimension scale (gain)
#   β ∈ ℝ^d                            — learnable per-dimension shift (bias, optional)
#   ⊙                                  — element-wise (Hadamard) product
#
# Unlike LayerNorm, RMSNorm does not subtract the mean before normalizing,
# which saves computation and is empirically sufficient for modern LLMs.

class RMSNorm(nn.Module):

    def __init__(
        self,
        emb_dim,      # d: dimensionality of the vectors being normalized
        eps=1e-6,     # ε: small constant added inside the square root for numerical stability
        bias=False,   # whether to include a learnable shift β
        qwen3_compatible=True,  # cast to float32 before normalizing (matches Qwen3 reference impl)
    ):
        super().__init__()
        self.eps = eps
        self.qwen3_compatible = qwen3_compatible

        # γ ∈ ℝ^d — per-dimension scale; initialized to the identity (all ones)
        self.scale = nn.Parameter(torch.ones(emb_dim))

        # β ∈ ℝ^d — per-dimension shift; initialized to zero; None when bias=False
        self.shift = (
            nn.Parameter(torch.zeros(emb_dim)) if bias
            else None
        )

    def forward(self, x):
        # x: (..., d)  — arbitrary batch/sequence prefix, embedding in the last dimension
        input_dtype = x.dtype

        # Qwen3 normalizes in float32 regardless of the model's working dtype,
        # then casts back; this avoids precision loss in the rsqrt for fp16/bf16.
        if self.qwen3_compatible:
            x = x.to(torch.float32)

        # variance: (..., 1)  — computes RMS²(x) = (1/d) Σᵢ xᵢ² along the embedding dim
        variance = x.pow(2).mean(dim=-1, keepdim=True)

        # norm_x = x / RMS(x) = x * (RMS²(x) + ε)^{-1/2}   — the normalized vector x̂
        norm_x = x * torch.rsqrt(variance + self.eps)

        # element-wise multiply by γ: γ ⊙ x̂
        norm_x = norm_x * self.scale

        # optionally add β: γ ⊙ x̂ + β
        if self.shift is not None:
            norm_x = norm_x + self.shift

        # restore original dtype before returning
        return norm_x.to(input_dtype)
