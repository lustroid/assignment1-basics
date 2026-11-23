import math

import torch
from einops import einsum, rearrange, reduce
from torch import nn


class Linear(nn.Module):
    """Bias-free linear transformation of the input's final dimension."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))
        std = math.sqrt(2 / (in_features + out_features))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map (..., in_features) to (..., out_features)."""
        # return x @ self.weight.T
        return einsum(x, self.weight, "... d_in, d_out d_in -> ... d_out")


class Embedding(nn.Module):
    """Learned token vectors selected by integer token IDs."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Map token IDs of shape (...) to vectors of shape (..., embedding_dim)."""
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    """Normalize each token's feature vector, then apply a learned gain."""

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize (..., d_model) in FP32 and preserve the input dtype."""
        in_dtype = x.dtype
        x = x.to(torch.float32)
        mean_square = reduce(x.square(), "... d_model -> ... 1", "mean")
        result = x * torch.rsqrt(mean_square + self.eps) * self.weight.to(torch.float32)
        return result.to(in_dtype)


def silu(x: torch.Tensor) -> torch.Tensor:
    """Apply SiLU element-wise: x * sigmoid(x)."""
    return x * torch.sigmoid(x)


class SwiGLU(nn.Module):
    """Position-wise feed-forward network with a SiLU-gated hidden branch.

    FFN(x) = SwiGLU(x, W1, W2, W3) = W2(SiLU(W1 x) ⊙ W3 x).
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        # Default to approximately 8/3 of d_model, rounded up to a multiple of 64.
        self.d_ff = d_ff if d_ff is not None else math.ceil((8 * d_model / 3) / 64) * 64
        self.w1 = Linear(d_model, self.d_ff, device=device, dtype=dtype)
        self.w2 = Linear(self.d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, self.d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform (..., d_model) independently at each leading position."""
        gate = silu(self.w1(x))
        values = self.w3(x)
        return self.w2(gate * values)


class RotaryPositionalEmbedding(nn.Module):
    """Fixed RoPE rotations of adjacent Q/K coordinate pairs (0, 1), (2, 3), ...

    Pair k at position p rotates by p * theta ** (-2*k/d_k).
    The module is applied separately to Q and K; it does not rotate V or mask attention.
    """

    cos: torch.Tensor
    sin: torch.Tensor

    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        if d_k <= 0 or d_k % 2:
            raise ValueError("d_k must be a positive even integer")
        if not math.isfinite(theta) or theta <= 0:
            raise ValueError("theta must be finite and positive")
        if max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        frequencies = theta ** (-torch.arange(0, d_k, 2, device=device, dtype=torch.float32) / d_k)
        positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
        angles = einsum(positions, frequencies, "position, pair -> position pair")
        # Buffers move with the module but are neither learned nor saved in checkpoints.
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        """Rotate (..., seq_len, d_k), preserving shape, dtype, and input gradients.

        Positions must be integers in [0, max_seq_len), with shape (..., seq_len)
        broadcastable to x.shape[:-1]. For (batch, heads, seq_len, d_k) input,
        use (seq_len,) shared positions or (batch, 1, seq_len) per-example positions.
        """
        if x.ndim < 2 or x.shape[-1] != self.d_k:
            raise ValueError("x must have shape (..., seq_len, d_k)")
        if token_positions.dtype not in (torch.int32, torch.int64):
            raise TypeError("token_positions must contain integer indices")
        if ((token_positions < 0) | (token_positions >= self.max_seq_len)).any():
            raise IndexError("token_positions must be in [0, max_seq_len)")
        # Keep low-precision inputs' rotation arithmetic in FP32.
        work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        pairs = rearrange(x.to(work_dtype), "... (pair coordinate) -> ... pair coordinate", coordinate=2)
        cos = self.cos[token_positions].to(work_dtype)
        sin = self.sin[token_positions].to(work_dtype)
        first, second = pairs.unbind(dim=-1)
        rotated = torch.stack((first * cos - second * sin, first * sin + second * cos), dim=-1)
        return rearrange(rotated, "... pair coordinate -> ... (pair coordinate)").to(x.dtype)
