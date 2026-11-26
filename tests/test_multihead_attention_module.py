import math

import pytest
import torch
from torch.nn import functional as F

from cs336_basics.Transformer import MultiHeadSelfAttention, RotaryPositionalEmbedding


def _rotate_reference(x, positions, theta):
    """Independent RoPE oracle: multiply by explicit block-diagonal matrices."""
    width = x.shape[-1]
    matrices = []
    for position in positions.flatten():
        blocks = []
        for pair in range(width // 2):
            angle = int(position) * theta ** (-2 * pair / width)
            c, s = math.cos(angle), math.sin(angle)
            blocks.append(torch.tensor([[c, -s], [s, c]], dtype=x.dtype))
        matrices.append(torch.block_diag(*blocks))
    rotations = torch.stack(matrices).reshape(*positions.shape, width, width)
    return (rotations @ x.unsqueeze(-1)).squeeze(-1)


@pytest.mark.parametrize("leading", [(), (2,), (2, 3)])
@pytest.mark.parametrize("use_rope", [False, True])
def test_multihead_self_attention_per_head_reference_and_gradients(leading, use_rope):
    torch.manual_seed(50)
    rope = RotaryPositionalEmbedding(10000, 4, 32) if use_rope else None
    layer = MultiHeadSelfAttention(12, 3, rope=rope, dtype=torch.float64)
    x = torch.randn(*leading, 4, 12, dtype=torch.float64, requires_grad=True)
    # Distinct positions per example test broadcasting over the head axis.
    positions = torch.arange(x.numel() // 12).reshape(*leading, 4) % 29
    reference_x = x.detach().clone().requires_grad_()
    weights = {name: parameter.detach().clone().requires_grad_() for name, parameter in layer.named_parameters()}
    heads = []
    for head in range(3):
        rows = slice(4 * head, 4 * (head + 1))
        q, k, v = [F.linear(reference_x, weights[f"{name}_proj.weight"][rows]) for name in ("q", "k", "v")]
        if use_rope:
            q = _rotate_reference(q, positions, 10000)
            k = _rotate_reference(k, positions, 10000)
        heads.append(F.scaled_dot_product_attention(q, k, v, is_causal=True))
    expected = F.linear(torch.cat(heads, dim=-1), weights["output_proj.weight"])
    actual = layer(x, positions)
    assert actual.shape == x.shape
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    upstream = torch.randn_like(actual)
    gradients = torch.autograd.grad(actual, (x, *layer.parameters()), upstream)
    reference_gradients = torch.autograd.grad(expected, (reference_x, *weights.values()), upstream)
    for gradient, reference in zip(gradients, reference_gradients, strict=True):
        torch.testing.assert_close(gradient, reference, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("use_rope", [False, True])
def test_multihead_self_attention_no_future_leakage(use_rope):
    torch.manual_seed(51)
    rope = RotaryPositionalEmbedding(10000, 4, 16) if use_rope else None
    layer = MultiHeadSelfAttention(8, 2, rope=rope)
    x = torch.randn(2, 5, 8, requires_grad=True)
    original = layer(x)
    changed_x = x.detach().clone()
    changed_x[:, 2:] = torch.randn_like(changed_x[:, 2:]) * 100
    torch.testing.assert_close(original[:, :2], layer(changed_x)[:, :2])
    original[:, :2].sum().backward()
    assert torch.count_nonzero(x.grad[:, 2:]) == 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_multihead_self_attention_single_token_and_dtype(dtype):
    torch.manual_seed(52)
    layer = MultiHeadSelfAttention(8, 2, dtype=dtype)
    x = torch.randn(2, 1, 8, dtype=dtype)
    output = layer(x)
    # With one key, every head's attention weight is exactly one.
    expected = layer.output_proj(layer.v_proj(x))
    assert output.shape == x.shape and output.dtype == dtype
    torch.testing.assert_close(output, expected)


def test_multihead_self_attention_rope_default_positions():
    layer = MultiHeadSelfAttention(8, 2, rope=RotaryPositionalEmbedding(10000, 4, 16))
    x = torch.randn(2, 5, 8)
    torch.testing.assert_close(layer(x), layer(x, torch.arange(5)))


@pytest.mark.parametrize("width,heads", [(0, 2), (8, 0), (8, -2), (8, 3)])
def test_multihead_self_attention_invalid_dimensions(width, heads):
    with pytest.raises(ValueError):
        MultiHeadSelfAttention(width, heads)


def test_multihead_self_attention_rejects_mismatched_rope_width():
    with pytest.raises(ValueError, match="RoPE"):
        MultiHeadSelfAttention(8, 2, rope=RotaryPositionalEmbedding(10000, 8, 16))
