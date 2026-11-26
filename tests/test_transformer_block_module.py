import pytest
import torch

from cs336_basics.Transformer import RotaryPositionalEmbedding, TransformerBlock


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_transformer_block_shape_dtype_and_backward(dtype):
    torch.manual_seed(60)
    block = TransformerBlock(8, 2, 12, rope=RotaryPositionalEmbedding(10000, 4, 16), dtype=dtype)
    x = torch.randn(2, 4, 8, dtype=dtype, requires_grad=True)
    output = block(x)
    assert output.shape == x.shape and output.dtype == dtype
    assert torch.isfinite(output).all()
    output.float().square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for parameter in block.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


def test_transformer_block_residual_identity_and_gradient():
    block = TransformerBlock(8, 2, 12)
    with torch.no_grad():
        block.attn.output_proj.weight.zero_()
        block.ffn.w2.weight.zero_()
    x = torch.randn(2, 4, 8, requires_grad=True) * 5
    output = block(x)
    # Removing both branches leaves an unchanged residual stream, with no final norm.
    torch.testing.assert_close(output, x, atol=0, rtol=0)
    gradient, = torch.autograd.grad(output.sum(), x)
    torch.testing.assert_close(gradient, torch.ones_like(x), atol=0, rtol=0)


def test_transformer_block_matches_prefixes_with_batched_positions():
    torch.manual_seed(61)
    block = TransformerBlock(8, 2, 12, rope=RotaryPositionalEmbedding(10000, 4, 32))
    x = torch.randn(2, 3, 5, 8)
    positions = torch.arange(5) + torch.arange(6).reshape(2, 3, 1)
    output = block(x, positions)
    # Adding future tokens cannot change any earlier token's representation.
    for length in (1, 3):
        prefix = block(x[..., :length, :], positions[..., :length])
        torch.testing.assert_close(output[..., :length, :], prefix)
