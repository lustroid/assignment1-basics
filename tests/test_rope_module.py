import math

import pytest
import torch

from cs336_basics.Transformer import RotaryPositionalEmbedding


def rotation_matrix(position, width, theta):
    """Independent scalar oracle using explicit 2x2 blocks in float64."""
    blocks = []
    for pair in range(width // 2):
        angle = position * theta ** (-2 * pair / width)
        c, s = math.cos(angle), math.sin(angle)
        blocks.append(torch.tensor([[c, -s], [s, c]], dtype=torch.float64))
    return torch.block_diag(*blocks)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_rope_reference_shape_dtype_and_gradients(dtype):
    torch.manual_seed(42)
    layer = RotaryPositionalEmbedding(10000, 8, 32)
    x = torch.randn(2, 3, 8, dtype=dtype, requires_grad=True)
    positions = torch.tensor([[0, 5, 31], [8, 2, 8]])
    reference_x = x.detach().double().requires_grad_()
    matrices = torch.stack([rotation_matrix(int(p), 8, 10000) for p in positions.flatten()]).reshape(2, 3, 8, 8)
    expected = torch.matmul(matrices, reference_x.unsqueeze(-1)).squeeze(-1).to(dtype)
    actual = layer(x, positions)
    assert actual.shape == x.shape and actual.dtype == dtype
    tolerance = 0.02 if dtype == torch.bfloat16 else 0.002 if dtype == torch.float16 else 2e-6
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    grad_output = torch.randn_like(actual)
    actual.backward(grad_output)
    expected.backward(grad_output)
    torch.testing.assert_close(x.grad, reference_x.grad.to(dtype), atol=tolerance, rtol=tolerance)


def test_rope_identity_norm_and_relative_offsets():
    torch.manual_seed(43)
    rope = RotaryPositionalEmbedding(10000, 8, 128)
    q, k = torch.randn(2, 1, 8)
    torch.testing.assert_close(rope(q, torch.tensor([0])), q, atol=0, rtol=0)
    torch.testing.assert_close(rope(q, torch.tensor([37])).norm(dim=-1), q.norm(dim=-1))
    score = (rope(q, torch.tensor([3])) * rope(k, torch.tensor([8]))).sum()
    shifted_score = (rope(q, torch.tensor([103])) * rope(k, torch.tensor([108]))).sum()
    oracle = q.double().squeeze(0) @ rotation_matrix(5, 8, 10000) @ k.double().squeeze(0)
    torch.testing.assert_close(score.double(), oracle, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(score, shifted_score, atol=2e-6, rtol=2e-6)


def test_rope_multihead_broadcast_and_nonpersistent_buffers():
    rope = RotaryPositionalEmbedding(10000, 8, 32, device=torch.device("cpu"))
    assert list(rope.parameters()) == []
    assert set(dict(rope.named_buffers())) == {"cos", "sin"}
    assert rope.cos.shape == rope.sin.shape == (32, 4)
    assert not rope.state_dict()
    x = torch.randn(2, 3, 4, 8)
    for positions in [torch.arange(4), torch.tensor([[0, 3, 9, 31], [2, 2, 1, 0]])[:, None, :]]:
        actual = rope(x, positions)
        expanded_positions = positions.expand(2, 3, 4)
        for batch in range(2):
            for head in range(3):
                torch.testing.assert_close(actual[batch, head], rope(x[batch, head], expanded_positions[batch, head]))
    empty = x[:, :, :0]
    assert rope(empty, torch.empty(0, dtype=torch.long)).shape == empty.shape
    torch.testing.assert_close(rope(x.transpose(0, 1), torch.arange(4)), rope(x, torch.arange(4)).transpose(0, 1))
    if torch.cuda.is_available():
        gpu_rope = rope.to("cuda")
        assert gpu_rope.cos.device.type == "cuda"
        expected = RotaryPositionalEmbedding(10000, 8, 32)(x, torch.arange(4))
        torch.testing.assert_close(gpu_rope(x.cuda(), torch.arange(4, device="cuda")).cpu(), expected)


@pytest.mark.parametrize("theta,width,length", [(10000, 7, 16), (10000, 0, 16), (0, 8, 16), (10000, 8, 0)])
def test_rope_invalid_configuration(theta, width, length):
    with pytest.raises(ValueError):
        RotaryPositionalEmbedding(theta, width, length)


@pytest.mark.parametrize("positions", [torch.tensor([-1]), torch.tensor([16])])
def test_rope_rejects_positions_outside_cache(positions):
    with pytest.raises(IndexError):
        RotaryPositionalEmbedding(10000, 8, 16)(torch.randn(1, 8), positions)
