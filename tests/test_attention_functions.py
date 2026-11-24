import pytest
import torch
from torch.nn import functional as F

from cs336_basics.Transformer import scaled_dot_product_attention, softmax


@pytest.mark.parametrize("dim", [0, 1, -1])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_softmax_axes_dtype_and_large_logits(dim, dtype):
    torch.manual_seed(42)
    x = (torch.randn(2, 3, 4) * 5 + 1000).to(dtype)
    actual = softmax(x, dim)
    reference = torch.softmax(x, dim, dtype=torch.float64 if dtype == torch.float64 else torch.float32).to(dtype)
    assert actual.shape == x.shape and actual.dtype == dtype
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(actual.float().sum(dim), torch.ones_like(actual.float().sum(dim)), atol=0.005, rtol=0)


@pytest.mark.parametrize("leading", [(), (2,), (2, 3)])
@pytest.mark.parametrize("masked", [False, True])
def test_attention_rectangular_shapes_reference_and_gradients(leading, masked):
    torch.manual_seed(43)
    q = torch.randn(*leading, 3, 4, dtype=torch.float64, requires_grad=True)
    k = torch.randn(*leading, 5, 4, dtype=torch.float64, requires_grad=True)
    v = torch.randn(*leading, 5, 2, dtype=torch.float64, requires_grad=True)
    mask = torch.rand(3, 5) > 0.5 if masked else None
    if mask is not None:
        mask[:, 0] = True
    refs = [x.detach().clone().requires_grad_() for x in (q, k, v)]
    actual = scaled_dot_product_attention(q, k, v, mask)
    expected = F.scaled_dot_product_attention(*refs, attn_mask=mask)
    assert actual.shape == (*leading, 3, 2)
    torch.testing.assert_close(actual, expected)
    upstream = torch.randn_like(actual)
    for a, b in zip(torch.autograd.grad(actual, (q, k, v), upstream), torch.autograd.grad(expected, refs, upstream)):
        torch.testing.assert_close(a, b)


def test_attention_masks_probabilities_and_fully_masked_rows():
    torch.manual_seed(44)
    q, k = torch.randn(3, 4), torch.randn(5, 4)
    # Identity values expose attention probabilities in the output.
    v = torch.eye(5, requires_grad=True)
    mask = torch.tensor([[True, False, True, False, False], [False] * 5, [False, True, False, False, False]])
    output = scaled_dot_product_attention(q, k, v, mask)
    assert torch.all(output[~mask] == 0)
    torch.testing.assert_close(output.sum(-1), torch.tensor([1.0, 0.0, 1.0]))
    output.sum().backward()
    assert torch.isfinite(v.grad).all()


def test_attention_causal_mask_blocks_future_information():
    torch.manual_seed(45)
    q, k, v = (torch.randn(4, 3) for _ in range(3))
    mask = torch.ones(4, 4, dtype=torch.bool).tril()
    original = scaled_dot_product_attention(q, k, v, mask)
    k[2:] += 100
    v[2:] -= 100
    changed = scaled_dot_product_attention(q, k, v, mask)
    torch.testing.assert_close(original[:2], changed[:2])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_attention_low_precision_overflow_and_broadcast(dtype):
    torch.manual_seed(46)
    q = (torch.randn(2, 3, 4, 8) * 1000).to(dtype)
    k = (torch.randn(1, 3, 5, 8) * 1000).to(dtype)
    v = torch.randn(2, 1, 5, 6).to(dtype)
    mask = torch.ones(2, 1, 4, 5, dtype=torch.bool)
    mask[:, :, 1] = False
    actual = scaled_dot_product_attention(q, k, v, mask)
    expected = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=mask).to(dtype)
    assert actual.shape == (2, 3, 4, 6) and actual.dtype == dtype
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected)


def test_softmax_and_fully_masked_attention_gradient_checks():
    torch.manual_seed(47)
    x = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda value: softmax(value, 0), (x,))
    q, k, v = (torch.randn(2, 2, dtype=torch.float64, requires_grad=True) for _ in range(3))
    mask = torch.tensor([[True, False], [False, False]])
    assert torch.autograd.gradcheck(lambda a, b, c: scaled_dot_product_attention(a, b, c, mask), (q, k, v))
