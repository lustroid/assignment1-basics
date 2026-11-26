import math

import pytest
import torch
from torch.nn import functional as F

from cs336_basics.losses import cross_entropy


@pytest.mark.parametrize("shape", [(7,), (3, 7), (2, 3, 7)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_cross_entropy_reference_and_gradients(shape, dtype):
    torch.manual_seed(80)
    logits = torch.randn(shape, dtype=dtype, requires_grad=True)
    targets = torch.randint(0, shape[-1], shape[:-1])
    reference_logits = logits.detach().clone().requires_grad_()
    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    expected = F.cross_entropy(reference_logits.to(work_dtype).reshape(-1, shape[-1]), targets.reshape(-1))
    actual = cross_entropy(logits, targets)
    assert actual.shape == () and actual.dtype == work_dtype
    torch.testing.assert_close(actual, expected)
    actual_gradient, = torch.autograd.grad(actual, logits)
    reference_gradient, = torch.autograd.grad(expected, reference_logits)
    torch.testing.assert_close(actual_gradient, reference_gradient)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_cross_entropy_extreme_logits_without_probability_underflow(dtype):
    logits = torch.tensor([[60000, -60000]], dtype=dtype, requires_grad=True)
    loss = cross_entropy(logits, torch.tensor([1]))
    expected = logits.detach().to(loss.dtype)[0, 0] - logits.detach().to(loss.dtype)[0, 1]
    assert torch.isfinite(loss)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[1, -1]], dtype=dtype))


def test_cross_entropy_shift_invariance_and_noncontiguous_batches():
    torch.manual_seed(81)
    logits = torch.randn(2, 3, 7, dtype=torch.float64).transpose(0, 1)
    targets = torch.randint(0, 7, (2, 3)).T
    offsets = torch.randn(3, 2, 1, dtype=torch.float64) * 1e6
    assert not logits.is_contiguous() and not targets.is_contiguous()
    expected = F.cross_entropy(logits.reshape(-1, 7), targets.reshape(-1))
    torch.testing.assert_close(cross_entropy(logits, targets), expected)
    torch.testing.assert_close(cross_entropy(logits + offsets, targets), expected, atol=1e-9, rtol=1e-9)


def test_cross_entropy_uniform_logits_ties_and_gradient_check():
    logits = torch.zeros(2, 5, dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([1, 3])
    torch.testing.assert_close(cross_entropy(logits, targets), torch.tensor(math.log(5), dtype=torch.float64))
    assert torch.autograd.gradcheck(lambda x: cross_entropy(x, targets), (logits,))


def test_cross_entropy_single_class_has_zero_loss_and_gradient():
    logits = torch.randn(3, 1, requires_grad=True)
    loss = cross_entropy(logits, torch.zeros(3, dtype=torch.long))
    torch.testing.assert_close(loss, torch.tensor(0.0), atol=0, rtol=0)
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits), atol=0, rtol=0)
