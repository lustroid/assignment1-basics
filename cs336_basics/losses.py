"""Loss functions for language-model training."""

import torch
from einops import einsum, rearrange, reduce


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean negative log-likelihood for logits (..., vocab_size) and target IDs (...).

    The final axis contains vocabulary logits; all preceding axes are averaged.
    FP16/BF16 inputs use FP32 arithmetic and return an FP32 scalar loss.
    """
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.to(torch.float32)
    shifted_logits = logits - reduce(logits, "... vocab -> ... 1", "max")
    target_indices = rearrange(targets, "... -> ... 1")
    selected = shifted_logits.gather(dim=-1, index=target_indices)
    target_logits = rearrange(selected, "... 1 -> ...")
    # -log(exp(target) / sum(exp(logits))) = log(sum(exp(logits))) - target.
    # shifted.exp().sum(dim=-1).log()
    log_partition = einsum(shifted_logits.exp(), "... vocab -> ...").log()
    return reduce(log_partition - target_logits, "... ->", "mean")
