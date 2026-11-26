"""Loss functions for language-model training."""

import torch


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean negative log-likelihood for logits (..., vocab_size) and target IDs (...).

    The final axis contains vocabulary logits; all preceding axes are averaged.
    FP16/BF16 inputs use FP32 arithmetic and return an FP32 scalar loss.
    """
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.to(torch.float32)
    shifted = logits - logits.amax(dim=-1, keepdim=True)
    target_logits = shifted.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    # -log(exp(target) / sum(exp(logits))) = log(sum(exp(logits))) - target.
    log_partition = shifted.exp().sum(dim=-1).log()
    return (log_partition - target_logits).mean()
