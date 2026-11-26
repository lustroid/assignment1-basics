from io import BytesIO

import pytest
import torch
from torch.nn import functional as F

from cs336_basics.Transformer import TransformerLM


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_transformer_lm_shape_dtype_and_training_gradients(dtype):
    torch.manual_seed(70)
    model = TransformerLM(17, 8, 8, 2, 2, 12, dtype=dtype)
    tokens = torch.randint(0, 17, (2, 5))
    targets = torch.randint(0, 17, (2, 5))
    logits = model(tokens)
    assert logits.shape == (2, 5, 17) and logits.dtype == dtype
    assert torch.isfinite(logits).all()
    # Cross-entropy consumes logits directly, without an intervening softmax.
    loss = F.cross_entropy(logits.float().reshape(-1, 17), targets.flatten())
    loss.backward()
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


def test_transformer_lm_causal_prefixes_and_future_tokens():
    torch.manual_seed(71)
    model = TransformerLM(17, 8, 8, 2, 2, 12)
    tokens = torch.randint(0, 17, (2, 8))
    logits = model(tokens)
    for length in (1, 4):
        torch.testing.assert_close(logits[:, :length], model(tokens[:, :length]))
    changed = tokens.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % 17
    torch.testing.assert_close(logits[:, :4], model(changed)[:, :4])


def test_transformer_lm_batched_positions_match_separate_examples():
    model = TransformerLM(17, 12, 8, 2, 2, 12)
    tokens = torch.randint(0, 17, (2, 4))
    positions = torch.tensor([[0, 1, 2, 3], [3, 5, 8, 11]])
    batched = model(tokens, positions)
    separate = torch.stack([model(token, position) for token, position in zip(tokens, positions, strict=True)])
    torch.testing.assert_close(batched, separate)


def test_transformer_lm_checkpoint_round_trip_and_independent_weights():
    model = TransformerLM(17, 8, 8, 2, 2, 12)
    assert model.layers[0].attn.q_proj.weight is not model.layers[1].attn.q_proj.weight
    assert model.token_embeddings.weight is not model.lm_head.weight
    parameters = dict(model.named_parameters())
    assert "layers.0.attn.q_proj.weight" in parameters and "layers.1.attn.q_proj.weight" in parameters
    tokens = torch.randint(0, 17, (2, 5))
    checkpoint = BytesIO()
    torch.save(model.state_dict(), checkpoint)
    checkpoint.seek(0)
    restored = TransformerLM(17, 8, 8, 2, 2, 12)
    restored.load_state_dict(torch.load(checkpoint, weights_only=True))
    torch.testing.assert_close(restored(tokens), model(tokens), atol=0, rtol=0)


@pytest.mark.parametrize("length", [0, 9])
def test_transformer_lm_rejects_invalid_sequence_lengths(length):
    model = TransformerLM(17, 8, 8, 2, 2, 12)
    with pytest.raises(ValueError, match="sequence length"):
        model(torch.zeros(2, length, dtype=torch.long))
