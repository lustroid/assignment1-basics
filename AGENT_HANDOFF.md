# Agent handoff — Optimus_Prime

Prepared December 2, 2026. You are taking over an ongoing study and implementation session.

## User preferences and authorization

- Refer to the course as **Optimus_Prime** in prose. Preserve actual filesystem paths and identifiers.
- Work in `/home/ez/Transformer/assignment1-basics`. Skip bulk `data/` contents unless a specific experiment requires them.
- Read `AGENTS.md`. The user explicitly overrode its teaching-only implementation restrictions earlier and has repeatedly authorized implementing assignment components.
- The user's learning goal is **understanding existing code**. They usually request implementation, then ask detailed questions about individual lines.
- Explain with small numerical examples and explicit tensor shapes. Connect PyTorch operations to familiar Python concepts.
- Use existing `Linear` modules and readable `einops` operations where appropriate. Ordinary PyTorch elementwise operations are welcome.
- Implement the requested component, connect its adapter, and verify it. Let the user choose the next component.
- `MISSION.md` and `NOTES.md` contain older teaching context; their original lesson scope does not supersede subsequent user requests.

## Current progress

Implementation is complete through **section 4.1: cross-entropy**. No implementation request remains outstanding.

`cs336_basics/Transformer.py` contains:

- Bias-free `Linear`, `Embedding`, `RMSNorm`.
- `silu()` and `SwiGLU`.
- `RotaryPositionalEmbedding`.
- Stable `softmax()` and `scaled_dot_product_attention()`.
- `MultiHeadSelfAttention`, `TransformerBlock`, and `TransformerLM`.

Important conventions:

- Linear weights have shape `(out_features, in_features)`.
- RMSNorm computes in FP32 and restores the input dtype.
- RoPE rotates adjacent coordinate pairs in Q/K. Its cosine/sine tables are nonpersistent buffers.
- Attention masks use **True = allowed**. Fully masked queries return zeros.
- Multi-head attention projects Q/K/V once each and uses `rearrange` to split heads.
- Blocks perform:

  ```python
  x = x + self.attn(self.ln1(x), token_positions)
  return x + self.ffn(self.ln2(x))
  ```

- `TransformerLM` uses independent blocks in `nn.ModuleList`, a shared fixed RoPE cache, final RMSNorm, and a separate vocabulary projection. It returns **raw logits**.
- **KV caching and text generation are not implemented.** The RoPE cache is unrelated to a KV cache.

`cs336_basics/losses.py` contains `cross_entropy(logits, targets)`:

- Accepts `(..., vocab_size)` logits and matching `(...)` integer targets.
- Subtracts the maximum and computes log-sum-exp minus the selected target logit.
- Averages over all batch dimensions.
- FP16/BF16 inputs produce an FP32 loss.
- Its adapter is connected.

The next training adapters still contain stubs: batching, gradient clipping, AdamW, cosine learning-rate scheduling, and checkpoint save/load.

## Verification and working tree

Freshly verified on December 2: **42 tests passed** with:

```bash
cd /home/ez/Transformer/assignment1-basics
.venv/bin/pytest -q \
  tests/test_model.py \
  tests/test_transformer_lm_module.py \
  tests/test_cross_entropy.py \
  tests/test_nn_utils.py::test_cross_entropy
```

Additional component tests exist for attention, RoPE, RMSNorm, SwiGLU, and Transformer blocks.

Latest inspected commit: `e06f528` — `Transformer layers ready`. Before creating this handoff, the only working-tree modification was the user's **`Answers.ipynb`**; preserve it. Earlier implementation changes are committed. Recheck Git status when taking over.

## Earlier tokenizer work — consult only if relevant

BPE training and tokenizer encoding, streaming encoding, and decoding are implemented.

- Trainer: weighted unique pre-tokens, stable array-based linked lists, pair counts, occurrence sets, and a lazily validated heap.
- Parallel pre-tokenization uses bounded outstanding tasks and document-aligned chunks targeting **128 MiB**. That target is a soft limit.
- Streaming encoding uses a special-token trie and a Python boundary recognizer.
- A faster streaming implementation using compiled regex was discussed but **not implemented**.

Relevant explanations and measurements:

- `bpe_trainer_comparison.md`
- `bpe_encoder_comparison.md`
- `bpe_tokenizer_streaming.md`
- `benchmarks/bpe_training/README.md`
- `benchmarks/tokenizer_100m/README.md`

The 100 MiB tokenizer experiment found approximately **2.49× longer streaming runtime** and **92.2% lower peak RSS**. Python character-processing overhead was measured as a bottleneck. Streaming memory still depends on model size and the longest unfinished pre-token.

## Recent conceptual discussion

The user asked whether long conversations become slower because attention scales quadratically. We distinguished:

- Full-sequence dense attention: quadratic attention work.
- One generated token with a KV cache: linear attention work in existing context length.
- Answer quality, context compaction, and computational latency are separate issues.
