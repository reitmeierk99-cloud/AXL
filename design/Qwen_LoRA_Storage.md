# Qwen text LoRA: shape accounting and isolated execution gate

This candidate retains the existing dense application `W + (alpha/rank) * (A @ B)`. It does not introduce a new kernel, precision, device, syntax, or saved artifact format.

## Offline accounting

`python -m axl inspect examples/qwen35-text/text.axl` works without model shards or PyTorch. The `adapters.attention_delta.storage` entry reports bytes at the declared execution precision: base leaves, factor weights, one effective dense matrix per target, largest single unscaled dense delta, and the per-target breakdown. `import-weights ... --plan` reports the two dense components for recipes declared with `from_weights` in addition to the prior weights/gradients/optimizer subtotal. The latter is unchanged and does not incorporate dense temporaries. For AdamW, two moment buffers have the same element count as the factors. These are shape products, not allocation measurements or a bound on peak: activations, scaling temporaries, backward buffers, checkpoint/import buffers, allocator overhead, and the actual device reservation remain outside the report.

For the pinned full text configuration, rank 4, alpha 8, targeting five projections spanning early linear attention and early/late full attention:

| Component | Bytes | Approx. binary units |
|---|---:|---:|
| Base independent leaves (FP32) | 16,823,005,184 | 15.668 GiB |
| A/B factors | 630,784 | 616 KiB |
| Dense effective weights | 272,629,760 | 260 MiB |
| Largest individual dense delta | 83,886,080 | 80 MiB |

These are not simultaneous peak-memory measurements. Even just base + factors + effective matrices leaves less than 82 MiB of a hypothetical totally free 16 GiB allocation, before any other overhead. Hence fitting low-rank factors does not establish that a full model is trainable on a 16 GiB card. The BF16/quantized alternative is not implemented or verified here; do not extrapolate CPU FP32 support into an actual physical GPU fit.

## Runnable synthetic gate

The existing 32-layer reduced-width `tiny` profile (width 16, vocab 43) uses a bundled tiny checkpoint, not the real 4B parameters. The new recipe `adapt` uses exactly two independent synthetic training rows and two validation rows of fixed integer token IDs. No real tokenizer/chat template, instructions, or model quality claim. The declared targets are a demonstration, not a recommended production target list.

From repo root with the pinned runtime, copy only the fixture to a new working directory, import and run:

```sh
mkdir -p trial-qwen-lora
cp examples/qwen35-text/text.axl examples/qwen35-text/tiny/* trial-qwen-lora/
cp -r examples/qwen35-text/lora-fixture trial-qwen-lora/
python -m axl import-weights trial-qwen-lora/text.axl --out trial-qwen-lora/base.axlw
python -m axl inspect trial-qwen-lora/text.axl
python -m axl probe trial-qwen-lora/text.axl --recipe adapt
python -m axl build trial-qwen-lora/text.axl --recipe adapt --adapter-out trial-qwen-lora/trained.json --checkpoint trial-qwen-lora/state.json
```

The fixture test additionally uses fresh CLI processes to verify zero-factor identical logits, first update only B factors (base frozen), two updates with exact one-update pause/resume artifact and checkpoint, changed logits, exact attached-versus-merged reload logits, and unchanged packed base bytes. Reproduce with `python -m unittest discover -s tests -p test_qwen35_lora.py -v`. This does not certify full-size import, actual upstream parity, generalization, GGUF export, or device execution.

## Next implementation gate

A selective factorized lowering `x @ W + scale * ((x @ A) @ B)` could avoid creating the dense effective matrix when the target is consumed only by a compatible right-hand matmul. Do not apply this rewrite blindly to tied embeddings, transpose/alias paths, caching or merge. It changes floating-point association. First require a graph-use check, compare nonzero-factor FP32 logits, losses, input/factor gradients and AdamW states against dense execution at fixed tolerances, measure allocations and timing on representative shapes, preserve the existing dense path for merged exports and old exact-resume artifacts, and qualify actual CUDA separately. No factorized implementation or speed/memory savings were measured in this candidate.

The next candidate now records the isolated CPU experiment in [Factorized LoRA Gate](Factorized_LoRA_Gate.md). The runtime remains dense.
