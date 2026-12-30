# Mixed frozen storage: complete synthetic graph qualification

This is a **verification-only** step toward an opt-in CPU packed-training route,
not a new AXL syntax, precision mode, native checkpoint format, or CUDA feature.
The default eager runtime is unchanged.

The two earlier experiments qualified a frozen projection and a tied vocabulary
table in isolation. Here the checked 32-block Qwen text graph has an explicit
storage plan for all 426 independent leaves:

* 200 matrix leaves have exactly one proven direct RHS matrix multiplication
  consumer, traced through the compiled calls/stacks. These are the feed-forward
  projections and the three linear-attention or four full-attention projections.
* The single tied input/output table follows the bounded-loss proof: direct
  input embedding, direct final transpose/matmul, sole masked CE consumer. It
  is not a LoRA target.
* The remaining 225 leaves stay in the existing FP32 execution representation,
  including norm, convolution, decay/state parameters and the small a/b
  projections. This is an intentionally conservative role policy, not an
  automatic precision-selection algorithm.

The candidate loads retained leaves from BF16 packed bytes without expanding
them first. The other leaves and every arithmetic operation remain FP32.
The source fixture rounds the selected original **synthetic** leaves to BF16
before importing; both routes use those exact same stored values. Incompatible
shape/dtype, duplicate/unknown leaves, non-projection or repeated consumers,
trainable base and aliased runtime leaves/factors fail closed. Runtime evaluation
checks identity at each proven projection and tied lookup and coverage of all
sites. This is an experimental evaluator, not a native runtime dispatcher.

## Reproduce

From the pinned CPU test environment:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m verification.mixed_storage_gate --out mixed-storage-receipt.json
python -m unittest discover -s tests -p test_mixed_storage_gate.py -v
```

The checked receipt is [mixed-storage-receipt.json](../examples/qwen35-text/evidence/mixed-storage-receipt.json).
The tiny fixture uses all 32 blocks, hidden width 16, vocabulary 43, two examples
of six positions with nine active labels, and the existing five rank-four
adapters. Nonzero A/B factors exercise both gradient paths. Compare native
factorized FP32 prefix plus dense masked CE against mixed packed storage,
bounded projection casts, gather-before-cast, and two-axis vocabulary tiling.

Two AdamW updates execute all 200 retained projections each time (198 receive
backpropagation; the earliest frozen-only computations have no gradient path).
The actual FP32 projection casts contain at most 320 elements; head casts at
most 112. All comparisons of hidden, loss, hidden gradient, factor gradients,
updated factors and moments pass atol=2e-6/rtol=2e-5. Losses match exactly on
this run: 3.7749586105 then 3.7558512688. Replaying update two from the
in-process JSON factor/moment state is exact. The frozen base and input packed
and shard file bytes are unchanged. This is **not** native checkpoint/resume.

Unique bound base-tensor bytes fall from 394,112 to 212,512 on that fixture.
This is a sum of actual resident tensor sizes, not peak RSS/allocator usage.
With the pinned full graph's **declared shapes only**, that explicit policy
would account for 8,421,289,984 bytes (7.843 GiB) instead of 16,823,005,184
(15.668 GiB). This assumes all 201 retained leaves actually have BF16 source
bytes. The real shard inventory is not verified. Neither activations, factor
state, cast scratch, other runtime overhead nor GPU display reservations are
included; the result cannot establish whether the full model fits a GPU.

Next: integrate a narrow native packed-loader policy and checked per-consumer
dispatch with a distinct checkpoint signature, actual native resume, selection,
holdout, bounded batched evaluation including inactive batches and safe reload/
merge/export checks. Preserve the existing eager route. Validate the real
source dtypes and physical CPU/GPU memory only when the corresponding bytes
and devices are available.
