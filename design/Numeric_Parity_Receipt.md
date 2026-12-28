# 0.44 observed tensor placement and FP32 receipt comparison

The eager `probe` now reports an additional `placement` map from real
tensors, without adding weights or optimizer values to the existing
probe report. It records the first microbatch's input/label shapes,
devices and dtypes; parameter metadata before and after the update;
applied (not necessarily raw per-microbatch) gradients; live velocity,
AdamW first/second moments, and gradient accumulator buffers after the
update; plus actual loss tensors before/after the last microbatch.
It checks the observed device strings against the explicitly scoped
execution device. This is not a claim about every internal operator,
every later microbatch, allocator history, or dtype parity. The existing
frozen-weight, loss and isolated execution checks remain. The portable
stdlib probe's schema is unchanged.

The [nonzero FP32 CPU probe](../examples/carton-classifier/evidence/numeric-parity/nonzero-cpu-probe.json)
was produced by the actual synthetic carton recipe with a frozen
ones-initialized hidden bias. It observes CPU-only tensors: floating
parameters, gradients, moments and loss in f32, input labels in i64.
The frozen leaf has no gradient or optimizer slot. Initial loss
1.5482745170593262 becomes 1.1585992574691772 after the real AdamW
update. The probe created no model/checkpoint files.

## Numerical comparison

From the pre-change and candidate repository roots respectively, run
the unchanged existing control using the same interpreter and torch
wheel on the same machine (different new local output directories):

```sh
python -B -m verification.cpu_placement_receipt /path/to/reference
python -B -m verification.cpu_placement_receipt /path/to/candidate
```

Return to the candidate repository and run:

```sh
python -B -m verification.numeric_parity_receipt /path/to/reference /path/to/candidate
```

This helper validates the published FP32 zero-bias carton fixture's
source/split and input/label digests, batch IDs, exact initial selected
and frozen values, optimizer rates, raw-update hashes, expected
tensor shapes and actual numerical values. It compares both logits,
both loss scalars, all selected gradients/initial and updated weights,
frozen bias and both AdamW moments. Fixed elementwise bound:
`abs(candidate-reference) <= 2e-6 + 2e-5*abs(reference)`. Initial
and frozen values must match exactly. It reports maximum absolute
and relative errors (relative excludes zero reference entries), count
of zero reference elements, violation count and first violating
coordinate per tensor. Nonrectangular, nonfinite, nonnumeric or
wrong-shaped tensors and inconsistent digests are rejected. It compares
receipts, not their origin; a successful report is **not** proof of
actual physical GPU execution. The new nonzero probe is an additional
test, not a replacement for the published zero-bias control.

A fresh cloud machine required reinstalling the pinned Python 3.12.14
and PyTorch 2.7.1+cpu. Same-machine comparison of the exact pre-change
commit c4f0b8a and this candidate reproduced the full original-format
receipt byte-for-byte: SHA-256
`c8c2c067b170bd78cc5d803d738adf8c933dd0308e3a7aed523ae9da0ac42048`.
The [same-host comparison](../examples/carton-classifier/evidence/numeric-parity/same-host-comparison.json)
passed all 20 tensor groups with zero maximum absolute error. A
deliberately altered raw gradient with the old receipt digest was
rejected (exit 1). The older published control from a different cloud
machine has matching initialization hashes and loss but small logit
differences (max f32 1.1920928955078125e-7, f64 2.220446049250313e-16)
and different serialized hashes. That is precisely why local matched
controls, not byte equality across hosts, are required.

The physical CUDA doctor still exits 1 on this CPU-only environment.
No CUDA model execution is enabled. When available, the physical GPU
gate must separately run actual AXL with exact observed device metadata,
synchronized execution, TF32/mixed precision off, a matched local CPU
control, the nonzero freeze test and same-device resume. No synthetic
or metadata-only comparison can establish CUDA support. Raw local
weights/checkpoints and updates must not be committed.
