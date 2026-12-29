# Candidate 0.45: bounded vocabulary loss qualification

**Historical qualification:** first-order CPU experiment; at the time no
production training option was enabled. The tested primitive is now shared
with the separately [qualified opt-in runtime](Bounded_Loss_Runtime.md).
No CUDA or full-model fit claim.

The pinned Qwen3.5-4B text graph has an output vocabulary of 248,320 and
a tied embedding. A full FP32 projection buffer needs about 121.25 MiB
for 128 positions, 485 MiB for 512. The ordinary unsharded epoch evaluation
passes all training and validation examples to the loss, not the fit batch;
this can exceed the training buffer even with no-grad.

## Contract and comparison

- Preserve the original frozen embedding and transposed view. No contiguous
  full-head copy, trainable-head gradient, or altered adapter format.
- Project in token-row tiles, finite-check every tile (including masked rows),
  use stable native cross entropy on active rows, and divide summed losses
  by the **total active-token count**. Binary mask, empty-active-set and
  active-index checks remain required; inactive labels may be out of range.
  The experiment prevalidates labels/mask, so when *multiple* inputs are
  invalid its diagnostic precedence need not match the existing executor.
- Naive differentiable chunks save vocab-sized intermediates for backward.
  The recompute candidate saves hidden states, original head view,
  labels and mask; its backward recomputes one tile at a time, accumulates
  only the hidden gradient, and never differentiates the frozen head.
  Higher-order differentiation, non-CPU devices and other float formats
  are not supported. The head must be frozen and remain unchanged through the step; normal
  saved-tensor version checks guard in-place mutation between forward and backward.
- Full-logit inference, auditing and optional metrics remain separate.
  Bounded logits alone do not bound the transformer activation memory of
  whole-split evaluation.

## Reproduce

Run on Python 3.12.14 / Torch 2.7.1+cpu, one thread:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m verification.bounded_loss_gate --representative
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m verification.bounded_loss_gate
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest discover -s tests -p test_bounded_loss_gate.py -v
```

The first command starts three fresh subprocesses (dense, naive chunks and
recomputation) using full vocabulary width but synthetic hidden width 64,
128 fit token rows, 512 evaluation token rows, and 16-row tiles. It measures
cumulative process-high-water RSS by phase, separately from the sum of
unique vocabulary-shaped storage observed by the autograd pack hooks during
forward (excluding the tied head). The latter is a diagnostic for saved
autograd buffers, not an allocator peak or proof that every recorded buffer is
simultaneously resident. The actual projected tile shapes are recorded.
Losses and every element of the hidden gradient must pass fixed abs/relative
tolerance (2e-6 + 2e-5*abs(reference)).

The second command uses the checked 32-block reduced-width Qwen fixture
and the existing factorized executor. It verifies the fixture's exact final
matmul/tied-head view and sole loss consumer before evaluating a truncated IR
prefix in the executor and routing the loss to the experimental function.
Compare two nonzero-factor AdamW updates, post-update loss, whole synthetic transformed training/validation splits of 5/3 examples
despite a 2-example fit batch (not a held-out generalization claim),
all factor gradients, factors and moments. Serialize/restore factors and
optimizer state within the same process; exact continuation is only claimed
for that experiment, not a new CLI checkpoint mode. Also verify frozen base
and tied storage identity. Tests include uneven active counts, an entirely
inactive tile, invalid inactive labels, invalid active labels, nonbinary and
all-masked cases, nonfinite projection on an inactive row, tile-size extremes,
and scaled upstream gradients in FP32 and FP64.

## Observed qualification

See [receipt](../examples/qwen35-text/evidence/bounded-loss-gate-receipt.json).
In the single representative CPU comparison, all numerical checks passed:

| Route | Max fit projection rows | Saved vocabulary storage during forward | Cumulative process peak through evaluation |
|---|---:|---:|---:|
| Dense | 128 | 192.30 MiB | 1598.97 MiB |
| Naive chunks | 16 | 116.51 MiB | 417.32 MiB |
| Recomputed chunks | 16 | 0 MiB | 346.25 MiB |

The evaluated split is four times the fit row count. The bounded route
uses at most 16 output rows (one 15.16 MiB FP32 logits buffer), not 512.
Its hidden gradient equaled the dense reference in this specific experiment;
the largest loss error was 1.91e-6. Recomputed backward was slower than dense
in this single cold run. These are synthetic CPU process measurements only;
the true Qwen hidden width is 2560, and full parameter/activation/optimizer
allocation is excluded. Do not extrapolate this to VRAM or throughput.

## Integration gate identified by this experiment

An opt-in native path needs a checked typed graph-use proof or explicit
generic operator, production training and evaluation coverage with larger
splits, fail-closed unsupported metric/storage/precision paths, actual
same-mode fresh-process CLI resume, and unchanged full-logit prediction
and adapter merge behavior. Do not publish a full Qwen training or GPU
claim until physical telemetry and pinned real weights/reference parity
have been verified.
