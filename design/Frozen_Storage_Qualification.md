# Frozen BF16 storage qualification (0.45 development)

This CPU-only experiment separates the storage dtype of a frozen projection
from its compute dtype. It does not add a runtime precision, CLI model
training mode, a CUDA backend, or a claim about a pretrained model.

## Why this gate matters

The checked pinned Qwen text graph has 4,205,751,296 independent parameter
elements, including one tied vocabulary embedding. The existing eager
runtime binds packed tensors to execution precision: retaining their source
bytes in an AXLWGT1 file **does not** save FP32 working weight memory.
Configuration declares bfloat16 but does not prove every shard descriptor
is BF16. No actual vendor weight payload or its dtype inventory was loaded.

| Shape-only accounting | Bytes |
|---|---:|
| FP32 eager base | 16,823,005,184 (15.668 GiB) |
| Hypothetical all-BF16 resident base | 8,411,502,592 (7.834 GiB) |
| Five rank-4 FP32 adapter factors, gradients and two AdamW moments | 2,523,136 |
| Remaining of 16 GiB after FP32 base and those adapter tensors | 354,340,864 |
| Remaining of 16 GiB under the all-BF16 hypothetical | 8,765,843,456 |

These are not peak estimates and exclude activations, copies, workspaces,
other allocations, device reservations, and any wider leaves. The tied
248,320 × 2,560 embedding alone contains 635,699,200 elements; fully
upcasting it would require 2,542,796,800 additional FP32 bytes if BF16 storage
were also retained. A two-byte base is not proof even of 8 GiB loadability.
A future mixed-storage route needs separate verified embedding gathers,
tied-head projection/reduction, FP32-sensitive operators, every other
consumer, liveness, and actual device measurements.

## Executed projection experiment

Run from a clean checkout on Linux using Python 3.12.14, Torch 2.7.1+cpu:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m verification.frozen_storage_gate
```

The fixture is a synthetic 2,560 × 8,192 matrix (the size of one declared
attention adapter target, not a vendor tensor), converted from seeded
FP32 random data into BF16, written in external transposed layout to
Safetensors, then imported through AXL's actual packed weight path.
Both fresh worker processes load the same checked packed bytes. The
reference uses ordinary `runtime.tensor` under f32 precision to eagerly
expand the base. The verification candidate retains BF16 storage using
`PackedTensor.eager`, casts at most 256 columns to FP32 per tile, computes
FP32 outputs, and recomputes the same casts in first-order backward to
accumulate FP32 input gradients without saving the expanded weight.
Both use the same 128 input positions, rank-4 nonzero factors, two FP32
AdamW updates, and identical synthetic input and initialization. This
is an experiment on a standalone projection, not execution of the complete
checked AXL graph. The candidate deliberately refuses trainable weights,
other weight or input dtypes, non-CPU inputs, invalid tiles, and nonfinite
operands/results. Higher-order gradients are not supported.

| Measured scope | FP32 eager | BF16 storage + tiled FP32 |
|---|---:|---:|
| Explicit resident base tensor | 80 MiB | 40 MiB |
| Full FP32 weight-shaped saved autograd storage | 80 MiB | 0 MiB |
| Largest explicit candidate cast | — | 2.5 MiB |
| Fresh child process high-water RSS through two updates | 331.03 MiB | 301.72 MiB |

One run per mode. The process RSS includes startup and mapped weight data;
it is not allocator usage and is not a device or speed comparison. The
fixture preparation has its own process to avoid its peak contaminating
the worker measurements; the export and subsequent same-process resume
check occur outside the reported training peak. The saved-tensor hook
observes weight-shaped FP32 tensors, not every internal kernel allocation.
Candidate recorded 64 forward and 64 backward tiles (32 per update), with
maximum cast 655,360 elements. Synthetic raw-to-BF16 rounding relative RMS
was 0.00165906 (max absolute difference 0.000244141). That rounding is
not part of the execution parity comparison, and cannot establish model
quality. Both routes use the exact already-rounded BF16 source values.

Losses were 0.010016310960054398 then 0.009945864789187908 in both modes.
Each step compared 1,548,289 output, loss, input and factor gradient, factor,
and moment values (atol 2e-6 / rtol 2e-5, maximum absolute difference
1.137e-12). Both modes reproduced their next step exactly after serializing
and restoring factor/optimizer state in the same process. This is not the
native full-training checkpoint format. Frozen tensor comparison and input file hashes
were unchanged; the real AXL packed export reproduced the synthetic
BF16 Safetensors shard byte-for-byte. AXL source syntax and default f32/f64
runtime are unchanged. Tests also exercise both physical layouts and a
partial final tile, including invalid and nonfinite input rejection.

The receipt is [frozen-storage-receipt.json](../examples/qwen35-text/evidence/frozen-storage-receipt.json).
Do not claim mixed precision on the 2060 SUPER, real model imports,
training quality, CUDA, or 16 GiB fit from this experiment.
