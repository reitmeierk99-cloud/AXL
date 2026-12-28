# 0.44 CPU placement invariants and fixed-precision CUDA control

This is CPU groundwork, **not a CUDA backend**. The preflight candidate
`26bd172d5e4870fae5c6b65669c39c3eac358ea9` contained implicit allocation
of empty packed/safetensor buffers and CPU weight-format matrices. Under a
scoped PyTorch `meta` ambient device those buffers were accidentally meta;
quantized dynamic packing failed. `meta` is a nonexecuting sentinel used to
expose ambient-device leakage, not an emulated GPU test.

Make these CPU allocations explicit. Before dataset parameter or optimizer
state restore, check every destination in that call is CPU and has the
active floating dtype; otherwise return typed `E-CHECKPOINT` with parameter,
expected/actual device and dtype, before copying anything in that call.
This retains the existing strict model/environment compatibility checks and
does not permit implicit casting or moving user-owned prebound parameters.
The existing binder already rejects non-CPU and wrong-precision leaves.
No source syntax or supported target changes. The main numeric input,
constant and initializer constructors were already explicit CPU allocations;
the tests confirm their placement despite an ambient meta device. Other
reference/framework and nonnumeric execution paths still require their own
placement audit before CUDA work. Packed weights stay CPU-only.

## Fixed comparison control

Reuse the synthetic carton fixture, the 4→16→3 classifier, initializer
seeds 41/42 and sampler seed 31; set `runtime cpu f32` (or `f64` for
regression), freeze `p.b1`, and keep `p.w1,p.w2,p.b2` trainable. This is a
distinct source derivative, not the previously released stdlib-cpu f64
480-step model. AXL native Xavier draws in CPU f64 with a seeded CPU
generator and casts afterward. Do not redraw with a GPU or f32 generator.

From the repository root under Python 3.12.14 and PyTorch 2.7.1+cpu,
set `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`. Run the following into a
**new directory outside the checkout** (raw synthetic weights and moments
are local test outputs, not files to commit):

```sh
python -B -m verification.cpu_placement_receipt ../carton-placement-run
```

The script uses the actual CLI in separate fresh processes: `plan`,
`preview --batch 1`, initial `run`, one AXL AdamW `build --audit-updates`,
`predict` after the update, and the one-step `probe`. Batch IDs in the audit
must exactly match preview; the withheld bias must not change, and probe
inputs and parameters must remain CPU. The raw local update includes the
full selected initial weights, gradients, updated weights and moments for
future same-precision numerical comparisons. The committed
[pre-change receipt](../examples/carton-classifier/evidence/cpu-placement/preflight-cpu.json)
contains logits, losses, probe observations and hashes, **not weights**.
It was captured against the unmodified preflight commit and reproduced
byte-for-byte after the CPU allocation fixes with the same pinned host.

| Execution | First loss | Loss after first update | 16-row logits, weights, gradients, moments |
|---|---:|---:|---|
| torch-cpu f32 | 1.2302463054656982 | 1.0686471462249756 | exact same-host receipt |
| torch-cpu f64 | 1.2302463698441564 | 1.0686471478364916 | exact same-host receipt |

On each dtype, the uninterrupted two-update model and checkpoint envelopes
match a separate-process resume after the first update exactly. See
[replay digests](../examples/carton-classifier/evidence/cpu-placement/replay.json).
Reproduce using the corresponding `f32` or `f64` scratch directory from the
first-batch command, replacing `RUN` below with that directory:

```sh
python -B -m axl build RUN/model.axl --recipe inspect --target torch-cpu --max-steps 2 --audit-updates --model-out RUN/two.model.json --checkpoint RUN/two.checkpoint.json
python -B -m axl build RUN/model.axl --recipe inspect --target torch-cpu --resume RUN/one.checkpoint.json --max-steps 1 --audit-updates --model-out RUN/resume.model.json --checkpoint RUN/resume.checkpoint.json
```

## Future physical GPU gate (not executed)

Use the regenerated torch-cpu **f32** control, never the prior stdlib f64
artifact. Transfer exactly the existing f64-drawn, f32-cast initial values
and match the recorded 16 row IDs, integer labels and recipe settings.
Before comparison, disable mixed precision and TF32. Require exactly
matching input values/indices, frozen bias and shapes, finite actual GPU
outputs, loss, gradients, optimizer moments and updated parameters. For the
first tiny FP32 comparison use the fixed elementwise bound
`abs(gpu-cpu) <= 2e-6 + 2e-5*abs(cpu)` (atol 2e-6, rtol 2e-5); report
maximum absolute and relative differences by tensor, reject failures
rather than widening after seeing results. This is a proposed first-step
acceptance threshold, not an observation and not a cross-device byte match.
Record real input/label/parameter/gradient/optimizer device placement and
synchronized allocations. After that gate run separate same-device
interruption/reload and actual small numeric held-out tests. No silently
moved prebound weights, global default mutation, fallback, or GPU claim
until physical-device evidence and remaining operator gates pass.
