# 0.44 scoped execution placement and fail-closed restore

This candidate introduces an internal, CPU-only execution device scope
independent of source intent and floating precision. It does **not**
enable CUDA model execution. No AXL syntax, target names, capability
declarations, artifact formats or compatibility rules change.

* `execution_placement("cpu")` scopes actual placement and resets it on
  exit, including an exception. There is no global PyTorch default-device
  mutation. `execution_device()` is used by numeric JSON binding,
  initializer output, literal/scalar constants, prebound leaf checks,
  the CLI's environment and its explicit CPU fallback report.
* The CPU f64 Xavier draw stays on an explicitly seeded CPU generator.
  The output cast is unchanged for the verified CPU case. When a future
  device is added, cast on CPU first before a deliberate copy.
* Batch order remains a CPU i64 vector, and the numeric data gather checks
  that boundary and the data device. Packed storage, text and adapters
  have not been qualified for another execution device.
* Unknown, meta and CUDA scopes currently fail with `E-BACKEND` rather
  than becoming an accidental CPU fallback. The hardware doctor is still
  a separate diagnostic.
* Both direct `train --resume` and dataset recipe restore now use a common
  destination validator. It checks all destinations in the map and all
  serialized shapes and JSON numeric values before copying any leaf.
  Previously a malformed second tensor could leave the first overwritten;
  the direct trainer could accept a non-CPU destination. This is prevalidation
  of a map, not a transactional guarantee against a later allocation or
  I/O failure, nor across separate parameter/optimizer maps. There is no
  second full tensor set materialized solely for validation.

## Nonzero frozen sentinel

The original zero-bias CPU comparison receipt has not changed. A separate
synthetic test uses the same carton architecture and FP32 inputs but
freezes the hidden bias initialized to ones, not zeros. It invokes real
fresh CLI processes, confirms nonzero forward output differs from the
zero control, checks probe device/frozen status, verifies the saved
bias remains exactly sixteen ones after both steps, and verifies no
gradient, learning-rate entry or AdamW slot exists for this leaf. The
audit's complete weight snapshot includes the unchanged frozen value.
One step plus fresh-process resume matches the uninterrupted two-step
model and checkpoint envelopes byte-for-byte.

Reproduce with the pinned CPU environment:

```sh
python -B -m unittest discover -s tests -p test_execution_placement.py -v
python -B -m verification.cpu_placement_receipt ../new-placement-control
```

The new control must reproduce the original same-host receipt
SHA-256 `22d11a936b788278f75bdfac9970f37378a5c6aed4767338251ba3d6c48b60da`.
Do not commit the raw test model/optimizer tensors. When running on
Windows with a CUDA-enabled PyTorch installation, regenerate a CPU
control using that same interpreter and wheel. The cloud receipt is a
same-host regression gate, not a cross-platform equality requirement.
Use the predeclared FP32 numerical tolerance from
[CPU_Placement_Control.md](CPU_Placement_Control.md) for physical-device
comparisons.

The official PyTorch 2.7.1 CUDA 12.8
[wheel index](https://download.pytorch.org/whl/cu128/torch/) lists a
Windows CPython 3.12 x64 wheel. This is a candidate for an isolated
environment, not confirmation of the actual kernels or memory behavior
on either GPU. Select and test each physical card independently only
when it is available and idle; no changes to shared environments or
driver installations are implied.
