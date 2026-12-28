# 0.44 staged CUDA readiness (candidate; no CUDA AXL backend yet)

The CPU runtime currently constructs CPU tensors, initializers and saved
artifacts, and reports its actual device. CUDA source declarations require
an explicit CPU fallback. Do not silently extend that fallback to a
requested CUDA target. A hardware readiness receipt is not evidence that an
AXL model can train on CUDA.

## Diagnostic, separate from model execution

```sh
python -m axl doctor --target torch-cuda --device-index 0
```

The index is **process-visible**, not necessarily the physical device
number shown by NVIDIA SMI. If exactly one GPU is visible, the index can be
omitted. If multiple are visible, require explicit selection. To isolate an
idle GPU on a multi-GPU system, enumerate identity and memory with
`nvidia-smi -L` and the local device query; use its full UUID in
`CUDA_VISIBLE_DEVICES` inside a fresh child process before importing PyTorch.
Do not change the machine-wide environment, stop other jobs, or reset GPUs.
NVIDIA documents [UUID selection and ordinal remapping](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html#cuda-visible-devices).
If the display is using a card, prefer an idle compute card for the first
small test. Independently verify each GPU and the installed runtime
architecture; driver version alone is not library support.

The command always has scope `hardware-preflight`, declares
`axl_training_supported:false`, and never calls the AXL training pipeline.
It reports blocked status with a nonzero exit code for absent PyTorch,
CPU-only PyTorch, no visible device, invalid/ambiguous selection,
initialization failure, or failed synchronized compute. If no card is
selected or visible, no tensors are allocated. It does not fall back to CPU.
On a real device it attempts FP32 matmul/loss, autograd, a single arithmetic
weight update and synchronization; the expected gradient, updated weight
and loss are -4, 1, 1. It checks placement and dtype of all four tensors,
reports selected device model, compute capability, library build
architectures and peak PyTorch allocation. This is not an AdamW/AXL model
run, end-to-end performance measurement, or proof of all operators.
A successful receipt will be `hardware_ready` but still
`axl_training_supported:false`.

**Verified in CPU-only environment:** real CLI refused CUDA with
`cpu_only_build`, no probes and no fallback; without PyTorch it refused
with `backend_unavailable`. Explicit CUDA plan/probe/build still reject
the unsupported backend before model work. Mock selection/error tests
exercise only control flow, not CUDA compute.

**UNVERIFIED on GPU:** the synchronized positive path and real driver,
device, model and memory results. The candidate must not advertise CUDA
under the capabilities backend/device list until actual execution gates
pass. Only its diagnostic is advertised.

## CPU placement control

The [fixed-precision CPU control](CPU_Placement_Control.md) records the
pre-change torch-cpu f32/f64 first batch, explicit CPU allocation fixes,
and exact same-host replay. Use the f32 control for the first physical
CUDA numerical comparison, not the stdlib f64 classifier artifact.

## Next implementation and actual device gates

1. The [CPU-only execution placement scope](Execution_Placement.md)
   is now isolated from precision and source intent. Continue the audit
   of allocation/bind paths (inputs, labels, constants,
   weights, loaded checkpoints, optimizer moments/gradients, temporary
   attention tensors, packed weights and inference state). Carry device
   identity in artifacts and reject incompatible replay without migrating
   weights behind the user's back. Preserve the CPU f64/f32 behavior.
2. Only opt in to a small supported recipe on one visible idle GPU; do not
   enable automatic selection, fallback, mixed precision, multiple GPUs or
   large checkpoint loading. An unsupported operator or allocation must
   fail cleanly. Keep existing CPU fallback declaration behavior explicit.
3. Use matched fixed FP32 initialization and input data for CPU and CUDA,
   with TF32 and mixed precision disabled. Freeze tolerances before comparing
   actual logits, loss, gradients, one optimizer step, and a frozen leaf.
   Confirm placement of all training tensors plus optimizer state and
   synchronize before measuring. Record runtime allocation peaks and separate
   device-wide memory; an unavailable process memory metric is not zero.
4. On each individually selected physical card, verify the held-out nonlinear
   numeric fixture and same-device resume/reload in a fresh process. A
   cross-device bit-identical artifact is not a valid required gate;
   see [PyTorch reproducibility](https://docs.pytorch.org/docs/2.7/notes/randomness.html).
   Record environment and recipe hashes, selected device, precise parity
   results and failure receipts without private UUIDs or filesystem paths.
5. CUDA execution stays unsupported until these gates, the existing CPU
   regressions, and provenance review pass. BF16 and full-model adaptation
   are separately qualified later.
