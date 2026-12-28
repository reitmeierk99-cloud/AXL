# Factorized LoRA qualification experiment

**Scope:** verification only. No AXL syntax, runtime, artifact, merge, export,
fallback, or device behavior changes. No upstream full checkpoint downloaded.
The frozen model is the pinned **Qwen3.5-4B post-trained** text snapshot,
not the separate Qwen3.5-4B-Base repository; the numerical fixture is its
bundled reduced-width synthetic substitute.

## Static eligibility and numerical results

A rank-four adapter can replace a materialized dense effective weight
`W + scale*(A @ B)` at a proven right-hand matmul with
`(x @ W) + scale*((x @ A) @ B)`. The verification module tracks the
relative record leaf paths through actual typed instructions, calls and
expanded stacks, and refuses non-projection consumers (including tied
embedding, transpose, direct returns, and a second unsupported use).
It identifies all five selected projection sites of the pinned graph
and loss entry. This proves static uses, not runtime aliases, caches,
or numerical equivalence of arbitrary graphs.

The isolated evaluator uses the existing operator registry and only
ordinary field operations/calls. It compares against actual existing dense
AXL eager execution on the 32-layer width-16 vocab-43 bundled weights.
Both A and B start nonzero. Two AdamW updates use the same synthetic
two-row inputs, nine active label positions, learning rate 0.005 and
the same optimizer settings. FP32 elementwise gate: absolute 2e-6 plus
relative 2e-5 times reference magnitude. All logits, losses, factor
gradients, factor values and first/second moments pass. Max logit error
8.20e-8; max factor gradient error 3.73e-8; max factor value error
1.79e-7. All frozen base tensor values are exactly unchanged;
factorized state JSON round-trip into a separately initialized optimizer
in the same process gives exactly equal second-step results. This is not
a new AXL checkpoint format or a fresh-process full model resume proof.

A separate synthetic rank-four QKV projection at full declared shape
2560 × 8192 and 128 positions compares a million outputs, input
gradients and both factor gradients against dense, all within the
same bound. No actual model tensors are used for this isolated test.
One Linux CPU child per route, one thread per child; cumulative
process peak RSS at the end of backward was 466.66 MiB dense vs
352.14 MiB factorized (about 114.52 MiB difference), with similar
load RSS. Forward/loss plus backward took 0.573 s vs 0.190 s in
that single pair. This includes library memory, allocator behavior and
cold execution; it is **not** a statistically robust speedup,
allocator/tensor peak, end-to-end training or GPU measurement.
Reproducing the experiment can give different RSS/timing.

## Full logits remain a separate memory constraint

The full text recipe creates tied-embedding logits before masked CE.
At vocabulary 248,320 and FP32 the logit tensor alone requires
121.25, 242.5, 485 and 970 MiB at 128, 256, 512 and 1024 total positions.
Even after hypothetical elimination of all five dense effective matrices,
base plus factors leave only 339.73 MiB on an entirely free 16 GiB card.
The 512-position logit tensor alone exceeds that. These are shape
products and optimistic residuals, not simultaneous peaks. Exclude
activation storage, optimizer/gradient states, loss buffers and device
reservations; do not infer that shorter sequences or factorization fit.

## Reproduce and next gates

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m verification.factorized_lora_gate
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m verification.factorized_lora_gate --projection
python -m unittest discover -s tests -p test_factorized_lora_gate.py -v
```

[Receipt](../examples/qwen35-text/evidence/factorized-projection-gate.json).
No raw weights saved in the receipt. Next: opt-in runtime integration
with verified binding/alias/cache/finite checks, explicit artifact and
same-mode resume semantics; preserve default dense path and merged
exports. Then bounded-memory loss preserving reduction and gradients
(a loop retaining all autograd chunks is not sufficient), actual idle
GPU phase telemetry (load/forward/loss/backward/optimizer, allocated
and reserved peaks and device-wide available memory), and physical
CUDA parity. Never infer BF16 support or GPU fit from these results.
