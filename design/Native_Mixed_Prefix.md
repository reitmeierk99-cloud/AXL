# Mixed storage: internal native prefix dispatch

This adds the internal `NativeMixedPlan` in `axl.mixed_storage`. It loads
verified packed descriptors, retains explicitly selected frozen BF16 matrix
leaves and the tied embedding, and dispatches their proven sites through the
existing `runtime.execute` recursion. Other operations and LoRA factors use
FP32 arithmetic. The two previously qualified projection/gather primitives
now live in the runtime module; historical experiments import them.

No CLI flag, checkpoint mode, AXL syntax or release capability changes.
The existing default eager path is untouched. Only the internal CPU f32
prefix is integrated. The tiled vocabulary loss in this test is still the
experimental helper, and update/resume is manual fixture state replay, not
the native recipe, checkpoint, selection, holdout, merge or export workflow.

## Gate and dispatch

Construct with the checked forward/loss, adapter, explicit eligible paths,
positive projection column tile and gather row tile. The existing bounded-loss
proof establishes the tied input/head; the projection proof rejects paths
with any use other than exactly one direct RHS matmul. The sole direct
embedding site and every retained/ordinary LoRA site uses the existing
checked call-site dispatch in `runtime.execute`; no alternate production
evaluator. The signature records the explicit projection set and tile sizes;
it is not yet a persisted training/checkpoint signature.

Load from real packed descriptors after the caller has verified model
lineage and payload checksums. The selected paths must already store BF16;
there is no implicit FP32-to-BF16 rounding. The complete shape/path inventory,
CPU f32 context, bound storage dtype, frozen state and storage uniqueness
are checked. Reject token/factor aliases and mismatched actual operands,
stale bound record leaves, incomplete/repeated site visitation, wrong
compiled entry and unproven paths. Only gather-before-cast and recomputed
column-tiled projection operate on the retained leaves. All arithmetic for
this route remains FP32, with native finite checks in the checked graph.

## Reproduce

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m verification.native_mixed_prefix_gate --out native-mixed-prefix-receipt.json
python -B -m unittest discover -s tests -p test_native_mixed_prefix.py -v
```

[Receipt](../examples/qwen35-text/evidence/native-mixed-prefix-receipt.json):
the identical full 32-block reduced-width synthetic fixture (H=16, V=43,
12 token positions, nine active labels) now runs its prefix using native
dispatch. All 200 retained projection sites execute per update; 198 have
backward paths. Actual max FP32 cast per projection is 320 elements, and
the experimental tied head max is 112. The reference FP32 dense head and
mixed route losses agree exactly at 3.774958610534668 and 3.7558512687683105.
All compared hidden states, gradients, five rank-four factors and optimizer
moments meet the existing 2e-6 absolute / 2e-5 relative tolerances. Replaying
the second update from manual JSON state is exact. Base tensors and imported
packed/shard bytes are unchanged. Unique bound base tensor bytes remain
212,512 vs 394,112 (not a peak memory measurement).

The separate small AXL graph exercises ordinary FP32 LoRA and BF16 retained
projection/gather in the same native prefix, checks native trace dtypes,
rejects wrong graph, operand substitution, stale allocation and factor alias,
and verifies gradients. The actual full-Qwen shard dtypes, full-model execution,
GPU memory and CUDA backend are not qualified. Native tied loss and
independent-batch eval/holdout must be integrated with explicit signatures
and checkpoint/export tests before a public mixed-storage training flag.
