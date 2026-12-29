# Native bounded vocabulary loss (candidate 0.45)

**Scope:** opt-in eager CPU FP32/FP64, ordinary unsharded non-corpus
adapter training with the existing factorized LoRA option. The earlier
[qualification](Bounded_Vocabulary_Loss.md) measured the primitive, not
full-model memory or a physical GPU.

## Authoring

The existing AXL source does not need a new operator or alternate model
definition. For the checked tied-head pattern:

```sh
python -m axl build text.axl --recipe adapt --factorized-lora --bounded-loss-rows 16 --adapter-out adapted.json --checkpoint run.ck
python -m axl build text.axl --recipe adapt --factorized-lora --bounded-loss-rows 16 --resume run.ck --adapter-out adapted.json --checkpoint run.ck
python -m axl probe text.axl --recipe adapt --factorized-lora --bounded-loss-rows 16
```

Use a recipe with local prepared assets, not the missing publisher weights.
The tile size counts **token rows**, not sequences or vocabulary columns.
Both flags and the same tile size are required when resuming. The checkpoint
signature records `loss_execution: {"mode":"bounded-frozen-head-v1",
"tile_rows":16}`; missing/changed mode or tile size fails closed. Dense
and factorized-only checkpoint signatures remain unchanged. Adapter artifact
format and ordinary prediction/merge are unchanged.

## Checked lowering and semantics

- The checked scalar loss must consist of one model forward call and one
  masked cross entropy consuming exactly that result and the supplied labels
  and mask. The forward must end at a direct root-record embedding field
  transposed into the final RHS matmul. The head must also have an input
  embedding lookup and its other direct uses must be embedding lookups;
  no escaping whole parameter-record use. Selected adapter weights still
  require the existing checked factorized projection proof.
- Bind fresh arguments every evaluation. Reject a trainable, incompatible
  or aliasing head. Evaluate the checked hidden-state prefix with the existing
  executor and factorized plan; do not evaluate the final full-logit matmul.
  Project and finite-check all token-row tiles, including inactive rows.
  Apply binary/active-target checks, reject no active tokens, retain the
  mean over **all** active tokens. Inactive labels may be out of range.
  Recomputed backward saves no logits-sized storage and returns first-order
  hidden gradients through the existing factorized model graph.
- Training, post-update loss and both whole-split epoch losses use this
  route. A separate metric is rejected (it might allocate full logits).
  Sharded, streaming/corpus, checkpoint study, other backend and unsupported
  graph paths are ineligible. The surrounding accumulator, optimizer and
  checkpoint logic retain their ordinary semantics; this is not a new
  reduction across accumulation microbatches.
- JSON reports include the requested mode and tile size, and `loss_tiles`
  actual calls, maximum projected tile rows and total projected rows by
  stage. Training counts include forward and recomputed backward, while
  post-update and evaluation count their no-grad projections. Counts apply
  to the current invocation, not history persisted in checkpoints.
- Full-logit prediction, separate metrics, graph inspection and adapter
  merge are unchanged; ordinary inference is still dense. The head view does
  not duplicate the full table at AXL level. Do not interpret the tile cap
  as a cap on hidden states, base weights, thread/library workspaces,
  probe copies, or complete process/VRAM peak. Whole-split evaluation of
  transformer activations remains a separate memory concern. The existing
  probe clones parameters to attest changes, so a full-size probe is not
  itself a memory-budgeted training demonstration.

## Native qualification

The tiny 32-block synthetic Qwen graph (width 16, vocab 43) ran six AdamW
updates across two epochs, using five training and three validation examples
with fit batch size two and deliberately uneven masks. Compared actual
native factorized-only loss, gradients, factor values, optimizer moments
and both epoch losses against native bounded loss with three-row tiles.
All passed the fixed 2e-6 + 2e-5*abs(reference) tolerance. The entire
30-token training split and 18-token validation split used at most 3 output
rows per projection, across both epochs; actual projected row counters
reported 60 and 36 respectively. Fresh-process interrupt/resume after two
updates yielded identical checkpoint and adapter bytes within the same
execution mode. Changed tile size, missing mode and incompatible dense
checkpoint resume were rejected. Dense prediction and verified merged
artifact reload agreed exactly for the bounded-trained factors. The frozen
base bytes were unchanged. This is synthetic numerical evidence, not
held-out task quality or real Qwen4B training.

See [receipt](../examples/qwen35-text/evidence/bounded-loss-runtime-receipt.json).
The earlier full-vocabulary CPU benchmark uses reduced hidden width 64;
its measured peak RSS savings are not full-model or GPU claims, and
recomputation was slower in that cold benchmark. Physical device,
pretrained assets, full hidden activation budget, precision and export gates
remain open.
