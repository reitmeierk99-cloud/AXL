# Example-batched epoch evaluation (candidate 0.45)

The bounded vocabulary route still used one hidden-prefix call for the
entire split. This optional mode limits the number of examples in each
ordinary epoch loss evaluation, without changing the model or fit batch.

```sh
python -m axl build text.axl --recipe adapt --factorized-lora --bounded-loss-rows 16 --bounded-eval-examples 2 --checkpoint run.ck --adapter-out adapted.json
```

Use the same flags, tile size and evaluation example limit on resume.
The existing bounded-loss signature gains `eval_examples` only when
requested. A missing or changed limit fails resume; the earlier signature
and whole-split default are unchanged. A probe accepts the signature but
runs only an optimizer update, so it does not qualify epoch evaluation.

## Legality before partitioning

A final shape with axis B is not proof of independently evaluated samples.
The typed prefix checker follows every instruction including expanded stack
calls, proves that row-dependent slots have a leading symbolic B (and no
other B axis), and requires all fixed slots to be concrete parameters or
scalars. The reviewed operand patterns admit the embedding, feature
projections, elementwise operations, feature-axis RMS normalization,
head/time layouts, causal convolution and attention, delta state and
position operations used by the Qwen text graph. Unreviewed operations
(including arbitrary reshape, transpose and cumsum), batch-axis reductions,
unknown or recursive calls and ambiguous axes are rejected before import.
This is a narrow allowlist, not a general proof that every AXL function can
be split. AXL's built-in time/head operations have fixed batch-preserving
semantics; no sequence positions are split. The distinct factorized adapter
and frozen-head proofs still apply. A tested counterexample is an otherwise
valid tied-head LoRA graph with a batch-axis scan: two active class-zero
examples have mean CE 0.2200948493 jointly and 0.3132616875 separately.
The new mode rejects it.

## Loss, checkpoints and scope

- Split inputs, labels and masks in the original example order. Reuse the
  same frozen base and factors. Each no-grad prefix output is consumed by
  bounded vocabulary tiles, then released before the next prefix.
- A batch contributes its loss **sum** and active count, not its average.
  Even wholly inactive batches run the prefix and finite vocabulary projection
  checks. Ignore inactive label IDs but reject invalid masks, invalid active
  targets, nonfinite results and an entire split with no active tokens.
  Combine sums with double-precision scalar summation and divide by the total
  active count. Rearranged floating-point evaluation is tolerance-based,
  not bitwise guaranteed across different batch sizes. A near-tie in
  selection can change the chosen step; the example limit is part of the
  exact resume contract. Training and post-update calculations are unchanged.
- Ordinary build selection/early stop consumes those epoch losses and
  exports the selected factors. The validation fixture checks a deliberately
  retained earlier step, same-mode resume after an epoch, frozen base,
  identical selected factor bytes and dense merge/reload.
- `eval_batches` reports actual successful prefix evaluations by epoch stage
  (calls, maximum examples and total examples during this invocation).
  `loss_tiles` retains actual vocabulary row counters. Brief builds also
  report these. A probe reports empty eval counters.
- Only ordinary eager torch-cpu FP32/64 factorized, bounded tied-head
  adapter training is supported. Separate metric, sharded, corpus, study,
  inference and final held-out scoring paths are not batched by this flag.
  The ordinary standalone workflow holdout remains dense. The later separate
  [selected adapter score](Selected_Adapter_Holdout.md) may use these limits. The training
  batch, full input dataset storage, base weights, optimizer state and
  library workspace are not capped by the example limit. No full-size
  pretrained weight, measured process peak, CUDA or device-fit claim.

Evidence: [native synthetic receipt](../examples/qwen35-text/evidence/batched-eval-receipt.json).
