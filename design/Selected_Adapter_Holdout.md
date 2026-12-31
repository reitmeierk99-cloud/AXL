# Checkpoint-selected adapter holdout (candidate 0.45)

The ordinary standalone workflow final score is unchanged. For the narrow
packed-base LoRA path, use a separate read-only command after completing model
selection on validation loss. Reserve a distinct `test` file in the ordinary
`axl-dataset-1` manifest before training. Its records must not be used to choose
the model or training settings.

```json
{"format":"axl-dataset-1","train":"train.json","validation":"validation.json","test":"test.json"}
```

```sh
python -m axl build text.axl --recipe adapt --factorized-lora --bounded-loss-rows 16 --bounded-eval-examples 2 --checkpoint run.ck --adapter-out adapted.json
python -m axl score-adapter text.axl --recipe adapt --model base.axlw --checkpoint run.ck --adapter adapted.json
python -m axl score-adapter text.axl --recipe adapt --model base.axlw --checkpoint run.ck --adapter adapted.json --bounded-loss-rows 16 --bounded-eval-examples 2
```

The declared recipe must use `from_model` with a packed base, ordinary
unsharded non-corpus data, a tied frozen input/output embedding, sole masked
cross entropy and `select min loss`, without a separate metric. The
checkpoint must be complete or stopped by its declared validation selection.
The ordinary dense or bounded score execution limits do not alter the
stored training signature, run another optimizer step, or change selection. The default
score uses ordinary dense effective weights. The bounded score uses the
checked factorized prefix and tiled vocabulary loss, optionally proven
sample-independent example partitioning. A wholly inactive example batch
still checks finite projections. An entirely inactive test split fails.

## Mixed-storage checkpoint scoring

For a completed CPU f32 mixed-storage build, use the same explicit
`axl-mixed-storage-1` JSON policy, not the ordinary score flags:

```sh
python -m axl build text.axl --recipe adapt --mixed-storage policy.json --checkpoint run.ck --adapter-out adapted.json
python -m axl score-adapter text.axl --recipe adapt --model base.axlw --checkpoint run.ck --adapter adapted.json --mixed-storage policy.json
```

The scorer requires the checkpoint's exact mixed loss signature and
factorized execution mode, the canonical logical packed-base digest
recorded by both the checkpoint and adapter, and original train/validation
data fingerprints. The selected step and factors come from reconstructed
validation selection, not the latest optimizer state. Verify selection
and actual mixed base before reading reserved test values. The original
stored BF16 leaves are bound once without a full eager FP32 copy. Recheck
the identity/version and bounded logical base hash before reporting.
The existing mixed loss pools active token numerators/counts across the
policy's evaluation batches; inactive batches still project and check
their rows. Resident base bytes, projection counters, loss tiles and
evaluation calls are reported. Actual materialization counts are verified
by the synthetic acceptance test.
No optimizer update, test-driven selection, silent fallback, policy
change or separate bounded flags. Mixed probes are a separate command,
not part of scoring. The same checkpoint and
adapter are read-only. Actual peak memory, pretrained weights, GPU fit
and independent generalization remain unverified.

## Provenance and exact scope

- Supply the trusted training checkpoint separately from the adapter.
  The command validates checksummed artifacts, checked source and recipe,
  runtime environment, base metadata and adapter contract, the original
  training/validation split fingerprints and reconstructed selection history.
  The selected step and exact canonical factor digest must match the
  checkpoint's selected weights, not its final optimizer parameters.
  A same-base compatible adapter from another step is rejected before score.
- The packed loader checks tensor bytes and shape metadata; the adapter
  content binding is checked against the actual bound base tensors. The score
  records the source, base, checkpoint, adapter, selected factor,
  train/validation/test payload digests, training/selected step, active token
  count, loss and actual bounded projection and prefix-call counters.
- The score compares split identities, not semantic content independence:
  distinct row IDs do not prove that examples are novel or deduplicated.
  A caller must preserve the trusted checkpoint separately. Matching
  self-checksummed files are not a cryptographic signature, independently
  authenticated proof of a training event, or an unforgeable attestation.
- All modes require torch-cpu with the original checkpoint environment;
  mixed scoring binds retained BF16 leaves rather than eagerly widening them.
  No heldout generation, task quality or independent generalization claim.
  No streaming dataset, arbitrary adapter, arbitrary loss, shard, CUDA,
  full-size pretrained or device-fit qualification. The whole input split
  remains resident. The bounded routes limit vocabulary tiles and optional
  prefix example batches; mixed storage additionally bounds frozen
  projection casts. Score output is JSON on stdout; no artifact is modified.

## Reproduce the synthetic acceptance test

```sh
PYTHONPATH=tests:. python -B -m unittest test_selected_holdout
```

The fixture has 32 reduced-width synthetic blocks and a 43-token vocabulary.
It trains six updates but retains selected step three. Three reserved
examples contain five active tokens; the first two are entirely masked.
The test compares dense and bounded score on the same selected export,
checks the actual projection and batch counts, rejects a compatible
last-step export even when its step is relabeled, rejects a paused
checkpoint, and shows that changing only the test targets leaves the
training checkpoint and adapter byte-identical but changes heldout loss.
It also rejects changed training content, overlapping IDs, invalid masks,
invalid active labels and an empty active split. See
[receipt](../examples/qwen35-text/evidence/selected-holdout-receipt.json).


### Mixed-storage acceptance

```sh
PYTHONPATH=tests:. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest test_mixed_recipe.MixedRecipeTests.test_mixed_checkpoint_selected_holdout_is_bound_and_read_only
```

The 32-block reduced-width fixture trains with the mixed policy and
retains validation-selected step 3 of 6. On the same selected factors
and packed source bytes, mixed test loss 3.81268310546875 matches the
independent eager FP32 reference 3.812683582305908 within atol 2e-6 /
rtol 2e-5. All 426 materializations are observed; 201 retained BF16
leaves remain BF16, and the 225 other leaves are FP32. Three test
examples include two entirely inactive examples; all 18 token rows
are projected and only five active tokens scored. Changing only
reserved labels changes loss, while a fresh build reproduces the
selected adapter and checkpoint byte-for-byte. A relabeled later-step
adapter and an incorrect logical base digest fail before reading
the test split; mismatched policy, changed train data, paused training,
overlap and an all-inactive split fail closed. The base is unchanged.
See the [synthetic receipt](../examples/qwen35-text/evidence/mixed-selected-holdout-receipt.json).
