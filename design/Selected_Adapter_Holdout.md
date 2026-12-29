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
The optional score execution limits do not alter the stored training
signature, run another optimizer step, or change selection. The default
score uses ordinary dense effective weights. The bounded score uses the
checked factorized prefix and tiled vocabulary loss, optionally proven
sample-independent example partitioning. A wholly inactive example batch
still checks finite projections. An entirely inactive test split fails.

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
- Both modes require eager torch-cpu with the original checkpoint environment.
  No heldout generation, task quality or independent generalization claim.
  No streaming dataset, arbitrary adapter, arbitrary loss, shard, CUDA,
  full-size pretrained or device-fit qualification. The whole input split
  remains resident; only the vocabulary tiles and optional prefix example
  batch are bounded. Score output is JSON on stdout; no artifact is modified.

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
