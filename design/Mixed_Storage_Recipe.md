# Candidate 0.45: Opt-in mixed frozen storage for ordinary CPU recipes

This is a narrow native AXL `build` path on `torch-cpu`, with
`runtime cpu f32`. It combines the checked [mixed prefix and tied loss](Native_Mixed_Loss.md)
with ordinary dataset training, checkpoint/resume and validation selection.
It is not CUDA support, BF16 arithmetic, or a claim of pretrained model fit.

## Authoring

Use a declared adapter recipe with a verified packed `.axlw` `from_model`,
ordinary `axl-dataset-1` training and validation, and the sole tied-head
masked CE loss. The expected source must actually store BF16 for each
explicitly retained matrix and the tied embedding. No automatic rounding.
For example, a policy file can be:

```json
{
  "format": "axl-mixed-storage-1",
  "projections": ["p.l0.qkv", "p.l3.q", "p.l3.v"],
  "projection_tile": 256,
  "gather_rows": 16,
  "loss_rows": 16,
  "vocab_tile": 256,
  "eval_examples": 1
}
```

The example paths are only for a compatible graph; specify the actual
frozen matrix paths and positive tile limits. The Qwen-shaped
[200-path example](../examples/qwen35-text/mixed-storage.example.json)
is an explicit candidate policy, not a tuned full-model memory budget.
Other frozen leaves stay eager FP32; LoRA factors and optimizer math FP32.

```sh
axl build text.axl --recipe adapt --mixed-storage policy.json --adapter-out trained.json --checkpoint run.ck
axl build text.axl --recipe adapt --mixed-storage policy.json --adapter-out resumed.json --checkpoint resumed.ck --resume run.ck
```

Use the same policy contents, source, model and dataset for resume. The
canonical signature records `mixed-loss-v1`, sorted explicit projections,
all five positive limits, and the logical base content hash. Mode or
tile changes reject rather than silently fall back. This is a separate
execution option; do not combine it with `--factorized-lora`,
`--bounded-loss-rows`, `--bounded-eval-examples`, or `--stream-text`.
The mixed `probe` command uses a separate bounded observer (see below).
Separate metric, study, sharded or
corpus input, direct `from_weights` and other precision/backend are
unsupported. The declared final test split, if any, is not used to
select or train. After a completed run with validation-loss selection,
`score-adapter` accepts the exact same mixed storage policy; see
[final test scoring](Selected_Adapter_Holdout.md).

## Identity, bounded storage and output

The packed reader verifies tensor byte checksums, metadata and layout.
The checked mixed plan binds all actual leaves exactly once at their
required storage dtypes and shares those tensors across train and
validation; no prior eager FP32 copy of retained leaves. The normal
binder remains strict for default routes. The canonical logical FP32
base key uses bounded chunk conversion (at most 1 MiB of FP32 per
piece), compatible with ordinary dense adapter reload, not a different
hash of BF16 storage bytes. The trainer snapshots identity and version
counters without cloning frozen weights, verifies every expected leaf
when checkpointing and recomputes the bound logical base key before
export. This is a frozen-state check, not a process or device peak
measurement. Artifacts use the existing standard adapter format;
validation-selected factor identity comes from checkpoint selection
state, not a caller's digest. Existing eager `predict` and `merge` can
consume the adapter, and may require much more memory than mixed training.

Reports include `loss_execution`, per-stage `loss_tiles` (including
actual tied head cast and projected rows), `eval_batches`, and
`mixed_storage` actual resident base bytes, BF16/FP32 leaf counts,
canonical base content digest, frozen result and unverified device fit.
Default eager and factorized routes retain their existing signatures.

## Verification

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest discover -s tests -p test_mixed_recipe.py -v
```

The [receipt](../examples/qwen35-text/evidence/mixed-recipe-receipt.json) records the executed fixture. The test creates a tiny synthetic Qwen-shaped 32-block packed base, with
selected source leaves explicitly stored BF16. Eager and mixed operate
on identical stored rounding. The actual build uses five rank-4 LoRA
targets, 5 train / 3 validation examples, six updates over two epochs,
batch size 2, with the first two validation examples entirely inactive.
The policy uses projection/gather/loss/vocab/evaluation tiles 5/3/3/7/1
for this fixture. All per-update losses, gradients and factor weights
and epoch losses match the FP32 reference within atol 2e-6 / rtol 2e-5.
Selection with min_delta 1 and patience 1 exports step 3, not the
last optimizer state at step 6; fresh JSON-checkpoint resume after step 2 is byte-exact
for both checkpoint and adapter, and changed/missing policy rejects.
Standard eager prediction of the mixed-trained adapter and dense control
agree within tolerance; the ordinary dense merge reload is exact for
that same adapter. Source/packed file unchanged. The actual bind requests
BF16 for 201 retained leaves and FP32 for 225 other leaves, with no
BF16 source widened during loading; mixed unique bound base bytes
212,512 vs 394,112 eager (not peak RAM). The canonical logical hash also
matches the eager hash over a noncontiguous table spanning multiple
1 MiB chunks. Missing or mutated frozen leaves reject. No pretrained or physical GPU qualification.

## Binary checkpoint qualification

Use `--checkpoint RUN.axlc` to save the existing checksummed binary fit
checkpoint instead of JSON; pass that file to `--resume`, `probe --resume`
or `score-adapter --checkpoint` with the identical mixed policy. On the
reduced 32-block fixture, the actual binary checkpoint after step 2 has
exactly the same decoded parameters, nonzero AdamW moments, signature,
cursor and selection state as JSON. A fresh binary resume produces the
same complete decoded step 6 checkpoint and byte-identical selected step 3
adapter as uninterrupted JSON training. Binary and JSON resumed probes
and final selected holdout reports are identical (5 active test tokens,
loss 3.81268310546875). Both input checkpoints and packed base are unchanged.
Corrupt factor bytes and changed checksum-bound metadata in otherwise
valid ZIP archives reject, as does a changed resume policy. The binary
files in this fixture are 47,459 bytes at step 2 and 62,077 at completion,
compared with 116,820 and 152,892 bytes for JSON. These are observed file
sizes, not estimates of RAM usage or ZIP byte reproducibility. No
checkpoint format or runtime change was needed for this qualification.
[Receipt](../examples/qwen35-text/evidence/mixed-binary-checkpoint-receipt.json).

## Bounded one-update probe

```sh
axl probe text.axl --recipe adapt --mixed-storage policy.json --resume run.ck
```

Omit resume to probe from the initial factors. This uses the actual mixed
recipe and executes one optimizer update in memory. No checkpoint or adapter
is published. Unlike the ordinary observer, the mixed observer clones only
selected factors and hashes all other leaves in bounded raw-byte chunks
(at most 1 MiB per chunk). It records exact path/shape/dtype/device coverage,
raw frozen digests and factor digests before and after; the trainer also
checks the frozen binding identity/version and canonical logical base key
before returning early. A no-change update is not a passing mixed probe.
Samples report shape/dtype/device, not token or label contents. Loss values
remain scoped to the last microbatch. The synthetic resume probe matches
actual step 3 optimizer checkpoint factors exactly, not a selected export;
all ten factors changed and all 426 frozen leaves remained unchanged with
zero frozen snapshot bytes. Missing leaf, mutation (including a data alias),
changed policy and no-op controls reject or fail. [Receipt](../examples/qwen35-text/evidence/mixed-probe-receipt.json).

Actual pinned Qwen weights, forward/logits parity, GPU placement and allocator
peaks remain separate gates.
