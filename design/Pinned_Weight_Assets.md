# Candidate 0.45: verify pinned weight files before import

The Qwen3.5-4B graph and tokenizer already use the official revision
`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. This step adds a read-only
byte-identity check for its index and two complete shards. It does not
download, import, train or export a model.

## Usage

From the repository root, with a local directory containing the exact
index and shards (not a live, changing download):

```text
python -m axl verify-weight-files examples/qwen35-text/weights.expected.json --directory LOCAL_WEIGHT_FOLDER
```

No PyTorch or network is needed. The command checks the manifest's
format, model/revision label, exact local index hash and all named shard
hashes. The matched index's weight-map shard set must equal the manifest
shard set. SHA-256 reads shard contents in 1 MiB blocks; JSON metadata is
bounded to 16 MiB. Duplicate JSON keys, unsafe names and case collisions
are rejected. Files resolving outside the selected directory (including
external symlinks) are not read. A manifest is an expected-value input,
not a signed publisher attestation.

The JSON report contains expected/actual hashes, byte counts and status
for each file. Exit 0 requires every file to match and the index to agree
with the manifest. Missing, unreadable, outside-directory, nonregular,
oversize metadata or mismatched files produce exit 1 and unverified
status; invalid manifests or a matched index with a conflicting shard
set produce a structured error. This read-only check is not a lock or
persistent guarantee against modifications after verification. The
existing importer is separate: keep the source directory stable and
rerun this check before importing.

## Exact provenance

The checked-in `weights.expected.json` has the existing index SHA-256
and the publisher's two shard SHA-256 values shown below. The shard
pages are bound to the same immutable revision, not the moving main
branch.

- [Shard 1](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/model.safetensors-00001-of-00002.safetensors)
- [Shard 2](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/model.safetensors-00002-of-00002.safetensors)
- [Index](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/model.safetensors.index.json)

Actual upstream weights were not acquired. The real repository index
matched its recorded digest, while both shards were absent. Therefore
the real check exited 1, with no tensor-layout or execution qualification.
The positive case used only synthetic local bytes, including a shard
larger than one read block. It is a byte-check test, not Safetensors
layout validation.

## Subsequent gates (not yet qualified)

1. Verify actual local shard bytes and run the existing bounded
   `import-weights --plan` on the stable, complete checkpoint. Validate
   all exact selected text tensor shapes. The graph uses its 426 mapped
   text tensors, tied embeddings and 32 independent blocks. Vision and
   multi-token prediction are excluded.
2. Compare real pretrained FP32 CPU logits on fixed, unpadded IDs
   against a pinned eager reference. Report numerical deviations and
   greedy IDs; the tiny synthetic fixture does not prove this.
3. Independently qualify chat-template rendering, CUDA numeric parity,
   and a measured lower-precision adapter training budget. From the
   verified 4,205,751,296 independent text parameters, weight-only
   arithmetic is 15.668 GiB at FP32 or 7.834 GiB at BF16. A 16 GiB GPU
   would have only about 340 MiB left after ideal FP32 text weight
   allocation, before activations, gradients, workspace, cache, or
   allocator overhead. Neither this estimate nor a bounded import
   proves executable or trainable device fit.
4. Evaluate held-out behavior and qualify Safetensors/GGUF reload
   separately. No runtime support, API, model format or AXL source
   grammar has been expanded by this byte-check command.
