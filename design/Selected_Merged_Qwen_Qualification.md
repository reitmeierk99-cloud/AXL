# Selected Qwen text merged weights: bounded CPU qualification (0.45 candidate)

This is an **offline verification experiment**, not a new public export
command or a claim of full pretrained model/device fit. It checks the
next deployment step after the selected-factor Safetensors and PEFT
package: a plain, merged text-only Safetensors artifact that can load
without adapter injection.

## Preconditions and layout

The reduced-width 32-block Qwen3.5 fixture actually completes six mixed
storage training updates and selects step three on validation. The
reserved test path is deliberately nonexistent. Independently read the
packed-base provenance and the completed checkpoint's selected factor
digest, then run the public validated `export-adapter` path. The
verification helper receives those independent identities, the source
shard and exported selected factors; it rejects stale identities, unexpected
keys, shapes, dtypes, source/factor digests and incompatible scale. The
helper is deliberately restricted to the single-shard text-only fixture,
not a production security boundary or generic model converter.

- Map the exact `model.language_model.` source namespace to
  `model.` in the text causal LM checkpoint. Only explicit selected,
  ordinary untied linear projection weights are adapted.
- Stream untouched BF16 or F32 tensor bytes in bounded read chunks and
  hash the bytes against the trusted inventory. Keep their dtypes.
- For each adapted matrix, read at most the requested number of output
  rows, cast to FP32, and perform the in-place tile update
  `W_tile += (alpha / rank) * (B_tile @ A)` using the exported external
  out-by-in weight and factor convention. Emit adapted matrices as F32
  rather than rounding the selected delta away into BF16. Full dense
  base or dense delta matrices are not formed by the merge loop. Check
  finite output and the original tensor digest before publication.
- Emit one `model.safetensors` with format metadata `pt`. Check
  descriptors, stage and publish with a no-overwrite, same-filesystem
  hard link. The independent test reads back all bytes. This experimental
  helper is not designed for multi-shard, cross-volume or arbitrary
  hostile checkpoint files.

The tied input embedding/output head is stored physically only once:
`model.embed_tokens.weight`. **Do not write a second
`lm_head.weight`, even if its bytes are equal.** The pinned Transformers
5.3.0 [tie logic](https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/modeling_utils.py#L2326-L2363)
can leave two supplied physical parameters untied. Require the original
text config to tie weights and observe actual Python parameter identity
after an unmodified fresh local `from_pretrained`; do not manually retie
after loading to make a test pass. The loader must report no missing,
unexpected, mismatched or erroneous keys. Missing embedding and equal
duplicate head are both rejected by the helper.

## Evidence and limitations

Independently read the original and merged local files with Safetensors,
compare all 421 untouched tensors exactly and five adapted matrices
against the dense reference calculation (the reduced fixture alone).
Load the actual text reference with Transformers 5.3.0, FP32 execution,
without PEFT, and inspect the input/output embedding parameter identity.
Separately reimport the exact same artifact bytes through AXL's
`import-weights` using a copied source with the explicit text-only
namespace, preserving its original pinned dimension config. Compare
both reloads to the original AXL selected-adapter prediction on two
fixed synthetic probes, including the long prompt through all 32 blocks.
Verify the nonzero selected effect, source and checkpoint immutability,
an unopened reserved split and rejection of changed source/factor bytes,
stale selection and existing output.

The loop's observed read and output-tile sizes are not process RSS or
peak allocator figures. Factors, metadata, Python buffers, conversion
and GEMM workspaces also cost memory; the test's independent reference
loads complete *reduced* tensors. Production integration must prove
bounded metadata, memory budgeting, multi-shard coverage and caller
mapping/selection provenance through the public CLI. No actual original
Qwen3.5-4B weight bytes, quality, GPU fit, cache, tokenizer, GGUF, or
deployment throughput claims follow.

Run in the exact optional qwen-reference environment:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=verification:tests:. \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m unittest test_selected_merged_qwen -v
```

[Observed reduced-fixture receipt](../examples/qwen35-text/evidence/selected-merged-qwen-receipt.json).
