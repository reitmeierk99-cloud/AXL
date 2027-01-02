# Scoped Qwen3.5 text-only merged Safetensors package (0.45 candidate)

After completing a mixed-storage CPU f32 adapter recipe with validation loss
selection, export the selected factors and optionally a merged weight file:

```sh
python -m axl export-adapter text.axl --recipe adapt --model base.axlw --checkpoint run.axlc --adapter adapted.json --mixed-storage policy.json --merged-qwen-text map.json --out new-package
```

The map is an explicit inventory-pinned JSON object. Use the exact selected
paths and matching external module names from the ordinary factor export.

```json
{
  "format": "axl-merged-qwen-text-1",
  "base_inventory_digest": "<verified base_inventory_digest>",
  "targets": {
    "p.l0.qkv": "model.layers.0.linear_attn.in_proj_qkv",
    "p.l3.q": "model.layers.3.self_attn.q_proj",
    "p.l3.v": "model.layers.3.self_attn.v_proj",
    "p.l31.q": "model.layers.31.self_attn.q_proj",
    "p.l31.v": "model.layers.31.self_attn.v_proj"
  },
  "tile_rows": 256,
  "copy_bytes": 1048576
}
```

This example lists the reduced fixture's targets. The ordinary adapter files
are unchanged; the optional package adds `merged/model.safetensors` and
`merged-manifest.json` with the source, selected checkpoint, source inventory,
target map, rank/alpha/scale, output SHA-256, and observed tile metrics.
The map is limited to one million bytes, row bounds 1–4096, raw-copy
bounds 1 byte–8 MiB, with an independent eight-MiB FP32 output tile
ceiling. The single file's serialized header is limited to 16 MiB.

The exporter uses the same checked selected factors and packed `.axlw` base
as the ordinary export, not the original external source shards. Require
the exact declared Qwen text namespace, complete binding inventory, frozen
tied input/output embedding proven by the mixed loss plan, no duplicate
physical head or declared external alias, and exact ordinary linear module
target mapping. Keep unadapted BF16/F32 bytes unchanged and emit adapted
matrices as F32 using row-tiled `W += (alpha/rank) * B @ A` in external
out-by-in layout. Hash source bytes against provenance, validate and hash the
staged payload in bounded reads, and recheck the frozen base before
publication. The destination must be new. No test split is read.

Without `local_text_assets`, the optional package remains **weights only**.
To stage a caller-pinned local text package, add the following optional object
to the same map:

```json
"local_text_assets": {
  "source_config_sha256": "<SHA-256 of the config declared in AXL source>",
  "tokenizer.json": "<SHA-256>",
  "tokenizer_config.json": "<SHA-256>"
}
```

Place the two ordinary tokenizer JSON files beside the map. The configuration
must already be a hash-pinned asset consumed by the checked AXL source; its
text section, declared dimensions, layer pattern, tied embedding, and selected
architecture invariants are checked. The staged `config.json` describes the
text-only causal LM, with F32 load dtype to avoid silently rounding adapted
F32 projections. The two tokenizer files are copied byte-for-byte from their
pins. This opt-in requires the local optional `qwen-reference` dependencies,
validates the vocabulary bounds and special token identities, rejects
metadata that introduces/remaps tokens by default or names external files/custom
dispatch, and does not download a tokenizer or execute custom code. Explicit
metadata-only additions are described below. The text config and tokenizer
metadata are each capped at 1 MiB; tokenizer definition is capped at 32 MiB.
The result records all staged asset hashes, token vocabulary size and maximum
ID, and source config pin. It does not assert semantic identity of a
caller-supplied tokenizer to the original training tokenizer. The original full pinned Qwen 4B text configuration uses EOS ID
248044 (`<|endoftext|>`) while its tokenizer config names `<|im_end|>`
(ID 248046). Without a policy the exporter still rejects that mismatch.
To explicitly select both verified stop identities, nest this object in
`local_text_assets` (IDs shown for the pinned *full-size* metadata):

```json
"stop_policy": {
  "format": "axl-caller-stop-policy-1",
  "source_eos_token_id": 248044,
  "tokenizer_eos_token_id": 248046,
  "pad_token_id": 248044,
  "eos_token_ids": [248046, 248044]
}
```

The caller supplies all IDs, grounded in the pinned config and tokenizer.
The unique stop ID set must exactly equal the two EOS identities (one ID if
they coincide), and pad must match the pinned tokenizer, and source pad if
specified. Unknown/duplicate/missing IDs and extra settings fail closed.
Config EOS and both tokenizer files stay unchanged. The exporter generates
`generation_config.json` containing only the explicitly selected stop IDs and
pad ID, records its SHA-256 and the caller policy, and does not infer other
sampling settings. This is not a publisher default: the matching 4B
[community proposal](https://huggingface.co/Qwen/Qwen3.5-4B/discussions/8)
was not merged into the pinned revision. Fresh Transformers loading in the
reduced synthetic test used the staged policy without overriding its stop IDs.
Controlled emitted tokens tested each stop ID separately and the length cap,
with both stop IDs already present in the prompt. Cached and uncached outputs
agreed on generated-only first-stop positions and completion causes. This
qualifies stopping behavior, not a learned tendency to emit an EOS or batch
padding behavior.

The actual vendor tokenizer definition has 248,070 token mappings; its
pinned metadata declares seven additional audio/TTS special tokens. The
exporter rejects any such extension by default. For an explicit caller-pinned
extension, add `tokenizer_metadata_additions` to `local_text_assets`:

```json
"tokenizer_metadata_additions": {
  "format": "axl-tokenizer-metadata-additions-1",
  "tokens": [
    {"id": 248070, "content": "<|audio_start|>", "special": true,
     "normalized": false, "single_word": false, "lstrip": false, "rstrip": false}
  ]
}
```

This example shows the shape of a row, not a complete full-size policy. The
caller must supply **every** metadata-only row in ascending contiguous ID
order after a dense raw vocabulary, with exact matching content and flags.
Unused model embedding IDs are not themselves tokenizer tokens. A gap,
remapping, ordinary token, duplicate, wrong flags or out-of-range addition
fails closed. `tokenizer_vocab_size` and `tokenizer_max_id` describe the
expected loaded mapping, `raw_tokenizer_vocab_size` the original definition,
and the exact policy remains in the manifest. Both pinned JSON files remain
byte-identical unless the separately opted-in dispatch policy below derives
consumer metadata and preserves the original beside it. No arbitrary tokenizer or model code is executed by export.
The synthetic public-CLI test verifies exact mapping and special-token
behavior with a real offline consumer. See the separate published-assets
metadata qualification below; caller-controlled stop policy remains separate.

### Published tokenizer assets: explicit consumer or pinned derived dispatch

`verification/qwen_tokenizer_metadata_gate.py PATH_TO_ASSETS` requires the
exact pinned three publisher files (`tokenizer.json`, `tokenizer_config.json`,
`chat_template.jinja`, revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`);
the checked-in AXL config and index are used for **declared** dimensions and
inventory names, not read weight bytes. The seven exact rows, file digests,
and observed outcomes appear in the [published-tokenizer receipt](../examples/qwen35-text/evidence/pinned-tokenizer-metadata-receipt.json).
The publisher sidecar and embedded template are byte-identical, so no extra
sidecar is needed in the staged package for this pinned revision.

**Do not assume ordinary `AutoTokenizer.from_pretrained` on the text-only
package preserves the publisher tokenizer.** In the pinned Transformers
5.3.0 runtime, the original outer `qwen3_5` config and metadata dispatch to
`TokenizersBackend`; the staged `qwen3_5_text` config dispatches to
`Qwen2Tokenizer`. Although IDs match, the latter changes the pre-tokenizer
regex and decoder, with observed differences on Devanagari and Arabic text.
The explicitly selected built-in `TokenizersBackend.from_pretrained` on the
staged assets, with local files only, instead reproduces the entire actual
publisher backend definition, all 248,077 token mappings, seven new decoder
flags, isolated and in-text tokens, eleven multilingual/whitespace probes,
and four chat-template rendering/token-ID probes. The generic Transformers
Mistral regex warning was observed on staged loads; no regex override was
applied. Explicit loader parity is **not** default AutoTokenizer parity or
an assertion that any arbitrary tokenizer is compatible. The runtime report
continues to mark tokenizer semantic identity unverified. Do not silently
rewrite the pinned metadata or enable the Mistral patch to suppress warnings.
For the pinned outer Qwen3.5 BPE asset, the caller may explicitly opt into
one-field consumer metadata derivation instead, using:

```json
"tokenizer_dispatch": {
  "format": "axl-qwen-tokenizer-dispatch-1",
  "source_class": "Qwen2Tokenizer",
  "consumer_class": "TokenizersBackend",
  "derived_sha256": "e8fa872096acb20ba0365db5568c97308ae72d4cb929aaefb435a2f0916ce014"
}
```

This optional field is nested in `local_text_assets`; the shown digest is
only for the exact pinned 4B publisher metadata. The actual source digest
must still be pinned as `tokenizer_config.json`. The exporter permits only
this built-in class transition when the checked outer config identifies a
Qwen3.5 conditional-generation architecture and the original tokenizer is
BPE with the exact source class. The derived SHA-256 must match canonical
UTF-8 JSON (`sort_keys=True`, two spaces, `ensure_ascii=False`, final newline)
with **only** `tokenizer_class` changed. It retains the original metadata as
`tokenizer_config.source.json`, preserves the unchanged tokenizer definition,
model config and optional generation policy, and records both hashes and the
explicit derivation policy. Missing or wrong digest, scope, class, extra
fields or regex override fail closed. Without the opt-in the original
metadata is copied unchanged.

Reproduce the metadata-only qualification with
`python -m verification.qwen_tokenizer_metadata_gate ASSETS --derive`.
Using the exact publisher files and Transformers 5.3.0 / Tokenizers 0.22.2,
a fresh default `AutoTokenizer` now selected the built-in `TokenizersBackend`
and reproduced the publisher's complete backend JSON, all 248,077 mappings,
seven metadata-only tokens and flags, 11 text probes (including the three
negative-control multilingual failures), four chat-template render/ID probes,
and EOS/pad IDs. The source metadata and all other staged assets remained
unchanged, and the generic regex warning still appeared; no fix was applied.
See [derived dispatch receipt](../examples/qwen35-text/evidence/pinned-tokenizer-dispatch-receipt.json).
A separate synthetic selected mixed CPU public export test checks the actual
consumer load, manifest provenance and atomic rejection. This remains a
scoped offline qualification, not a full-weight, GPU, arbitrary tokenizer,
GGUF or semantic model-quality claim.

No full pretrained weights or device execution were downloaded or tested. The source tensor layout is converted from
`model.language_model.*` to `model.*`, with one physical
`model.embed_tokens.weight` and no `lm_head.weight`. This is deliberately not
a general architecture converter or multimodal export. The PEFT option
remains independent, and both can be requested together.

Only the merge/readback workspace is tiled; checkpoint validation, bound
base, factors, metadata, and backend allocations also require memory. Tile
metrics are not whole-process peak memory or GPU fit proof. The runtime
report marks individual external-load, peak-memory and device-fit
verification false. A synthetic test qualifies the public command with a
packed base imported from two original shards, those shards unavailable
during merging, exact equivalence to the independent merge helper, a fresh
local Transformers 5.3.0 load (actual tied parameter identity), and AXL
reimport. It is not a full pretrained 4B model, quality, GPU, full pretrained tokenizer/cache, or GGUF qualification. A
separate reduced synthetic text package test exercises the local tokenizer
and real Transformers cached and uncached greedy generation; see
`tests/test_selected_local_text_package.py`. The explicit dual-stop policy is tested through `tests/test_selected_stop_policy.py`.
