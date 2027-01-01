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
metadata that introduces/remaps tokens or names external files/custom
dispatch, and does not download a tokenizer or execute custom code. The text config and tokenizer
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
pinned metadata declares seven additional audio/TTS special tokens. A local
Transformers 5.3.0 tokenizer-only load added exactly these seven at IDs
248070–248076 without changing an existing ID. The current strict exporter
still rejects these metadata additions. Thus the above full-size IDs
illustrate the caller policy, not a verified complete export of the vendor
assets. See the stop-policy evidence receipt for the metadata-only diagnostic.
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
