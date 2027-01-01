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

The optional package is **weights only**, not a self-contained pretrained
model. Supply a separately verified compatible Qwen3.5 text-only config with
`tie_word_embeddings=true` and exactly matching dimensions, and the original
compatible tokenizer if using text rather than IDs. Neither is synthesized
nor downloaded. The source tensor layout is converted from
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
reimport. It is not a full pretrained 4B model, quality, GPU, tokenizer,
cache, or GGUF qualification.
