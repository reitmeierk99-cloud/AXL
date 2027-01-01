# Scoped Qwen3.5 text-only PEFT package (0.45 candidate)

The ordinary selected-factor interchange remains unchanged. Optionally
export a second, directly loadable PEFT directory for the Qwen3.5 **text-only**
linear-module naming convention. The existing packed-base verification,
completed validation-selection check, policy and training/validation
fingerprints still apply. The exporter does not load or download a peer model,
score the reserved test set, or certify an arbitrary model's compatibility.

## Usage

First export normally, inspect `adapter-manifest.json`, and retain the
trusted base and completed checkpoint. Construct an explicit JSON map, using
the exact base inventory digest and all selected target names from the
manifest. Example for the reduced fixture (the digest below must come from
your actual verified manifest):

```json
{
  "format": "axl-peft-qwen-text-1",
  "base_inventory_digest": "<verified base_inventory_digest>",
  "targets": {
    "p.l0.qkv": "model.layers.0.linear_attn.in_proj_qkv",
    "p.l3.q": "model.layers.3.self_attn.q_proj",
    "p.l3.v": "model.layers.3.self_attn.v_proj",
    "p.l31.q": "model.layers.31.self_attn.q_proj",
    "p.l31.v": "model.layers.31.self_attn.v_proj"
  }
}
```

```sh
python -m axl export-adapter text.axl --recipe adapt --model base.axlw --checkpoint run.axlc --adapter adapted.json --mixed-storage policy.json --peft-qwen-text map.json --out new-package
```

All normal artifacts at the destination root retain their original
format/bytes. Additional files:

- `peft/adapter_model.safetensors`: the selected F32 factors in PEFT's
  `base_model.model.<exact-module>.lora_A.weight` and
  `base_model.model.<exact-module>.lora_B.weight` layout, metadata format `pt`.
- `peft/adapter_config.json`: ordinary LORA, CAUSAL_LM, scale alpha/rank,
  no bias, zero dropout, no rank-stabilized LoRA or DoRA, inference mode.
  Base path and revision intentionally unset: no implicit download or
  substitution of an unrelated public base.
- `peft-manifest.json`: package hashes, source and packed base identities,
  selected step/factor and checkpoint identity, ranks/scales, explicit map,
  scoped reference versions and unverified individual artifact runtime flag.

## Verification and restrictions

The map is a complete bijection keyed by selected AXL paths. Only untied
transposed linear projections from the declared
`model.language_model.layers.<index>.<projection>.weight` namespace are
accepted; the exact target must be the matching `model.layers.<index>.<projection>`
in the Qwen3.5 text-only architecture. No broad suffix match, arbitrary
architecture rename, shape-based guess, extra key, or caller regex.
PEFT 0.18.1's list matcher also permits dot-suffix matches
([source](https://github.com/huggingface/peft/blob/v0.18.1/src/peft/tuners/tuners_utils.py#L1519-L1528)).
Construct one escaped alternation string from checked names so the
[string full-match behavior](https://github.com/huggingface/peft/blob/v0.18.1/src/peft/utils/other.py#L1263-L1268)
rejects prepended shadows, similar layer numbers and nonliteral dots.
Invalid maps fail without publishing a directory; existing output is never
overwritten. Stage and reread each factor/config, recheck the original
frozen base, then publish the ordinary export and package together.

Before using the package, independently check the compatible original text
base's exact source inventory, tensor contents/shape and base identity from
the sidecars; this is not a signed proof against maliciously rewritten
inputs. A PEFT loader does not automatically enforce AXL's provenance.
The attached peer must use the corresponding model graph and original
weights, not merely the same tensor shapes. The synthetic fixture's peer is
constructed from the reduced source tensors, not a downloaded pretrained
checkpoint. In the pinned reference test, verify baseline logits before
binding, actual loaded modules precisely equal the map, each factor and
scaling exactly match, enabled deltas agree with AXL, disabled and reenabled
outputs are exact, the tied head and all original frozen tensors remain
unchanged, and a real shadow linear module stays unadapted. No cache,
tokenizer, true pretrained 4B, GPU, model quality, merged weights or GGUF
qualification follows from this package.

Reproduce offline with the optional `qwen-peft-reference` extra, as in
[the previous fixture design](Selected_Adapter_PEFT_Qualification.md):

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONPATH=verification:tests:. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m unittest test_selected_peft_runtime -v
```

[Observed public package receipt](../examples/qwen35-text/evidence/selected-peft-package-receipt.json).
