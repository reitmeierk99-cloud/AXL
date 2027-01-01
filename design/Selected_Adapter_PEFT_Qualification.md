# Selected LoRA factors: independent Qwen text-model runtime qualification

Historical verification step, before the optional [scoped public PEFT package](Selected_Adapter_PEFT_Package.md). The original receipt remains historical; the current test now exercises the public packaging path.

This is a **verification fixture**, not a production exporter to a PEFT folder.
The existing public `axl export-adapter` command and manifest are unchanged.
It is not a demonstration of loading the actual pretrained 4B weights or of
GPU memory fit. No external downloads are needed during execution.

## Reproduction

Prepare pinned reference dependencies with connectivity once using the
`qwen-peft-reference` extra (`transformers==5.3.0`, `safetensors==0.8.0`,
`numpy==2.5.5`, `peft==0.18.1`) and the pinned CPU Torch environment used by
the core suite. Then run offline:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONPATH=verification:tests:. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m unittest test_selected_peft_runtime -v
```

The test creates a reduced-width, 32-block Qwen-shaped fixture using the
existing mixed-storage recipe, chooses validation step 3 of 6, and runs
actual public export. The held-out file intentionally does not exist. The
original imported source shard contains precisely the BF16-rounded frozen
matrix/embedding values the AXL recipe consumes; reference execution is FP32
on CPU. Independent Safetensors reads load the original external source
shard and the exported factors. The reference model is instantiated directly
as `Qwen3_5ForCausalLM`, not downloaded. A strict state dictionary load and
tied head identity check precede the fixed-token baseline comparison.

## Namespace and factor binding

The original conditional-generation mapping begins
`model.language_model.layers.*`; the text-only Transformers model uses
`model.layers.*`. The fixture enumerates all five mapped module names
explicitly (one linear-attention QKV, plus query and value in full-attention
blocks 3 and 31). It checks an exact bijection, raw base tensor digests,
shapes, and factor hashes against the AXL manifest. No broad suffix rules,
automatic namespace rewrite, or shape-only guessed bindings. The source
`A.T`, `B.T` tensors are already in external linear layout; no second
transpose on loading. The temporary PEFT package names each factor with
`base_model.model.` followed by the verified text-model module path and
`.lora_A.weight` / `.lora_B.weight`, and explicitly sets rank 4, alpha 8,
scale 2, zero dropout and no bias changes. PEFT's actual local
`PeftModel.from_pretrained` loads this **test-only** package. Confirm all
and only the five target layers were adapted, with exact ten loaded factors
and scaling. Canonical reconstruction from the original exported factors
must match the independently checked selected checkpoint factor digest.

## Acceptance

Baseline logits must match AXL before binding. Enabled logits and their
nonzero changes relative to baseline must match AXL's selected adapter;
disabling the peer adapter restores exact original peer logits, reenabling
restores exact adapted peer logits. Compare every position and vocabulary
entry for fixed batch and long synthetic token probes, not just the argmax.
All 426 frozen reference tensors and tied embedding must remain identical;
source/base/adapter/checkpoint/export artifacts remain unchanged.

See [receipt](../examples/qwen35-text/evidence/selected-peft-runtime-receipt.json)
for observed versions and numerical errors. The verified scope is only a
local explicit five-target fixture on CPU, with FP32 peer computation.
No claim of a generic PEFT converter, direct loading of the AXL export
folder, full Qwen conditional-generation wrapper, tokenizer/cache parity
for the adapted model, GGUF, pretrained-model quality or physical GPU fit.
