# Checkpoint-selected LoRA Safetensors export (0.45 candidate)

Use a completed, validation-selected, ordinary packed-base mixed CPU f32
adapter run. Keep the original train/validation data and exact policy, base,
adapter and trusted checkpoint. A separate reserved test split is optional
for export; it is never read or scored by this command.

```sh
python -m axl export-adapter text.axl --recipe adapt --model base.axlw --checkpoint run.axlc --adapter adapted.json --mixed-storage policy.json --out exported-adapter
```

The destination must be a new directory. Output contains
`adapter.safetensors` (F32 *factor tensors only*) and
`adapter-manifest.json` (format `axl-selected-lora-safetensors-1`).
The manifest explicitly maps each AXL matrix to the source external weight
name, source shape, transform and raw source weight digest, and names the
corresponding factor tensor keys, shapes and hashes. It specifies alpha,
rank, scale, source/base/inventory/checkpoint/adapter/selection digests,
train/validation fingerprints, original mixed policy signature,
training/selected step, environment and SHA-256 of the Safetensors file.

## Layout and limits

AXL uses a matrix `W[in,out]` on the right and factors `A[in,r]` and
`B[r,out]`. Its declared import mapping for an ordinary external linear
weight is a transpose of `Wexternal[out,in]`. For an external base key
`module.weight`, this command exports:

- `module.lora_A.weight = A.T` (`[r,in]`)
- `module.lora_B.weight = B.T` (`[out,r]`)
- External effective weight `Wexternal + (alpha/rank)*(Bexternal @ Aexternal)`

No automatic layout inference or scale folding. Only untied transposed
linear weight mappings with matching packed source provenance are supported.
An identity mapping, tied target, missing mapping, duplicate key or
incompatible shape fails closed, not a guessed conversion.

This is a Safetensors factor exchange with an AXL provenance sidecar,
**not** an automatically loadable PEFT/Hugging Face adapter directory.
Names follow the explicit imported source mapping; no automatic prefix
rewriting, PEFT config or architecture mapping for a particular runtime.
A third-party integration needs to use the manifest's exact scale,
source layout, module bindings and compatible original base. A container
reader alone does not verify third-party model execution. The separate
[PEFT runtime qualification](Selected_Adapter_PEFT_Qualification.md) verifies
explicit mapping and actual local loader execution on a reduced synthetic
Qwen text model; it does not make this ordinary output a directly loadable PEFT folder. For a compatible text-only base, the optional [scoped PEFT package](Selected_Adapter_PEFT_Package.md) writes a separate peer directory without changing this format.

The completed checkpoint's validation selection is reconstructed from
its checked recipe/history. Training and validation source digests and
actual logical packed-base identity must match the checkpoint and the
adapter; the factor digest must match selected weights, not the latest
optimizer parameters even if relabeled. This shares the selection
preflight with `score-adapter`, but does not read or score held-out values.
The checkpoint must be trusted; self-checksummed files are not signatures.

The base is bound under the existing mixed policy, with retained BF16
leaves and canonical FP32 content hashing in bounded chunks. Only the
adapter factors are transposed/materialized for export; no full dense
delta or merged base is produced. Existing base memory is still required.
Before publishing from a staged directory, re-read the produced file with
the AXL Safetensors reader and compare each shape, dtype and exact bytes;
recheck frozen identity and content. No optimizer step, input overwrite,
full-model, peak-memory, GPU, GGUF, or external-runtime claim.

## Reproduction

Optional independent reference reader: `safetensors==0.5.3`.
The test otherwise checks the same file with the native reader; the
reported independent-reader gate requires that package installed.

```sh
PYTHONPATH=tests:. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest test_mixed_recipe.MixedRecipeTests.test_selected_adapter_safetensors_export_preserves_factors_and_logits test_mixed_recipe.MixedRecipeTests.test_selected_export_rejects_nontransposed_external_mapping
```

The actual CLI trains a reduced-width synthetic 32-block model with six
optimizer steps but selects step three. The independent Safetensors
reader loads ten F32 factors. The test reconstructs exact canonical
checkpoint-selected factors, independently compares external linear
projection math with original AXL layout on all five matrices, and
reconstructs a native adapter that reproduces the original attached
model logits exactly. The separate identity-mapped fixture trains
successfully but does not export to this incompatible convention.
Input artifacts and an existing destination are preserved; mismatched
policy and later-step factors relabeled as selected are rejected.
A declared heldout file can be absent; export does not access it.
See [receipt](../examples/qwen35-text/evidence/selected-adapter-safetensors-receipt.json).
