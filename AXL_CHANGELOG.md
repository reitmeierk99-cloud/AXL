# AXL syntax and audit log

This file is the chronological record of every change to the AXL language, written so that a future AI model can read and write AXL correctly without having seen the conversation that produced the change. Append new entries at the top of **Entries**. Never edit an old entry; correct it with a new one.

**Checkout reconciliation (2026-12-27):** The November 30 documentation-only upload describes November 25–26 work whose matching source and tests are not present in either published branch. Its historical entries are preserved below; their reported verification is not independently reproduced in this checkout. Use [CAPABILITIES.md](CAPABILITIES.md), [AXL_REFERENCE.md](AXL_REFERENCE.md) and [RELEASE_STATUS.md](RELEASE_STATUS.md) for current supported scope. Do not treat the historical expression grammar or benchmark claims below as available code until the original changes are recovered and retested.

## How to write an entry

Each entry records, in this order: the change in one line, the exact syntax, the semantics, pitfalls for an author, the files touched, and the verification status. Verification status uses exactly these labels:

- **Verified** — executed on the named backend, with the command and observed result.
- **UNVERIFIED** — written but never executed. State why and what would verify it (AGENTS.md rule 2).

## Historical expression grammar reported by November 25–26 work (not current checkout)

Reported by the historical entries below; do not use unimplemented expressions in the current checkout.

| Form | Meaning | Notes |
|---|---|---|
| `-a` | `neg` | Unary, binds tighter than every infix operator: `-a * b` is `(-a) * b`. Keeps the operand's type. Needs a floating-point operand. |
| `a + b` | `add` | Precedence 1, left-associative. Identical declared types, or a scalar / rank-zero tensor beside a tensor (scalar broadcast). |
| `a - b` | `sub` | Precedence 1, left-associative. Same typing rule as `+`. |
| `a * b` | `mul` | Precedence 2, left-associative. Elementwise. Same typing rule as `+`. |
| `a / b` | `div` | Precedence 2, left-associative, same level as `*`. Same typing rule as `+`. A zero divisor is `E-NUMERIC`. |
| `a @ b` | `matmul` | Precedence 3, left-associative. `[...,M,K] @ [K,N]`. |
| `name(args)` | call | Any operator in the registry is callable by name, e.g. `sub(a, b)`, `div(a, b)`, `neg(a)`, `exp(x)`. |
| `exp(x)`, `log(x)`, `tanh(x)` | elementwise | Same type out as in. `log` of a value that is not positive, and an `exp` that overflows, are `E-NUMERIC`. |
| `mean(x)` | reduction | All elements to a rank-zero tensor, like `sum_all`. An empty tensor is `E-EMPTY`. |
| `softmax(x, axis=A)` | axis operator | Normalizes along the named axis, which must occur exactly once in the operand's type. Same type out. |
| `( e )` | grouping | |
| number | literal | A literal is a **scalar** (`f64`). With `+`, `-`, `*`, `/` it may sit beside a tensor of rank one or more. |
| `[ ... ]` | tensor literal | Rank at most 2. |

Known gaps an author will hit: no broadcasting other than a scalar or rank-zero tensor beside a tensor, no per-axis `mean`, no `max`, `sqrt`, `pow`, `where`, `gelu` or `log_softmax`, no comparison operators, no `if` or loops, and no scalar broadcast, division, negation, `exp`, `tanh` or `softmax` inside incremental decoding.

## Entries

### 2027-01-02 — 0.45 candidate: explicit native GGUF NFC and stop-decision experiment

**Change.** Verification-only optional `--nfc-experiment` on
`python -m verification.qwen_gguf_vocab_gate ASSETS LLAMA_CPP BUILD CONVERTER_PYTHON`.
No AXL syntax, library, export option, or runtime default changes.

**Semantics and pitfalls.** Compare publisher tokens on original and
explicit Python Unicode 15.0.0 NFC input with actual native original
and normalized tokenization under the same flags. Check all 33
publisher metadata markers with adjacent combining marks and both
parse flags, multilingual controls and rendered chat/tool inputs.
Distinguish reference changes, repairs, regressions and remaining
mismatches; preserve both byte and token digests. Enumerate caller
stop membership vs actual native EOG separately. Do not normalize
silently or force parse_special=true. Native generation was not run.

**Files.** `verification/qwen_gguf_vocab_gate.py`,
`tests/test_gguf_nfc_gate.py`, compact
`examples/qwen35-text/evidence/native-gguf-nfc-receipt.json`,
[qualification](design/Native_GGUF_Vocabulary_Qualification.md),
reference and verification guide.

**Verified.** Pinned native CPU vocab-only artifact unchanged;
two fresh expanded experiment results byte-identical. Raw 5/83;
NFC 77/83, 72 repairs, zero publisher changes or regressions.
Six literal FIM/control cases still differ. Stop-decision counts
248315 continue in both, two stop in both, three native only.
Focused six tests and full pinned optional-reference suite
426/426 tests in 1463.257s, no skips, zero audited Python socket
attempts. Capability snapshot unchanged. No production normalization
or native generation policy qualified.

**UNVERIFIED.** Universal Unicode equivalence, native Jinja rendering,
native generation stop semantics, tensor conversion, model logits,
full pretrained Qwen and GPU fit. See qualification for reproduction.


### 2027-01-02 — 0.45 candidate: native Qwen GGUF vocabulary qualification

**Change.** Verification-only `python -m verification.qwen_gguf_vocab_gate ASSETS LLAMA_CPP BUILD CONVERTER_PYTHON`.
No AXL syntax or public export change. See [native vocabulary qualification](design/Native_GGUF_Vocabulary_Qualification.md).

**Semantics and limits.** Compare complete publisher ID map separately from
unused native rows; tokenize identical HF-rendered bytes using explicit
special-token flags; audit native EOG separately from the AXL caller stop
policy. Preserve source and staged asset digests. No executable weights
are staged. Never infer full native tokenizer or deployment parity from
matching vocabulary IDs or template bytes.

**Files.** `verification/qwen_gguf_vocab_gate.py`, C++ native probe,
`tests/test_gguf_vocab_gate.py`, observed receipt, design and verification guide.

**Verified.** Exact pinned CPU-only llama.cpp converter/runtime loaded a
zero-tensor GGUF, matching all 248,077 publisher IDs with 243 valid unused
tail rows. 32/35 token probes match; three NFC/decomposed-accent differences
are explicitly recorded. All four HF-rendered byte probes match and stored
template bytes are identical; native Jinja rendering is unverified. Native
EOG has three extra control IDs beyond the explicit AXL caller stop set.
No decoder graph, actual pretrained weights, model inference or GPU fit
qualified. Two fresh native qualification receipts are byte-identical.
Full exact Python 3.12.14/Torch 2.7.1+cpu AXL suite: 423/423 passed,
zero skips, 1390.805 seconds, zero audited Python socket attempts.

### 2027-01-02 — 0.45 candidate: pinned derived Qwen tokenizer dispatch

**Change.** Optional `local_text_assets.tokenizer_dispatch` in the
`axl-merged-qwen-text-1` map accepts `format: axl-qwen-tokenizer-dispatch-1`,
`source_class: Qwen2Tokenizer`, `consumer_class: TokenizersBackend`, and
`derived_sha256` of the exact derived consumer metadata. No AXL expression
grammar change. See [package details](design/Selected_Merged_Qwen_Package.md).

**Semantics and limits.** Only the explicitly pinned outer Qwen3.5 BPE
configuration may derive the named built-in tokenizer class. The consumer
metadata changes exactly that field; retain original bytes as
`tokenizer_config.source.json`, preserve tokenizer definition and model and
stop-policy assets, and record both SHA-256 digests. Reject a wrong class,
digest, scope, unknown fields or regex override before publication. Ordinary
exports remain byte-preserving. Do not claim semantic identity from the pins.

**Files.** `axl/local_text_assets.py`, `tests/test_tokenizer_dispatch.py`,
`verification/qwen_tokenizer_metadata_gate.py`, two dispatch evidence receipts,
reference and package design.

**Verified.** Exact Python 3.12.14, Torch 2.7.1+cpu, Transformers 5.3.0 and
Tokenizers 0.22.2: all 420 tests passed, no skips (2521.264 seconds), no
audited Python socket attempts. The focused synthetic public selected export
receipt reproduced exactly, unchanged merged weights and original assets,
three rejected invalid public requests. The separately repeated actual
publisher metadata-only test produced identical receipts: fresh default
AutoTokenizer now selects TokenizersBackend, matches the complete publisher
backend definition and all 248,077 token IDs, seven added-token flags, eleven
text probes including the three failing unmodified-control probes, four chat
renders/token sequences, EOS and pad. Five malformed policies rejected.
The generic regex warning still appears; no override applied. Full pretrained
weight loading, physical device fit, model quality and GGUF remain
**UNVERIFIED**.

### 2027-01-01 — 0.45 candidate: explicit metadata-only tokenizer extension

**Change.** Optional `local_text_assets.tokenizer_metadata_additions` in the
`axl-merged-qwen-text-1` map accepts `format: axl-tokenizer-metadata-additions-1`
and `tokens` containing each ordered `id`, `content`, `special: true`,
`normalized: false`, `single_word: false`, `lstrip: false`, `rstrip: false`.
No AXL grammar change. See [package details](design/Selected_Merged_Qwen_Package.md).

**Semantics and limits.** Preserve every raw vocabulary ID and both pinned
JSON file bytes; accept only exact, contiguous, unique special-token rows
that match the pinned metadata, follow a dense raw vocabulary, and fit the
model embedding. Default continues to reject additions. Report expected
consumer mapping count and raw count separately; do not assert a consumer's
semantic identity from the pins. Published Qwen3.5-4B metadata adds seven
special entries, but its original outer config selects a different
Transformers tokenizer class than the staged text-only config. Explicit
built-in `TokenizersBackend` parity, not default AutoTokenizer parity, was
qualified. Do not silently change the tokenizer config, apply an unrelated
regex fix, or infer audio/vision generation support.

**Files.** `axl/local_text_assets.py`, `tests/test_selected_tokenizer_additions.py`,
`verification/qwen_tokenizer_metadata_gate.py`, evidence receipts for the
synthetic selected export and published tokenizer metadata, reference and
package design.

**Verified** — focused offline reduced mixed CPU model public export and
actual tokenizer load, 41 → 43 mappings, 13 malformed requests rejected,
original inputs intact. Full `python -m unittest discover -s tests -v`
passed 417/417, no skips, with pinned optional CPU reference dependencies
(1514.153 s); focused receipt exactly reproduced. No audited Python socket
attempts. Separate pinned publisher metadata-only experiment
with Transformers 5.3.0 / Tokenizers 0.22.2: 248,070 → 248,077 mappings,
zero remaps, exact explicit staged backend definition, seven decoder flags,
11 text probes and four chat-render/token-ID probes; default staged
AutoTokenizer instead changed decoder, pre-tokenizer and three probes.
Full pretrained weights, learned behavior, physical device fit and native
GGUF runtime remain **UNVERIFIED**.

### 2027-01-01 — 0.45 candidate: explicit caller-pinned Qwen stopping policy

**Change.** Optional `local_text_assets.stop_policy` in the existing
`axl-merged-qwen-text-1` map accepts `format: axl-caller-stop-policy-1`,
`source_eos_token_id`, `tokenizer_eos_token_id`, `pad_token_id`, and
`eos_token_ids`. No AXL expression grammar change. See [package details](design/Selected_Merged_Qwen_Package.md).

**Semantics and limits.** Validate the explicit model/tokenizer identities
against the checked assets; the unique stopping set must equal both EOS IDs
(one if identical). Pad must match the pinned tokenizer and configured model
pad if present. Retain original configuration EOS and tokenizer bytes; stage
only stop and pad settings in a separate `generation_config.json`, hash it
and record the caller policy. Reject unrelated settings, absent policy with
mismatched EOS, unknown, duplicate or incomplete IDs and incorrect pins.
No publisher generation defaults are inferred; the exact 4B community
proposal is unmerged. The actual vendor metadata still adds seven audio/TTS
special tokens absent from the raw tokenizer; current strict export rejects
these. Tokenizer-only local loading of the pinned vendor files found those
seven additions and no existing mappings changed. This is not a complete
full-size export, model generation or GPU/quantized runtime qualification.

**Files.** `axl/local_text_assets.py`, `tests/test_selected_stop_policy.py`,
`examples/qwen35-text/evidence/selected-stop-policy-receipt.json`,
`design/Selected_Merged_Qwen_Package.md`, `AXL_REFERENCE.md`.

**Verified** — local CPU, Python 3.12.14, Torch 2.7.1+cpu, Transformers 5.3.0
and Tokenizers 0.22.2. `python -B -m unittest test_selected_stop_policy -v`
failed first on the missing option (45.395 s), then passed (71.802 s).
Actual reduced model trained six steps, selected three, loaded local weights
and the packaged policy without stop/pad overrides. Controlled generated
IDs `[7,3]`, `[7,8,2]`, and `[7,8,9,10]` stopped at indices 1 and 2
(EOS) and reached the cap (no EOS); cache and no-cache agreed. Both stop IDs
also occurred in the prompt. Nine invalid configs failed without publishing.
Original inputs unchanged. `python -B -m unittest discover -s tests -v`:
416 passed, zero skips (1754.289 s), identical focused receipt, zero audited
Python socket attempts. Full vendor weights and device fit remain unverified.

### 2027-01-01 — 0.45 candidate: pinned local Qwen text assets and generation

**Change.** Optional `local_text_assets` in the `axl-merged-qwen-text-1`
map accepts `source_config_sha256`, `tokenizer.json`, and
`tokenizer_config.json` SHA-256 pins. Retains normal weight-only export if
omitted. No AXL expression grammar change. [Usage and limits](design/Selected_Merged_Qwen_Package.md).

**Semantics and limits.** The source config must be a declared, consumed
pinned AXL asset with supported Qwen3.5 text architecture and matching
dimensions, tied embedding and layer topology. Stage its text config with
F32 load dtype and the two pinned adjacent tokenizer JSON files. Verify
model vocabulary bounds and special token IDs; reject metadata remaps,
unrecognized tokens, external file paths and custom dispatch. All staged
file hashes are in the merged manifest. Caller pins do not establish actual
training-tokenizer semantic identity. Requires optional Tokenizers; never
fetch model files or run custom code. The original pinned full Qwen config
and tokenizer declare different EOS IDs (248044 and 248046); this scope
rejects that mismatch and does not synthesize a stop-token policy.

**Verified.** Python 3.12.14, Torch 2.7.1+cpu, Transformers 5.3.0 and
Tokenizers 0.22.2. Reduced-width 32-block CPU fixture, selected step 3 of 6;
public local package loaded directly with AutoTokenizer and text causal LM,
actual tied embedding identity and all F32 parameters, clean load report.
Four greedy generated token IDs match repeated AXL selected forward and
uncached Transformers; 172 compared logits, max cached versus AXL error
5.9605e-8, versus uncached 6.3330e-8. Six malformed asset cases rejected
without publication; original inputs unchanged. Test-first red followed
by successful focused test 1/1 (70.124s); full offline suite 415/415,
zero skips (1383.225s), zero audited Python socket attempts. Full pretrained
weights, real training tokenizer identity, GPU, and GGUF are not verified.
[Observed receipt](examples/qwen35-text/evidence/selected-local-text-package-receipt.json).


### 2027-01-01 — 0.45 candidate: public bounded Qwen text merged export

**Change.** Add optional `axl export-adapter ... --merged-qwen-text MAP.json`
for a completed validation-selected mixed CPU f32 adapter. Map format
`axl-merged-qwen-text-1` requires exact base inventory digest, all selected
target paths mapped to matching text module names, and positive
`tile_rows` and `copy_bytes`. No AXL expression grammar change.
[Package design and usage](design/Selected_Merged_Qwen_Package.md).

**Semantics and limits.** Merge from the existing checked packed base and
selected factors, not original external source shards. Retain frozen raw
BF16/F32 bytes unchanged, emit selected linear projections as F32 with
bounded out-by-in row tiles, preserve one physical tied embedding.
Stage and verify descriptor and payload hashes alongside unchanged normal
factor export. Configuration/tokenizer remain separate; source/checkpoint
validation, whole-process memory, full pretrained weights, GPU and GGUF
are not qualified by the bounded merge loop.

**Verified.** Python 3.12.14, torch 2.7.1+cpu, Transformers 5.3.0,
Safetensors 0.8.0, NumPy 2.5.5. Actual synthetic 32-block mixed training
selected step 3 of 6; two indexed input shards unavailable during export;
426 weights, five adapted and 421 unchanged; independent helper and both
ordinary factor files byte-identical. Real text causal LM fresh load and
AXL reimport compare 3,397 logits within 8.941e-8 of selected adapter; actual
tied parameter identity, clean load report, no reserved test read. Reject
stale inventory, invalid bounds, missing/wrong targets, corrupt packed
base and existing destination. Initial focused test 1/1, final offline
full suite 414/414, zero skips (1207.598s), zero audited Python socket
attempts. No claim of full model fit. [Observed receipt](examples/qwen35-text/evidence/selected-merged-qwen-package-receipt.json).



### 2027-01-01 — 0.45 candidate: qualify a bounded selected-Qwen merged checkpoint

**Change.** Offline reduced-width CPU experiment on the completed
validation-selected mixed-storage adapter: stream original untouched weight
bytes and merge five selected F32 LoRA projections in output-row tiles,
then load the exact single-shard text model directly in Transformers and
reimport the same bytes through AXL.

**Syntax.** No language/runtime/CLI syntax change. Reproduce with the
optional pinned qwen-reference environment and
`python -B -m unittest test_selected_merged_qwen -v` (PYTHONPATH
`verification:tests:.`). [Experiment design](design/Selected_Merged_Qwen_Qualification.md).

**Semantics.** Bind the independently verified source inventory and
checkpoint-selected factor digest, preserve BF16/F32 untouched bytes,
write adapted matrices in FP32, map the text-only namespace explicitly,
write the physical tied embedding once and no separate output head.
Fresh unmodified Transformers load must show actual parameter identity
and clean loading information. AXL reimports the same checkpoint bytes
with a separate explicitly remapped source. Reject stale selection,
missing embedding, equal duplicate head, altered source/factors and
existing output.

**Pitfalls.** This is a private single-shard verification helper, not a
production export command, arbitrary architecture support, full-model
allocation budget, actual pretrained Qwen3.5-4B or GPU qualification.
Read/tile counts are not measured peak process memory. The reference
loads complete reduced tensors. Keep reserved test selection separate;
no holdout, tokenizer, cache or GGUF claim.

**Files.** `verification/merged_qwen_gate.py`,
`tests/test_selected_merged_qwen.py`, design/reference and
[receipt](examples/qwen35-text/evidence/selected-merged-qwen-receipt.json).

**Verified** — Python 3.12.14, Torch 2.7.1+cpu, Transformers 5.3.0,
Safetensors 0.8.0 and NumPy 2.5.5, offline optional-reference suite.
Actual selection step 3/6; 426 tensors, 421 unchanged, five F32
adapted matrices, 109 tiles of at most three output rows, 257-byte
maximum untouched copy block. Both AXL reimport and actual Transformers
load match original selected-adapter logits over 3,397 values (max
absolute error 8.941e-8; nonzero selected effect 0.05724956). Tied
parameter identity, six rejection gates, source/checkpoint unchanged,
reserved test unopened. Focused 1/1 and full 414/414 passed, zero
skips or audited Python socket attempts.


### 2027-01-01 — 0.45 candidate: export a scoped PEFT Qwen text package

**Change.** The checkpoint-selected exporter can additionally write
a PEFT-native directory for the explicit Qwen3.5 text-only linear map,
without changing the ordinary factor exchange.

**Syntax.** `axl export-adapter SOURCE --recipe NAME --model BASE.axlw --checkpoint RUN.axlc --adapter ADAPTER.json --mixed-storage POLICY.json --peft-qwen-text MAP.json --out NEW_DIRECTORY`.
The map uses `axl-peft-qwen-text-1`, the verified base inventory SHA-256
digest and all selected canonical matrix-to-module names. See
[package design](design/Selected_Adapter_PEFT_Package.md).

**Semantics.** Bind the exact trusted checkpoint-selected factors, verify
source namespace, explicit linear map and base inventory, retain the
original artifact, produce a separately hashed PEFT factor/config pair
and provenance manifest. Generate an escaped exact-match expression
instead of a suffix-matching list. Stage, reread, and publish together.

**Pitfalls.** A compatible original text model and independent base
verification are required. The exporter never fetches a base or verifies
the individual exported package in an external runtime, and PEFT does
not automatically enforce the AXL sidecar. No full pretrained weights,
GPU fit, cache or tokenizer parity, merged base, GGUF, or universal
architecture support is claimed.

**Files.** `axl/adapter_export.py`, `axl/cli.py`, `axl/safeweights.py`,
`tests/test_selected_peft_runtime.py`, capability/reference and design/receipt.

**Verified** — Python 3.12.14, Torch 2.7.1+cpu, Transformers 5.3.0,
PEFT 0.18.1, Safetensors 0.8.0, NumPy 2.5.5; offline full suite
413/413 passed, no skips or audited socket attempts. Actual public CLI
exports step 3 of 6 from reduced synthetic 32-block training; PEFT loads
exactly five intended layers and ten factors, preserving all 426 base
tensors and original export bytes. All 3,397 checked logits and nonzero
adapted deltas match within tolerance (maximum absolute delta error
1.453e-7); adapter toggling restores exact outputs. Same-shaped swaps,
shadow suffix, wrong separators, stale inventory and existing output
are rejected or excluded as appropriate. Reserved test file unopened.
[Receipt](examples/qwen35-text/evidence/selected-peft-package-receipt.json).

### 2026-12-31 — 0.45 candidate: qualify selected factors in a real PEFT text-model runtime

**Change.** Independently verify the existing `export-adapter` output through an explicitly constructed test-only PEFT package and actual text-only Qwen reference loader. No language, CLI, artifact schema or runtime changes.

**Syntax.** Existing `axl export-adapter SOURCE --recipe NAME --model BASE.axlw --checkpoint RUN.axlc --adapter ADAPTER.json --mixed-storage POLICY.json --out NEW_DIRECTORY`, followed in the optional local verification fixture by exact named-module mapping and PEFT `from_pretrained`. Optional reference dependency extra: `qwen-peft-reference`.

**Semantics.** Match five exact declared conditional-generation source weights to the text-only model's five named modules, verify source/target shape and actual source/factor digests, reconstruct the selected factor identity, and build a separate temporary PEFT config and names with explicit rank 4/alpha 8/scale 2. Strictly load the original BF16-rounded source shard as FP32 for the reference. Check baseline logits before binding, actual PEFT factor values and target count, enabled full logits and nonzero delta, exact disabled and re-enabled controls, and unchanged 426 frozen tensors/tied output head and original files.

**Pitfall.** The original AXL exchange folder remains **not** automatically loadable by PEFT. The temporary mapping is explicitly for the reduced-width text-only Qwen fixture, not a generic converter or the full conditional-generation wrapper. Fixed synthetic probes are not held-out evaluation; the reserved split is never opened. CPU FP32 peer results do not qualify GPU fit or actual pretrained weights.

**Files.** `tests/test_selected_peft_runtime.py`, optional dependency, reference/verification documentation, design and receipt.

**Verified:** Python 3.12.14 / Torch 2.7.1+cpu / Transformers 5.3.0 / PEFT 0.18.1 / Safetensors 0.8.0 / NumPy 2.5.5. Actual native mixed recipe, selected step 3 of 6, ten factors loaded exactly into five targets. Two fixed probes (14 and 65 token positions; 3,397 logits): maximum baseline error 8.94e-8, enabled error 9.69e-8, delta error 1.45e-7; enabled nonzero change up to 0.05725, disabled and restored enabled logits exact, all 426 base tensors and input files unchanged. Tolerances atol 2e-6/rtol 2e-5. Focused 1/1 in 43.460 s; full offline suite with optional reference dependencies 412 run / 412 passed, zero skips, 1166.839 s, zero audited Python socket attempts. [Receipt](examples/qwen35-text/evidence/selected-peft-runtime-receipt.json).

**UNVERIFIED:** generic PEFT packaging, full pretrained model, physical GPU fit/training, adapted cache/tokenizer parity, full conditional-generation wrapper, independent generalization and GGUF.

### 2026-12-31 — 0.45 candidate: export checkpoint-selected LoRA factors to Safetensors

**Change.** Export only the completed mixed CPU f32 validation-selected adapter in explicit external linear weight layout. No expression syntax change.

**Syntax.** `axl export-adapter SOURCE --recipe NAME --model BASE.axlw --checkpoint RUN.axlc --adapter ADAPTER.json --mixed-storage POLICY.json --out NEW_DIRECTORY`. JSON or binary checkpoint, exact mixed policy, newly created output directory.

**Semantics.** Share the existing reconstructed selection and actual packed-base identity checks with final holdout scoring, without reading heldout data. Match the base's declared import mapping and inventory, require untied transpose mappings, store F32 A.T and B.T per source module, with rank/alpha/scale and source/base/selection/factor hashes in the sidecar. Reload exact file bytes before staging publication. No dense delta, base merge or automatic third-party runtime config.

**Pitfall.** The Safetensors file is not a standalone model or plug-and-play PEFT adapter: it needs the original compatible base and explicit scale and module bindings. Base-bound memory is still required. A trusted completed checkpoint is required; matching checksums are not signatures.

**Files.** `axl/adapter_export.py`, `axl/selected_holdout.py`, `axl/cli.py`, `tests/test_mixed_recipe.py`, reference, generated capabilities, design and evidence.

**Verified:** Python 3.12.14 / Torch 2.7.1+cpu, actual reduced-width synthetic 32-block mixed recipe selected step 3 of 6, 10 factors, 6,400 B factor payload / 7,632 B Safetensors file. Independent Safetensors 0.5.3 reader loaded all ten tensors. Exact reconstructed checkpoint-selected factor digest and full attached model logits; independent external linear projection max absolute error 0 across five mappings. Observed 426 base materializations including 201 BF16 retained without widening; repeat output byte-identical. Later-step relabeled adapter, changed policy and existing output fail; valid identity-mapped training also fails export without changing input. A missing reserved test file is never read. Red missing command; 2 focused tests pass in 91.872 s; full suite 411 run, 407 passed, 4 optional skipped, 1890.391 s, zero audited Python socket attempts. [Receipt](examples/qwen35-text/evidence/selected-adapter-safetensors-receipt.json).

**UNVERIFIED:** external model runtime or automatic PEFT loading, actual pretrained Qwen, full-scale memory/throughput peaks, physical GPU training, independent generalization and GGUF.

### 2026-12-31 — 0.45 candidate: qualify mixed binary checkpoint continuity

**Change.** Verify the existing binary checkpoint route for mixed-storage adapter training, probe and selected holdout. No runtime, file format or expression syntax change.

**Syntax.** `axl build SOURCE --recipe NAME --mixed-storage POLICY.json --checkpoint RUN.axlc --adapter-out ADAPTER.json`; use the same checkpoint for `--resume` or `score-adapter --checkpoint` with the exact mixed policy. File format chosen by extension.

**Semantics.** Binary checkpoints preserve the same decoded parameters, optimizer moments, cursor, selection history and signature as JSON. Verify the independently selected weights, not the last optimizer weights. Do not compare ZIP bytes across saves because archive metadata can vary.

**Pitfall.** Smaller checkpoint file size is not runtime peak memory, and integrity checksum is not external authentication. Still use trusted checkpoints and the pinned policy.

**Files.** `tests/test_mixed_recipe.py`, reference, design and evidence.

**Verified:** Python 3.12.14 / torch 2.7.1+cpu, actual reduced-width 32-block synthetic mixed CPU f32 recipe. Binary step 2 state equals JSON, holds nonzero factors and moments; fresh binary resume to step 6 decoded state equals uninterrupted JSON, selected step 3 adapter byte-identical. Binary and JSON probes and selected test scores exactly match, test loss 3.81268310546875 over five active tokens. Base and inputs unchanged. Rewritten valid ZIP with changed factor bytes or checksum-bound metadata rejects; changed policy rejects. Observed partial/final binary sizes 47,459/62,077 bytes vs JSON 116,820/152,892 bytes. Focused 1/1 55.053s; full suite 409 run, 405 passed, four optional skips, 1269.010s, zero audited Python sockets. [Receipt](examples/qwen35-text/evidence/mixed-binary-checkpoint-receipt.json).

**UNVERIFIED:** actual pretrained Qwen, full-scale memory/throughput peaks, physical GPUs and independent generalization.


### 2026-12-31 — 0.45 candidate: bounded mixed-storage update probe

**Change.** The existing `probe` command supports an explicit mixed-storage policy for the ordinary packed-base CPU f32 adapter route. No expression syntax changes.

**Syntax.** `axl probe SOURCE --recipe NAME --mixed-storage POLICY.json [--resume RUN.ck]`. Use the identical policy and checked run signature for resume; no combined factorized/bounded flags or streaming, sharded, metric or study routes.

**Semantics.** A real isolated optimizer update uses the same native mixed loss as build. The observer snapshots selected factors only, checks raw frozen bytes in bounded chunks plus complete path/shape/dtype/device coverage, and the trainer verifies canonical base identity before early return. Require a changed factor and expected placement for pass. The report includes factor digests comparable to current optimizer checkpoint parameters, frozen digests, actual loss dispatch counters and shape-only batch metadata. Last-microbatch loss scope is unchanged; no published checkpoint/adapter, and no raw sample token/label prefixes.

**Pitfall.** The selected export may be from a different optimizer step. Compare the probe with the current optimizer checkpoint, not selected export. Zero frozen snapshot bytes is not a peak-memory measurement; actual pretrained bytes and CUDA remain unqualified.

**Files.** `axl/probe.py`, `axl/dataset.py`, `axl/recipe.py`, `axl/cli.py`, `axl/mixed_storage.py`, `tests/test_mixed_recipe.py`, reference, capability, design and evidence.

**Verified:** Python 3.12.14, Torch 2.7.1+cpu. Synthetic reduced-width 32-block Qwen-shaped packed base, resumed step 2 → 3: all ten selected factors changed, digest exactly matched actual build checkpoint; 426 frozen leaves unchanged, 201 retained BF16 and 225 FP32, zero frozen clones. Last microbatch loss 3.7941887378692627 → 3.762120008468628. Source artifacts unchanged; missing leaf, raw mutation, no-op, missing/changed policy controls passed. Two focused tests and full `python -B -m unittest discover -s tests -v`: 408 run, 404 passed, 4 optional skips, 887.780 s, zero audited Python socket attempts. [Receipt](examples/qwen35-text/evidence/mixed-probe-receipt.json).

**UNVERIFIED:** actual pretrained Qwen, full-scale memory/throughput peaks, physical CUDA and independent generalization.


### 2026-12-31 — Candidate 0.45 checkpoint-selected mixed-storage test scoring

**Change.** Connect the checked native mixed storage recipe to reserved
test scoring after validation selection.

**Syntax.** `axl score-adapter SOURCE --recipe NAME --model BASE.axlw
--checkpoint RUN.ck --adapter ADAPTER.json --mixed-storage POLICY.json`.
Use exactly the mixed storage policy used for training; no new grammar.
The ordinary dense and separately tiled scoring flags remain available
for ordinary checkpoints, not for mixed checkpoints.

**Semantics and pitfalls.** Require completed CPU f32 ordinary
packed-base adapter training, original train/validation data and
checkpoint execution signature, exact selected step and selected factor
digest reconstructed from validation history. Check the logical base
digest in both checkpoint and adapter against the actual bound base
before reading test values. One original mixed base, with frozen BF16
leaves retained and bounded FP32 computation. Separate disjoint test IDs,
no optimizer or selection updates, no fallback, no artifact writes.
Pool active token counts across bounded batches; even inactive batches
project and check their rows. Reject missing/changed policy, later-state
factors relabeled as selected, changed train/validation data, paused
checkpoints and invalid splits. Base verification is bounded and
read-only; no proof of semantic independence, model quality, actual
pretrained weights, GPU memory fit or cryptographic attestation.
Mixed probe remains unsupported.

**Files.** CLI and selected holdout scorer, mixed bridge documentation,
capability snapshot, reference, [design](design/Selected_Adapter_Holdout.md),
`tests/test_mixed_recipe.py` and
[receipt](examples/qwen35-text/evidence/mixed-selected-holdout-receipt.json).

**Verified.** Python 3.12.14 / torch 2.7.1+cpu, reduced-width synthetic
32-block Qwen-shaped model, 43-token vocabulary. Step 3 selected of
6 total updates, three test examples with 5 active tokens. Mixed loss
3.81268310546875 vs independent dense same-factor score
3.812683582305908 (atol 2e-6 / rtol 2e-5). All 426 packed leaves loaded
once (201 retained BF16, 225 FP32), resident base 212,512 bytes
(not peak); 18 projected rows, 42 head tiles, three eval calls.
Wrong base digest and relabeled later-step factors fail before test
reads. Changing only test targets changes loss to 3.7900569915771483,
and a new build yields byte-identical checkpoint/adapter. The original
base is unchanged. Focused test passed in 75.861 s. Full offline
suite 406 run, 402 passed, four optional skips, 957.693 s, zero audited
Python socket attempts. No GPU claim.


### 2026-12-30 — Candidate 0.45 opt-in mixed packed-base training recipe

**Change.** Connect native mixed frozen BF16 storage and FP32 loss to
the ordinary checked AXL CPU adapter build, selected export and resume.

**Syntax.** `axl build SOURCE --recipe NAME --mixed-storage POLICY.json`.
The `axl-mixed-storage-1` policy declares unique frozen projection paths
and positive projection_tile, gather_rows, loss_rows, vocab_tile,
eval_examples. No new AXL grammar. Use unchanged contents for resume.

**Semantics and pitfalls.** Restrict to unsharded ordinary `.axlw`
from_model adapter recipes, CPU f32, no separate metric/study. Source
BF16 required for retained leaves; never auto-round. Bind actual packed
leaves once, share roots across train and validation. Canonical eager
FP32 base hash via bounded chunks; verify frozen identity/version at
checkpoints and actual logical digest before export. Versioned policy
in signature. Standard dense adapter output selected by validation;
normal inference/merge may require much more memory. Explicitly reject
mixed probe and selected holdout until independently qualified;
other execution flags, backend/precision, corpus/shards and from_weights
are not supported. Default routes unchanged. No pretrained/GPU fit
claim or new release version.

**Files.** CLI, recipe/dataset binder and trainer, native mixed plan bridge,
bounded base hash, selected holdout gate; static capability snapshot,
reference and [design](design/Mixed_Storage_Recipe.md),
[example policy](examples/qwen35-text/mixed-storage.example.json),
[receipt](examples/qwen35-text/evidence/mixed-recipe-receipt.json),
`tests/test_mixed_recipe.py`.

**Verified.** Python 3.12.14 / torch 2.7.1+cpu, actual CLI build on 32-block
reduced-width synthetic packed Qwen-shaped base: 5 train/3 validation,
six updates, two entirely inactive validation examples. 201 BF16 and
225 FP32 source leaf loads, no retained source widened; 212,512 vs
394,112 unique bound base bytes (not peak RAM). Eager parity within
atol 2e-6 / rtol 2e-5; train loss 3.7274477105391655 to 3.6924870641607987,
validation 3.7850165367126465 to 3.77677583694458. Selected step 3 of 6
(min_delta 1, patience 1), factors equal checkpoint-selected weights,
fresh resume after step 2 gives byte-exact JSON checkpoint and adapter.
Changed/omitted mode rejects; frozen mutation/missing leaves reject;
canonical bounded hash equals eager even across noncontiguous chunks.
Standard adapter predict within tolerance and same-adapter merged reload
exact. Packed base unchanged. Three focused tests passed in 59.446 s;
full offline suite 405 run, 401 passed, 4 optional skips, 720.074 s,
zero audited Python socket attempts. Capability snapshot matches.

### 2026-12-30 — Candidate 0.45 internal mixed-storage tied loss

**Change.** Use the existing checked native mixed CPU prefix and frozen
BF16 tied head for bounded FP32 loss, gradient and pooled evaluation.

**Syntax.** No public syntax, CLI mode or checkpoint format. Internal
`NativeMixedPlan(..., loss_rows=R, vocab_tile=V, eval_examples=E)` enables
explicit two-axis loss tiling and optional proven evaluation cap. Both
loss tiles required; prefix-only signature remains unchanged. Reproduce
with `python -B -m verification.native_mixed_loss_gate --out receipt.json`.

**Semantics and pitfalls.** Native checked prefix and sole tied CE proof,
FP32 arithmetic, frozen BF16 storage; finite-check all forward logits
including inactive rows, check only active labels; recompute first-order
hidden gradients. Valid entirely inactive no-grad batch returns (0,0),
full inactive loss or split rejects. Pool numerators and active counts,
never average batch means; combined numerator must fit FP32, not BF16.
No public recipe, checkpoint/resume, artifact selection or held-out
integration, actual Qwen weights, GPU fit or new capability claim.

**Files.** `axl/mixed_storage.py`, existing tied/mixed verification gates,
`verification/native_mixed_loss_gate.py`, `tests/test_native_mixed_loss.py`,
[design](design/Native_Mixed_Loss.md),
[receipt](examples/qwen35-text/evidence/native-mixed-loss-receipt.json).

**Verified.** CPU Python 3.12.14 / torch 2.7.1+cpu: all 32 reduced-width
synthetic blocks, two updates, 200 retained projections per update,
198 backward; exact eager reference losses 3.774958610534668 and
3.7558512687683105, all gradient/factor/moment groups within atol 2e-6 /
rtol 2e-5. Manual replay exact, frozen packed bytes unchanged.
Evaluation three cap-1 batches (3,1,0 active), 18 projected rows:
3.7409735321998596 vs eager 3.740973472595215. Independent and actual
checked AXL selector fixtures select A 0.4617938332 over B 0.6931471806
under regrouping and permutation; incorrect unweighted mean selects B.
FP32 range checked above BF16 max and above FP32 max. Five focused
tests passed; full offline suite `python -B -m unittest discover -s tests -v`
402 run, 398 passed, four optional skips, 734.908 seconds, zero audited
Python socket attempts. Capability snapshot unchanged.

### 2026-12-30 — Candidate 0.45 internal native mixed-storage prefix

**Change.** Retain proven packed frozen BF16 projections and tied embedding
in the internal native CPU f32 execution prefix.

**Syntax.** No new AXL syntax, public training flag, checkpoint mode or
capability claim. Internal `NativeMixedPlan(program, loss, adapter,
projections, projection_tile=N, gather_rows=M)` records an explicit storage
signature; `load` requires the caller's verified packed model, `bind` binds
actual tensors, and the existing native `runtime.execute` dispatch visits
the proven matmul, LoRA and embedding call sites. Reproduce with
`python -B -m verification.native_mixed_prefix_gate --out receipt.json`.

**Semantics and pitfalls.** No automatic BF16 rounding or BF16 math. Other
leaves remain FP32. Require correct source dtype, checked graph, exact
operand identity, frozen unique base storage, no aliasing factors or
tokens, matching bound record and complete visit coverage. Only the prefix
is integrated; experimental CE and manual state replay remain in the
qualification. Do not use as a public recipe, checkpoint, held-out scoring
or GPU mode yet. Full Qwen weights and physical device fit are unverified.

**Files.** `axl/mixed_storage.py`, three historical storage verification
modules (shared projection/gather primitives and parameterized fixture),
`verification/native_mixed_prefix_gate.py`, `tests/test_native_mixed_prefix.py`,
[design](design/Native_Mixed_Prefix.md) and
[receipt](examples/qwen35-text/evidence/native-mixed-prefix-receipt.json).

**Verified.** Python 3.12.14 / torch 2.7.1+cpu: native prefix over the
whole reduced-width 32-block synthetic graph executes 200 retained
projections each of two updates, 198 backward sites; loss exactly matches
FP32 reference (3.774958610534668, 3.7558512687683105), all compared
hidden/gradient/parameter/moment groups within atol 2e-6 / rtol 2e-5.
Manual second-step replay exact, source and packed bytes unchanged.
Actual unique bound base bytes 212,512 vs 394,112 (not peak memory).
Three focused tests passed, including native mixed ordinary LoRA dispatch,
wrong graph/operand, stale record and alias rejection. Full offline
`python -B -m unittest discover -s tests -v`: 397 run, 393 passed,
four optional skips, 886.688 seconds, zero audited Python socket attempts.

### 2026-12-30 — Candidate 0.45 complete-graph mixed frozen storage qualification

**Change.** Verification-only per-leaf packed storage policy across all
32 synthetic Qwen text blocks.

**Syntax.** No source or runtime mode changes.
`python -B -m verification.mixed_storage_gate --out receipt.json`
reproduces the experiment.

**Semantics and pitfalls.** Retain BF16 only for 200 proven single-consumer
frozen RHS projection leaves and one direct tied embedding/head. Keep
225 other leaves and all arithmetic FP32. Reject mismatched dimensions,
source dtype, repeated or unsupported matrix consumers, trainable and
aliased base leaves. Compare identical synthetic stored rounding, not
unrounded FP32 vs quantized weights. The mixed evaluator is experimental;
the native runtime and checkpoint formats are unchanged. Full-size shape
accounting is not measured peak memory or evidence of real shard dtypes.

**Files.** `verification/mixed_storage_gate.py`,
`tests/test_mixed_storage_gate.py`, `design/Mixed_Storage_Qualification.md`,
`examples/qwen35-text/evidence/mixed-storage-receipt.json`,
`AXL_REFERENCE.md`, `verification/README.md`.

**Verified** — Python 3.12.14, Torch 2.7.1+cpu, Linux. Actual reduced-width
synthetic packed BF16/F32 graph, 12 positions/9 active, five rank-four
LoRAs, two AdamW updates. All 200 retained projections execute; 198 receive
backpropagation. Unique bound base bytes 394,112 → 212,512; maximum explicit
projection/head casts 320/112 elements. Losses exactly match; hidden,
gradients, factors and moments within atol 2e-6/rtol 2e-5. In-process
factor/moment restore exact, frozen base and source files unchanged.
Four focused tests passed; full pinned suite ran 394 (390 passed, four
optional skips), 699.850 s, zero audited Python socket attempts.
Real pretrained bytes, native mixed-loader execution and CUDA unverified.

### 2026-12-30 — Candidate 0.45 frozen tied embedding/head qualification

**Change.** Verification-only BF16 tied input embedding and vocabulary head
with bounded FP32 gathers and token/vocabulary tiles.

**Syntax.** No runtime mode or AXL syntax changes.
`python -B -m verification.tied_storage_gate` reproduces the CPU study.

**Semantics and pitfalls.** Input IDs retain order and duplicates; the
whole vocabulary participates in stable masked cross entropy, including the
partial untargeted tail tile. Inactive rows must still project finitely;
only active labels are validated. First-order backward recomputes logits
and table casts, not a trainable BF16 head. Actual packed source and export
are synthetic; full hidden width, native checkpoint and GPU are unverified.
Do not equate explicit tile sizes with total working memory.

**Files.** `verification/tied_storage_gate.py`, `tests/test_tied_storage_gate.py`,
`design/Tied_Storage_Qualification.md`,
`examples/qwen35-text/evidence/tied-storage-receipt.json`,
`AXL_REFERENCE.md`, `verification/README.md`.

**Verified** — Python 3.12.14, Torch 2.7.1+cpu, Linux. A real packed
synthetic 248,320 × 64 BF16 tied table, 128 positions/75 active, two
FP32 AdamW updates, 16-token and 1,024-vocabulary tiles. Observed process
peak through the two updates 598.875 → 235.535 MiB; same rounded BF16
source, 18,433 values per update within atol 2e-6/rtol 2e-5, maximum
absolute difference 9.537e-7. Same-mode experimental factor/optimizer
restore exact; frozen base and exported shard unchanged. Four focused
tests passed. Full pinned suite ran 390 tests (386 passed, four optional
skips), 687.781 s, zero audited Python network attempts. No native
mixed-storage runtime or GPU/pretrained model qualification.

### 2026-12-29 — Candidate 0.45 frozen BF16 storage qualification

**Change.** Verification-only frozen-storage/FP32 compute experiment
on an actual packed synthetic projection.

**Syntax.** No AXL syntax or runtime execution mode changes.
`python -B -m verification.frozen_storage_gate` reproduces the CPU study.

**Semantics and pitfalls.** The current eager binding still expands all
packed parameters to execution precision; do not equate source storage
with working tensor memory. The experiment retains a frozen BF16 matrix
and recomputes FP32 column tiles in first-order backward, with FP32
factorized LoRA and optimizer state. Full pinned model storage figures
are hypothetical dtype/shape arithmetic, not a verified shard inventory,
GPU fit, or actual pretrained training.

**Files.** `verification/frozen_storage_gate.py`,
`tests/test_frozen_storage_gate.py`, `design/Frozen_Storage_Qualification.md`,
`examples/qwen35-text/evidence/frozen-storage-receipt.json`,
`AXL_REFERENCE.md`, `verification/README.md`.

**Verified** — Python 3.12.14, Torch 2.7.1+cpu, Linux. Real synthetic
BF16 packed import/export exact; one 2560 × 8192 frozen projection,
128 positions, rank 4, 256-column tiles, two AdamW updates. 80 → 40 MiB
explicit base, at most 2.5 MiB explicit FP32 cast, 331.03 → 301.72 MiB
measured process peak through training. Both routes matched within
atol 2e-6/rtol 2e-5, same-mode experimental state restore exact, frozen
bytes unchanged. Three focused tests passed; full pinned
`python -B -m unittest discover -s tests -v` ran 386 (382 passed,
4 optional skips); zero audited Python network attempts. No native
mixed-storage runtime enabled or GPU/pretrained qualification.

### 2026-12-29 — Candidate 0.45 selected adapter final holdout

**Change.** Add read-only scoring of a validation-selected packed-base adapter
against a separate reserved test split, without merging or training.

**Syntax.** `python -m axl score-adapter text.axl --recipe adapt --model base.axlw --checkpoint run.ck --adapter adapted.json`
(optionally `--bounded-loss-rows N --bounded-eval-examples M`).

**Semantics and pitfalls.** Use a declared ordinary `from_model` adapter
recipe with tied frozen head and `select min loss`. The explicitly supplied
completed training checkpoint must match source, environment, base, original
train/validation data and selected step and factors; score actual base content
and disjoint test IDs. Dense default, opt-in factorized tiled loss and
example partitioning. The ordinary workflow holdout remains unchanged.
Checksummed receipts are not signed proof of training. Distinct IDs do not
prove independent examples. No full pretrained, GPU or task-quality claim.

**Files.** `axl/selected_holdout.py`, CLI/capabilities/reference, test and
[design](design/Selected_Adapter_Holdout.md).

**Verified.** Real CLI reduced-width synthetic 32-block FP32 CPU fixture:
six training updates, checkpoint selects step three. Dense and bounded
holdout loss 3.81243896484375; five active tokens, all 18 rows projected,
at most three per tile and two examples per batch. Changed test labels
produce 3.790005111694336 while retraining produces identical checkpoint
and adapter bytes. Same-base last-step prediction is compatible but
selected score rejects it even with relabeled step; paused checkpoint,
changed training data, overlapping IDs, bad masks/active labels and
all-masked test rejected. Tiled whole-split loss also matches.
Pinned Python 3.12.14/PyTorch 2.7.1+cpu suite: 383 ran, 379 passed,
four optional skips, 628.984s, exit zero, zero Python socket attempts.
See selected holdout receipt.

### 2026-12-29 — Candidate 0.45 native CPU full-vocabulary memory evidence

**Change.** Qualify the existing four native adapter execution routes on the
same synthetic full-vocabulary fixture, with actual packed weights.

**Syntax.** No change. Reproduce with
`python -B -m verification.native_memory_gate` (Linux CPU).

**Semantics and pitfalls.** 32-block reduced width 16, synthetic FP32
248,320-row tied embedding, 64 positions, eight train/five validation
examples, batch two, one epoch. Four fresh real CLI processes, no vendor
weights. Whole-process peak RSS includes model load, four updates,
epoch evaluation and artifact export; not a CUDA or isolated allocator peak.

**Files.** `verification/native_memory_gate.py`, tests, receipt, verification
README and [design](design/Native_CPU_Memory_Qualification.md).

**Verified.** Dense 1659.55 MiB, factorized 1659.44 MiB, tiled 388.70 MiB,
tiled plus example batching 388.43 MiB, 76.59% observed reduction versus
dense. Same four updates, unchanged source/base content; all 1,600 final
factors within atol 2e-6/rtol 2e-5, max absolute difference 3.65e-7;
epoch losses within tolerance, max 6.66e-7. Actual projection tiles at most
16 rows, validation 320 rows including inactive examples, evaluation at
most two examples per call. Full pinned Python 3.12.14/PyTorch 2.7.1+cpu
suite: 381 tests in 468.887s, 377 passed, four optional skips, exit zero;
zero recorded Python socket attempts (not OS isolation).

**UNVERIFIED.** Full pretrained-model or accelerator fit, generalization,
isolated allocation peaks, other contexts and hardware; no cross-hardware
speed claim.


### 2026-12-29 — Candidate 0.45 example-batched epoch loss

**Change.** Bound the hidden prefix during epoch evaluation independently
of training batch and vocabulary tile size.

**Syntax.** Add `--bounded-eval-examples N` to the existing bounded-loss
build or probe command. Positive N, required on matching resume. Probe
does not perform epoch evaluation.

**Semantics and pitfalls.** Require a narrow checked sample-independent
leading-B prefix, propagate argument dependency through calls, reject
batch mixing and unknown layout/operations. Sum each example batch's active
token loss numerator and active count, including finite projection of
entirely masked batches; reject a wholly inactive split. Report actual
example counts by stage. Selection uses new epoch losses with numerical
tolerance, not cross-mode byte equivalence. Full-split default and previous
checkpoint signatures stay unchanged; held-out scoring remains dense.
See [design](design/Bounded_Epoch_Evaluation.md).

**Files.** Typed evaluation proof, bounded loss, CLI, recipe/dataset/probe,
generated capabilities, reference, tests, design and receipt.

**Verified.** Native synthetic 32-block Qwen example batching (five train,
three validation examples, first two validation examples wholly inactive),
actual maximum two examples per epoch call, numerical loss parity, earlier
selected step retained, same-mode fresh-process resume and dense reload
exact, batch scan rejected, ten-token delta-block evaluation tested.
Pinned Python 3.12.14/Torch 2.7.1+cpu, one thread:
`python -B -m unittest discover -s tests -v` ran 379 tests in 481.499s,
375 passed, four optional vendor-reference skips, exit 0. Instrumented
Python socket audit zero attempts (not OS-level isolation).

**UNVERIFIED.** Actual peak memory, full pretrained model, CUDA and GPU fit.


### 2026-12-29 — Candidate 0.45 native bounded frozen-head loss

**Change.** Apply the qualified recomputed vocabulary loss in the real
factorized training/evaluation runtime, without changing model source.

**Syntax.** `axl build SOURCE --recipe NAME --factorized-lora --bounded-loss-rows N`
or the same flags for `axl probe`. N is a positive maximum token-row tile.
Resume requires the same mode and N; ordinary execution remains unchanged.

**Semantics and pitfalls.** Check exact sole masked CE consumer and final
tied-head matmul, original embedding field use and actual frozen storage.
Execute the hidden prefix via the native checked factorized plan, then tiled
masked CE. Preserve global active-token mean, finite checks for masked
projection rows and first-order gradients. Training, post-update and both
whole-split epoch loss passes use the same route. No separate metric,
sharded/streaming/corpus/study/non-CPU or incompatible graph path. The
new checkpoint signature binds mode/tile only when opted in; adapter
artifacts and dense full-logit inference/merge unchanged. Report actual
tile counters, not whole-model memory. [Scope](design/Bounded_Loss_Runtime.md).

**Files.** Shared primitive/typed proof, CLI/recipe/dataset/training/probe
integration, generated capabilities, reference, verification tests and
[receipt](examples/qwen35-text/evidence/bounded-loss-runtime-receipt.json).

**Verified.** Six native tiny Qwen updates, larger training/validation
split evaluation, tolerance-based numerical parity, exact same-mode
fresh-process checkpoint/adapter resume and dense merge/reload; unsupported
modes and aliasing rejected. Pinned Python 3.12.14 / Torch 2.7.1+cpu,
one thread: `python -B -m unittest discover -s tests -v` ran 372 tests
in 391.096s, 368 passed, 4 optional vendor-reference skips, exit 0.
Instrumented Python socket audit zero attempts (not OS isolation).

**UNVERIFIED.** Full-size pretrained Qwen, complete memory budget, GPU,
other precision and GGUF qualification.

### 2026-12-29 — Candidate 0.45 bounded vocabulary loss qualification

**Change.** Qualify a frozen-head, token-row recomputation approach against
full-logit masked cross entropy on CPU.

**Syntax.** No new language syntax or CLI training option. Run
`python -m verification.bounded_loss_gate --representative` and
`python -m verification.bounded_loss_gate` as verification experiments only.

**Semantics and pitfalls.** The candidate preserves a tied head view, checks
all projected rows for finite values, reduces over all active tokens, and
recomputes local logits for the first-order hidden gradient. It rejects
trainable heads and unsupported shapes/devices. Actual ordinary epoch loss
evaluation can exceed the fit batch, so the fixture evaluates larger train
and validation splits. No bounded full-model activation, metric, actual
pretrained or GPU claims. See [design](design/Bounded_Vocabulary_Loss.md).

**Files.** Verification experiment, focused tests, design, and
[receipt](examples/qwen35-text/evidence/bounded-loss-gate-receipt.json).
Production execution, capability snapshot and artifact formats unchanged.

**Verified.** Pinned CPU full-vocabulary/reduced-width and tiny 32-block
fixture experiments passed the stated tolerance, forward storage diagnostics,
larger-split evaluation, and same-process optimizer-state restore gates.
Full pinned suite: `python -B -m unittest discover -s tests -v` ran 367
tests in 339.157 s, 363 passed and 4 optional vendor-reference skips; exit 0.
Instrumented Python socket audit recorded zero attempts (not OS isolation).

**UNVERIFIED.** Native CLI loss lowering, fresh-process resume, full size
pretrained training and CUDA memory fit.

### 2026-12-28 — Candidate 0.45 opt-in factorized eager LoRA training

**Change.** Execute a proven LoRA projection as `x @ W + scale*((x @ A) @ B)`
in the existing CPU executor rather than materializing dense effective matrices.

**Syntax.** No new language grammar. `axl build SOURCE --recipe NAME --factorized-lora`
and `axl probe SOURCE --recipe NAME --factorized-lora` opt in. `--resume` must
repeat the same mode. The default dense execution and adapter artifact format
are unchanged. Checkpoint signature and execution result identify
`factorized-v1` only when selected.

**Semantics and pitfalls.** Native eager CPU, eligible unsharded non-corpus
adapter recipes only. Prove every selected matrix has only ordinary RHS
matmul uses in the checked forward/loss/metric. Validate actual frozen weight
identity, shape, dtype, device, factor finiteness, shared storage and executed
site coverage. Disallow cache/last-only, sharded/streaming/corpus and non-CPU
execution. Standard inference/merge remains dense; equivalent arithmetic
is tolerance-based across modes, exact resume is a same-mode claim.
[Scope and usage](design/Factorized_LoRA_Runtime.md).

**Files.** `axl/factorized_lora.py`, eager runtime/recipe/dataset/CLI/probe,
original factorization experiment imports the shared proof, generated
capability snapshot, native reference, new focused tests and
[fixture receipt](examples/qwen35-text/evidence/factorized-runtime-receipt.json).

**Verified.** Python 3.12.14, PyTorch 2.7.1+cpu, OMP/MKL threads 1.
`python -B -m unittest discover -s tests -v`: 363 run, 359 passed, 4 optional
vendor-reference skips, 303.634 s, exit 0. Instrumented Python socket audit
recorded zero attempts (not OS-level isolation). Actual two-update synthetic
32-layer width-16/vocab-43 f32 recipe: same dense/factorized training losses
3.7605769634 to 3.7447755337, all audited losses, factors, gradients and
AdamW moments inside 2e-6 + 2e-5*abs(reference). Frozen base unchanged,
fresh-process same-mode checkpoints and adapter bytes exact, cross-mode
resume rejected in both directions. Merged dense reload exact; live
factorized forward versus merged logits max absolute error 6.3329935e-8.
Separate f64 projection verifies gradients of input and both factors and
rejects aliased/nonfinite/stale/missing-site/cache cases.

**UNVERIFIED.** This is not full-size pretrained training or CUDA/device
fit. Full vocabulary logits are still allocated; integrated training peak
has not been measured. Quantized training and GGUF export remain unavailable.

### 2026-12-28 — Candidate 0.45 factorized projection experiment

**Change.** Qualify static LoRA matrix usage and compare factorized
right-hand matmul against existing dense eager execution.

**Syntax.** No source or artifact grammar change. Run
`python -m verification.factorized_lora_gate` for the reduced-width
Qwen experiment and append `--projection` for a bounded CPU shape test.

**Semantics.** The verification-only evaluator tracks selected record
leaves through call sites, rejects unsupported consumers, and checks
FP32 outputs, gradients and two AdamW updates against dense execution.
Numerical tolerance is 2e-6 absolute plus 2e-5 relative. Shape-only
full vocabulary logits accounting remains separate from process RSS.

**Pitfalls.** This is not enabled in the runtime and does not qualify
CUDA, inference caching, exports, full-size weights, GPU fit, or
cross-mode checkpoint resume. Existing dense behavior is unchanged.
See [Factorized LoRA Gate](design/Factorized_LoRA_Gate.md).

**Files.** `verification/factorized_lora_gate.py`,
`tests/test_factorized_lora_gate.py`, design/receipt.

**Verified** — five targeted pinned CPU tests; full reduced-width graph
two nonzero-factor updates and identical same-mode state restoration;
full-shape synthetic individual projection outputs and gradients within
fixed bounds. Pinned Python 3.12.14 / Torch 2.7.1+cpu suite: 359 run, 355 passed, 4 optional skipped, zero failures/errors; Python socket audit recorded no attempts. **UNVERIFIED** — physical GPU and runtime integration.


### 2026-12-28 — Candidate 0.45 Qwen LoRA storage and tiny adaptation

**Change.** Expose the dense matrix cost of existing LoRA application
before a full checkpoint is loaded. A Qwen text recipe exercises the
actual CPU adapter path on the reduced-width fixture.

**Syntax.** No grammar or artifact format change. Inspect a declared
adapter with `python -m axl inspect SOURCE`; its `storage` field reports
base, factors, effective dense matrices, largest delta and per-target
bytes at declared precision. The import plan reports the dense components
for adapter recipes separately from the historical weights/gradients/
optimizer subtotal.

**Semantics / pitfalls.** These are shape products, not a measured
peak or a device-fit check. In the full Qwen configuration, the example's
five rank-4 targets add 272,629,760 bytes of effective dense matrices
versus just 630,784 bytes of factors. Existing dense application, merge,
precision and checkpoint semantics are unchanged. The recipe uses
synthetic pretokenized data and the tiny CPU fixture; it establishes
neither generalization nor full-size GPU training.

**Files.** `axl/adapter.py`, `axl/inspection.py`, `axl/weight_store.py`,
`examples/qwen35-text/text.axl`, fixture splits, README,
`design/Qwen_LoRA_Storage.md`, receipt and `tests/test_qwen35_lora.py`.

**Verified.** Python 3.12.14, PyTorch 2.7.1+cpu: 354 tests ran in
325.146 seconds, 350 passed and four optional tests skipped, no failures
or errors. New fixture: zero-factor logits identical, first B factors
change with all base weights frozen, two AdamW updates yield exact
fresh-process pause/resume checkpoint and adapter, merged reload logits
exact and original base bytes unchanged. The independent full-config
static inspection left all five existing definitions and weight
declarations unchanged. No actual full weights or CUDA executed.
Instrumented Python socket audit recorded zero attempts; not OS isolation.

**UNVERIFIED.** Full pretrained text import/logit parity, actual GPU
execution, factorized LoRA lowering and peak-memory benefit, real task
quality, GGUF export/reload. See [design](design/Qwen_LoRA_Storage.md).

### 2026-12-28 — Candidate 0.45 pinned checkpoint byte verification

**Change.** Add a read-only command to check local indexed checkpoint
files against a pinned expected manifest.

**Syntax.** `python -m axl verify-weight-files MANIFEST --directory LOCAL_ROOT`.
Manifest format `axl-weight-assets-1`, with a model label, 40-hex revision,
index filename/SHA-256 and nonempty map of shard filenames to SHA-256.
No new AXL source grammar, import format or execution target.

**Semantics and pitfalls.** Compare actual index and shard bytes,
using 1 MiB shard read blocks and bounded JSON metadata. Require
exact shard coverage of the matched index. Fail closed on missing or
substituted files, invalid manifest and unsupported paths. Matching
bytes are only identity relative to expected hashes, not proof of
tensor layout, model execution, stable files after the check, or
device-fit. The importer remains a separate step.

**Files.** `axl/weight_assets.py`, CLI, test fixtures, pinned expected
manifest and absent-weight receipt; [acceptance design](design/Pinned_Weight_Assets.md).

**Verified — stdlib host and torch-cpu regression.** Python 3.12.14,
PyTorch 2.7.1+cpu. Seven focused CLI tests passed under `-S`
subprocesses, including synthetic multi-block hashing, same-size
substitution, missing file, changed index, incomplete map and path
escape. Separate manual checks rejected a symlink outside the
directory without reading bytes and a duplicate JSON key.
The actual pinned index (76,196 bytes) matched; both publisher
shards were absent, correctly returning unverified and exit 1.
Full `python -B -m unittest discover -s tests -v`: 351 tests,
347 passed, four optional skips, zero failures or errors, 354.773
seconds. Python socket audit recorded zero attempts in instrumented
processes, not OS isolation.

**UNVERIFIED — actual full checkpoint, CUDA and adaptation.** The
publisher shard digests are expected values only; neither large shard
was downloaded or validated. Full-size tensor layout, pretrained
logits, device execution, memory budget and adaptation remain open.


### 2026-12-28 — Observed tensor placement and numerical parity receipts

**Change.** Record real tensor device/dtype/shape metadata for an eager
optimizer update and add a fixed-bound comparison of the synthetic
FP32 control receipts. No new execution backend.

**Syntax.** Existing `probe --target torch-cpu` adds a top-level
`placement` report. `python -B -m verification.numeric_parity_receipt
REFERENCE_DIRECTORY CANDIDATE_DIRECTORY` compares local outputs from
the unchanged `verification.cpu_placement_receipt` helper. No source
grammar, artifact, target or portable probe changes.

**Semantics and pitfalls.** Eager probe records input/label placement
for the first microbatch, parameter placement before/after the step,
applied gradients, actual loss tensors before/after the last microbatch,
and live optimizer/accumulator buffer metadata after the update.
It checks device strings against the explicitly scoped device;
dtype/shape are actual observations, not blanket assertions about all
intermediates. Frozen parameters still appear but have no optimizer slot.
The comparator checks same fixture/batch/environment, raw update digests,
finite numerical shapes and fixed FP32 per-element tolerance (atol 2e-6,
rtol 2e-5); initial/frozen values require equality. Report max numerical
differences per tensor; no origin attestation or hardware qualification.
Regenerate CPU baseline on the same host/wheel rather than requiring
earlier cross-host serialized equality.

**Files.** `axl/probe.py`, `axl/runtime.py`, `axl/dataset.py`,
new probe and numerical comparison tests, comparator and
[acceptance design and evidence](design/Numeric_Parity_Receipt.md).

**Verified — torch-cpu.** Python 3.12.14, PyTorch 2.7.1+cpu.
Actual f32 AdamW (nonzero frozen bias), f64 momentum and plain SGD
telemetry; four comparison mechanics tests. Seeded same-host pre-change
and candidate control receipt byte-identical,
SHA-256 `c8c2c067b170bd78cc5d803d738adf8c933dd0308e3a7aed523ae9da0ac42048`.
Actual two-control comparison passed all 20 tensor groups, max absolute
error zero; tampered gradient without corresponding digest rejected.
An earlier different-host receipt has tiny numeric differences,
not a reproduction of identical bytes. Full
`python -B -m unittest discover -s tests -v`: 344 tests,
340 passed, four optional skips, zero failures or errors, 284.015
seconds; Python socket audit recorded zero attempts, not OS isolation.

**UNVERIFIED — CUDA.** Actual doctor exit 1 (CPU-only build).
Physical GPU execution, same-device resume, allocation measurement
and device-specific numerical parity remain open.

### 2026-12-28 — Scoped execution placement and restore prevalidation

**Change.** Centralize the actual numeric execution device independently
of source intent and precision; validate checkpoint maps before copying
and exercise a nonzero frozen parameter. Only CPU execution is enabled.

**Syntax.** No changes to AXL source syntax, command targets, capability
declarations, or checkpoint/model formats. Existing CPU fallback remains
explicit. The internal placement scope only accepts `cpu`; unsupported
device requests fail with `E-BACKEND`.

**Semantics and pitfalls.** JSON binding, initializer output, constants,
prebound validation and the environment report use the explicit placement.
The initial seed/draw stays CPU f64, and the CPU sampler remains i64.
Row gathering validates the sampler and data devices without implicit
migration. Direct-trainer and recipe restore share destination validation
and check all shapes/JSON numeric values in a map before copying any
leaf. This prevents partial changes due to a later malformed saved shape
or value; it does not make I/O/allocation failures or multiple maps
transactional. Packed, text and adapter execution are not qualified for
other devices. The companion synthetic nonzero frozen-bias test confirms
forward effect, exact preservation through training and fresh resume,
and absence of gradient/rate/optimizer slots; the complete weight audit
still includes the frozen value.

**Files.** `axl/runtime.py`, `axl/cli.py`, `axl/dataset.py`,
`tests/test_execution_placement.py`,
[Execution placement](design/Execution_Placement.md), CUDA preflight design.

**Verified — torch-cpu.** Python 3.12.14, PyTorch 2.7.1+cpu. Six
initial red tests (including three concrete restore regressions)
and seven final focused tests passed. The frozen ones test confirms
a changed initial forward output versus zero, sixteen ones in the model
and checkpoint after the update/resume, no gradient/rate/moment slot,
and exact two-step model/checkpoint envelopes versus resume.
`python -B -m verification.cpu_placement_receipt NEW_OUTPUT_DIRECTORY`
matched the original f32/f64 same-host receipt exactly
(SHA-256 `22d11a936b788278f75bdfac9970f37378a5c6aed4767338251ba3d6c48b60da`).
Full `python -B -m unittest discover -s tests -v`: 338 tests,
334 passed, four optional Qwen skips, zero errors or failures,
277.577 seconds. Python socket audit recorded no attempts, not proof
of OS-level network isolation.

**UNVERIFIED — CUDA.** Still requires actual synchronized execution,
matched local CPU FP32 control, frozen nonzero leaf and fresh-process
resume on each individually selected GPU. No device was available.

### 2026-12-28 — Explicit CPU placement and fixed-precision training control

**Change.** Harden existing CPU allocation and checkpoint restore paths in
preparation for explicit device selection. No new source syntax or CUDA
model support.

**Syntax.** Existing `runtime cpu f32` or `runtime cpu f64`,
`build --target torch-cpu`, `probe --target torch-cpu` and existing
checkpoint format are unchanged. The reproducible new verification helper
is `python -B -m verification.cpu_placement_receipt NEW_OUTPUT_DIRECTORY`.
Keep its raw synthetic artifacts outside the repository.

**Semantics and pitfalls.** Empty Safetensors and packed weights, CPU
weight-format matrices and quantization scales/zero-points explicitly
allocate on CPU rather than inheriting an ambient PyTorch device. Dataset
restore checks all destination devices and active floating dtypes prior to
copying a map of saved leaves; mismatches are `E-CHECKPOINT` in `resume`
with `parameter`, expected/actual device and dtype. It does not change
artifact identity rules or migrate incompatible prebound weights. Existing
CPU f64 Xavier draw followed by precision cast is preserved. Use the new
same-precision torch-cpu f32 carton control for CUDA comparison rather than
the prior stdlib-cpu f64 experiment. `meta` tests detect placement leakage;
they are not CUDA tests.

**Files touched.** `axl/dataset.py`, `axl/safeweights.py`,
`axl/weight_store.py`, `axl/weight_formats.py`, `tests/test_cpu_placement.py`,
`verification/cpu_placement_receipt.py`, `design/CPU_Placement_Control.md`,
`design/CUDA_Preflight.md`, and the synthetic receipt/digest evidence.

**Verified.** Eight targeted tests pass, including actual red/green empty
buffer, restore destination and matrix placement regressions; real fresh
CLI runs on Python 3.12.14 / PyTorch 2.7.1+cpu yield the same exact first
batch receipt before and after changes for both f32 and f64. The 16-row
f32 loss is 1.2302463054656982 before and 1.0686471462249756 after;
frozen bias unchanged. Uninterrupted two-update vs resumed model and
checkpoint envelopes match byte-for-byte for both dtypes.
Full pinned working-tree regression: 331 tests in 269.475 s, 327 passed,
four optional skips, zero failures or errors. Python socket audit: zero
attempts (not OS-level isolation). The fresh Git archive test is separately
re-run on the committed candidate before publication.

**UNVERIFIED.** Actual CUDA training, cross-device numeric parity and
physical-device allocation/throughput remain gated. Other reference and
nonnumeric execution paths need a separate device audit.


### 2026-12-27 — Explicit CUDA hardware preflight

**Change.** New diagnostic command only; no AXL CUDA model execution or
language grammar changes. CPU targets retain their existing semantics.

**Syntax.** `axl doctor --target torch-cuda [--device-index N] [--text]`.
The ordinal is process-visible. An omitted index selects the sole visible
card only; a multiple-device process needs explicit selection. The report
has scope `hardware-preflight`, `axl_training_supported:false`, no CPU
fallback. Nonzero exit indicates failed or unavailable hardware readiness.

**Semantics and pitfalls.** The diagnostic reports CUDA-enabled library,
device visibility, selection, initialization and a tiny synchronized FP32
matmul/gradient/weight step; this does not execute an AXL recipe. Capability
report lists the diagnostic separately. `plan`, `probe` and `build` still
reject the unsupported CUDA backend. Do not infer full CUDA support from a
device name, CUDA driver version or a hardware-ready receipt.

**Files touched.** `axl/cuda_preflight.py`, `axl/cli.py`,
`tests/test_cuda_preflight.py`, generated `CAPABILITIES.md`,
`AXL_REFERENCE.md`, `design/CUDA_Preflight.md`.

**Verified.** On Python 3.12.14 / PyTorch 2.7.1+cpu, real CUDA doctor refused
with nonzero exit, `cpu_only_build`, no device, zero probes and no fallback.
Without PyTorch it returned `backend_unavailable`. CPU doctor checks
passed; model CUDA plan/probe/build rejected without emitting weights.
Eight targeted tests passed; full pinned regression ran 323 tests in
216.645s: 319 passed, four optional skips, zero failures or errors. Python
socket audit recorded zero attempts (not OS-level isolation). Simulated
control-flow cases do not establish GPU compute.

**UNVERIFIED.** Positive GPU kernel/placement and allocation observations,
actual CUDA AXL model training, same-device resume and CPU/GPU parity await
isolated hardware validation; see the [staged test plan](design/CUDA_Preflight.md).

### 2026-12-27 — Nonlinear numeric authoring and checkpoint proof

**Change.** No new AXL language syntax or runtime behavior. Add a fictional
four-input, three-class carton classifier with a single ReLU hidden layer
and exactly 131 native f64 trainable scalars, a fixed lot-separated evaluation,
and a reproducible fixture/scoring utility.

**Syntax and semantics.** `parameters native`, `xavier_uniform(seed)`,
`add_bias`, `relu`, `cross_entropy`, `accuracy`, `argmax_class`,
`optimizer adamw`, and `trainable [p.*]` compose a complete numeric
model and recipe. Predict through the named entry with saved weights.
Use the identical target and pinned interpreter to resume a checkpoint.

**Pitfalls.** This is a same-author synthetic integration test, not an
independent author qualification, real inspection model, GPU test, or
evidence of LLM generalization. Held-out lots were frozen before training.

**Files touched.** `examples/carton-classifier/`,
`verification/carton_classifier.py`, `tests/test_carton_classifier.py`.

**Verified.** `axl build` on stdlib CPU f64 (Python 3.12.14 -S), 480
updates; 128/128 development and 128/128 held-out predictions, all three
class recalls perfect. Pause at 113 and resume to 480 produced exactly the
same model and checkpoint envelopes, predicted classes and logits.
Full pinned suite 315 executed, 311 passed, four optional skips, zero failures.
See [protocol and reproduction](examples/carton-classifier/RESULTS.md).

### 2026-12-27 — Explicit strict model reload diagnostics

**Change.** No new AXL syntax or numerical behavior. When a saved model
cannot bind because of incompatible source identity, parameter roots,
environment or parameters, the structured `E-MODEL` error identifies the
mismatch categories. Recognized runtime environment fields include saved
and current values and presence flags. Unknown extra environment values
are not echoed.

**Semantics.** Strict replay and source/weight guards stay unchanged.
This diagnostic does not grant cross-runtime compatibility, run a model
under an untested environment, or rewrite an artifact.

**Files touched.** `axl/dataset.py`, `AXL_REFERENCE.md`,
`tests/test_model_environment_diagnostic.py`.

**Verified.** Four dedicated compatibility tests passed. Real CLI on
Python 3.12.16 refused a saved 3.12.14 artifact, with explicit
`environment_mismatches` showing the patch-version difference; the same
artifact reloaded successfully on its pinned Python 3.12.14/PyTorch
2.7.1+cpu environment. No compatibility guard was removed.


### 2026-12-27 — Balanced 6×6 SKU composition study (no language change)

**Change.** Added a fixed 216-update, 18-train/6-development/12-held-out
pair protocol with two Xavier initializations crossed with three
training-order seeds. Models, training objectives and test tables use AXL;
Python orchestrates trials, constructs the balanced input order and records
replay evidence.

**Semantics.** No syntax change. The actual byte-token factorization,
pair-level denominator, separate wording/new-symbol cells and strict typed
wrong-SKU fixture negative control are checked before training. All six
endpoints were evaluated without selecting or tuning on held-out rows.

**Files touched.** `examples/inventory-spec/balanced-grid/`,
`verification/inventory_balanced_grid.py`,
`tests/test_inventory_balanced_grid.py`.

**Verified.** Python 3.12.14/PyTorch 2.7.1+cpu, six crossed runs;
two of six passed all known-symbol pairs across both wordings, worst
held-out pair score 0/12, all four definitions retained in each, new digit
0/2 in all. Teacher-forced expected result score is distinct from actual
tool reply. Full protocol regression 307 run, 303 passed, four optional
skips; no observed Python socket attempts (not OS isolation).
See [complete results](examples/inventory-spec/balanced-grid/RESULTS.md).
No release qualification or raw model upload.


### 2026-12-27 — Crossed-SKU transfer trial (no language change)

**Change.** Added a preregistered, two-seed 192-update test of composition
with six training letter-digit pairs and three held-out pairs. The model,
loss, test table and training recipe remain AXL. Python only generates the
balanced input order and invokes the CLI.

**Semantics.** No syntax change. Alternating minibatches, fixed exposures,
fresh-process scoring, no checkpoint selection or reuse of the earlier
sealed release acceptance rows.

**Files touched.** `examples/inventory-spec/recombination/`,
`verification/inventory_recombination.py`,
`tests/test_inventory_recombination.py`.

**Verified.** Python 3.12.14, PyTorch 2.7.1+cpu, CPU f64, 192 updates per seed.
Both retained 4/4 known definitions; held-out pairs 2/6 and 6/6, new digit
0/4 both. Complete receipts and per-row traces are in
[the study results](examples/inventory-spec/recombination/RESULTS.md).
This is a measured research result; no model qualification claimed.


### 2026-12-27 — Capability snapshot and release reconciliation

**Change.** No new AXL syntax. Added a machine-readable, human-auditable snapshot generated directly by the checkout's `axl capabilities` command.

**Semantics.** `python -BS -m verification.capability_snapshot` fails if the checked-in snapshot is missing or stale. `--write` explicitly regenerates it. This is advertised static capability, not numerical or training evidence. A particular recipe still needs `plan`, `probe`, and acceptance tests.

**Files touched.** `verification/capability_snapshot.py`, `tests/test_release_capabilities.py`, `CAPABILITIES.md`, README, reference, status, and this audit log.

**Verified.** Python 3.12.16, Linux, site-packages disabled: `python -BS -m unittest -v tests.test_release_capabilities` passed both tests. The tests also reject a missing and stale snapshot and compare the generated JSON with the actual CLI. The November 25–26 reports remain historical, not verified current code.


### 2026-11-26 — Benchmark of the `stdlib-cpu` backend against other implementations (no language change)

**Change.** Added `benchmarks/llm_training/` (README, RESULTS, runner, five model files). No syntax, operator, backend or planner behaviour changed, so the grammar and capability tables above are unchanged. The only AXL source in it is `block_axl.py`, a one-block causal transformer using `embedding`, `@`, `causal_weights`, `batch_matmul`, `relu`, `+` and `masked_cross_entropy`, all already in the language; it trains with `--target stdlib-cpu`.

**Measured (on one throttling laptop; losses checked equal before any timing; see `RESULTS.md` for protocol and limits).** One training step, 16x8x16x8 and 32x16x32x16: `stdlib-cpu` is about 10 to 12 times slower than hand-written plain Python and about 320 to 360 times slower than scalar C#. The same compiled graph run forward over plain floats costs 1.01 to 1.12 times the hand-written Python, so the cost is the per-number `Dual` object of the reference backend, not the typed graph. Counted work: a training step is 2.006 forward passes of multiplies.

**Not measured, and labelled UNVERIFIED in the files.** `block_numpy.py`, `block_torch.py` and the `torch-cpu` AXL row have never been executed (no NumPy or PyTorch on the machine). No comparison with NumPy or PyTorch is claimed anywhere. The C# is scalar (no SIMD available), models are a few thousand parameters, no GPU.

**For an AI reading this.** To fill the gap, run `python benchmarks/llm_training/run.py` where PyTorch and NumPy are installed; the runner drops any implementation whose loss differs from plain Python by more than 1e-9.

### 2026-11-26 — UTF-8 byte text recipes run on `stdlib-cpu` (`recipe:corpus` removed for byte corpora)

**Change.** A text `training` recipe that declares a `corpus` and uses the `utf8_bytes` tokenizer now plans and trains on `stdlib-cpu`. Before this entry `plan` reported `recipe:corpus` as an `E-CAPABILITY` blocker for every text recipe. **No syntax changed**, so the expression grammar above is unchanged. `--stream-text` on this backend is now refused (see below).

**Syntax.** Exactly as before. For example `examples/starter-text/model.axl`: `text bytes { tokenizer utf8_bytes documents lines padding right context 8 }` and `training fit_data { corpus "train.jsonl" validation "validation.jsonl" fields { document "message" } parameters native text bytes loss loss trainable [p.table] lr 0.2 batch_size 2 epochs 4 seed 17 shuffle true }`.

**Semantics.**
- The corpus is read by the existing `axl/corpus.py`, which needs no PyTorch. Each document becomes `[BOS, bytes..., EOS]` (`BOS=256`, `EOS=257`, padding `258`), cut into windows of `context` tokens, right-padded, with next-token targets and a 0/1 mask. A byte of a multi-byte character is its own token, so `café` is five tokens, not four. A long document spans several windows.
- Training and evaluation use the same loop, optimizers, shuffle, checkpoint format and resume rules as a numeric recipe, so SGD, momentum, AdamW, parameter groups and validation selection all apply. The loss is `masked_cross_entropy`, averaged over the active (unpadded) tokens of the whole batch.
- An `interleave` corpus mix is read in round-robin order by each component's `take`: two components of `take 1` over `a1 a2 a3` and `b1 b2` give `a1 b1 a2 b2 a3`.
- Starting weights come from the model's own initializers (`parameters native`). The checkpoint binds the corpus content, so a changed corpus cannot resume an old checkpoint (`E-CHECKPOINT`).
- The planner's `recipe:corpus` blocker now means "a corpus this backend cannot read": it still fires for a subword (BPE) tokenizer, which is not ported.
- **`--stream-text` is refused on `stdlib-cpu`.** Before this entry `plan`, `build` and `probe` accepted the flag with `--target stdlib-cpu` and **silently ignored it**, loading every window into memory, which breaks the bounded-memory property the flag asks for. They now report `recipe:stream_text` as an `E-CAPABILITY` blocker located at the `corpus` declaration, and write no model.

**Pitfalls for an author.**
- **Only four shipped recipes unlock, not all the text recipes.** `plan --target stdlib-cpu` passes for 17 of the 26 recipes in the shipped examples, up from 13. The four newly passing are `starter-text`, `orders`, `train_dispatch` and `shared_decoder`. Of the 12 shipped recipes that declare a corpus, 10 use bytes. The other six byte recipes are **blocked by something else, not by the corpus**: `docks` (three recipes) and `import_tiny` by `recipe:from_model`, and `tiny_lora` and `tiny_workflow` by `recipe:adapter` and `recipe:from_model`. The two `hybrid13` recipes still report `recipe:corpus` because they use a BPE `tokenizer.json`; they also need six unported hybrid operators and `recipe:from_weights`.
- **A recipe that plans is not necessarily practical to run here.** One `orders` update took about 28 seconds (6 updates in 168 s; its recipe is 720 updates, so about five and a half hours, not run), and one `shared_decoder` update about 11 seconds (2 updates in 22 s). Neither was run to completion, so no claim is made that they reach their accuracy bars on this backend. They were started and checkpointed correctly.
- **Bad files.** A missing corpus or validation file and a file that is not valid UTF-8 exit with code 1 and a structured `E-RUNTIME` through the real command line, with no traceback and no model written. Calling `command()` from Python raises the raw exception instead.
- **The same text may not appear in both splits** (`E-SPLIT`), an empty corpus is `E-CORPUS`, and a mapped document that is not a string or is missing is `E-FIELD`. When writing a test corpus, note that `rack B` is in the starter validation file.

**Files touched.** (Working copy first; merged to the repository after verification.)
- `axl/portable_recipe.py` — a recipe with a `corpus` reads through `read_dataset` with `text_recipe` set, with no `axl-dataset-1` manifest; a numeric recipe is unchanged.
- `axl/targets.py` — the `recipe:corpus` blocker applies only to a subword tokenizer; a new `recipe:stream_text` blocker for `--stream-text` on `stdlib-cpu`.
- `tests/test_portable_corpus.py` — new, 21 tests (20 run, 1 skips without PyTorch).
- `tests/test_portable_text_ops.py` — `test_the_starter_text_recipe_is_still_blocked_on_its_corpus_not_on_an_operator` asserted the old blocker, which this entry removes. It is now `test_the_starter_text_recipe_plans_on_stdlib_cpu_with_its_operators_as_requirements`.
- `AXL_REFERENCE.md` — the text-recipe paragraph describes byte corpora and states the BPE and `--stream-text` limits.

**Verification.** Python 3.12.10, Windows, no PyTorch installed.

| Claim | Status | Evidence |
|---|---|---|
| The windows equal an independent cut of the raw text | **Verified** | `tests.test_portable_corpus.Replay`, compared with `preview` for tokens, targets and mask. |
| **The real shipped `starter-text` recipe trains to a table bit-identical to an independent replay.** The replay is written from the raw text with no AXL code: byte windows, masked loss over active tokens, the documented shuffle and the SGD update | **Verified** | All 67,081 values of the 259x259 table equal, maximum difference `0.0`. Per-epoch training loss `5.5257, 5.4946, 5.4634, 5.4323` and validation loss `5.5416, 5.5212, 5.5059, 5.4907`, matching to 12 decimals in the test. The untrained loss is `ln(259) = 5.5568`. |
| A long document across several windows, and multi-byte UTF-8 text, train identically to the replay | **Verified** | `test_a_long_document_spans_several_windows_and_multibyte_text_is_cut_by_bytes`. |
| An `interleave` mix trains identically to the replay of its round-robin order | **Verified** | `Interleaved`. |
| Resuming after 1, 3, 5 and 7 updates is bit-identical to an uninterrupted run; a changed corpus is refused with `E-CHECKPOINT`; a recipe without momentum writes the plain `axl-stdlib-recipe-sgd-1` checkpoint | **Verified** | `CheckpointResume`, 3 tests. |
| Overlapping splits, an empty corpus and a non-string or missing document field are refused with coded faults; a missing or non-UTF-8 file exits 1 with a structured error and no traceback | **Verified** | `Failures`, 5 tests. |
| `--stream-text` is refused on `stdlib-cpu` for `plan`, `build` and `probe`, with a located blocker and no model written | **Verified** | `test_stream_text_is_refused_on_stdlib_cpu_instead_of_being_silently_ignored`. |
| The four pure-corpus shipped recipes plan; the other byte recipes report their real blockers; the BPE recipes still report `recipe:corpus` | **Verified** | `Plan`, 5 tests; recipe counts from `plan` on all 26 recipes: 13 before, 17 after, 0 regressions. |
| **The real `shared_decoder` recipe** (imports `order_model.axl`, repeats one shared block twice, parameter group on the embedding) runs updates and writes a correct checkpoint | **Verified** | 2 updates in about 22 s; plain-SGD checkpoint format with the three parameter records. Not run to completion. |
| **The real `orders` recipe** (momentum 0.85, 19 trainable leaves) runs updates and writes a correct momentum checkpoint | **Verified** | 6 updates in 168 s; `axl-stdlib-recipe-momentum-1` with a velocity for all 19 leaves. **Not run to completion**, so its example bar of `held_out >= 0.88` was not measured. |
| No existing program changed meaning, and no regression in the existing suite | **Verified** | All 43 examples compile to identical typed output; per-test outcomes of the existing tests are identical before and after (168 failing rows both times), except the one test updated above. |
| `stdlib-cpu` and `torch-cpu` agree on a text recipe and its restart, including through `verify` | **UNVERIFIED** | `UnverifiedTorch` runs `verify --backends torch-cpu stdlib-cpu`. Never executed: PyTorch is not installed. |
| A subword (BPE) tokenizer recipe runs on `stdlib-cpu` | **Not supported** | Still blocked by `recipe:corpus`; the tokenizer is not ported. |

To close the UNVERIFIED row, install `torch==2.7.1+cpu` and run `python -m unittest tests.test_portable_corpus -v`, then append a new entry with the result.

### 2026-11-26 — SGD momentum in `stdlib-cpu` recipes

**Change.** A `training` recipe may now declare `momentum` and run on `stdlib-cpu`. Before this entry the planner reported `optimizer:momentum` as an `E-CAPABILITY` blocker. **No syntax changed**, so the expression grammar above is unchanged; `momentum` was already a valid recipe field.

**Syntax.** Exactly as before, in a `training` block: `lr 0.065 momentum 0.6 batch_size 4 epochs 25`. `momentum` belongs to SGD, so combining it with `optimizer adamw` is still `E-OPTIMIZER`.

**Semantics.**
- The update is the one `torch-cpu` applies in `axl/runtime.py`: heavy-ball momentum **without dampening**. For each trainable leaf, `v = momentum * v + g`, then `w = w - lr * v`, with `v` starting at zero. `lr` is the recipe's rate after any parameter-group scale (`lr_scale`), applied to the step and not to the velocity.
- `momentum 0` is plain SGD and takes the original code path, so its results are bit-identical to before.
- The velocity is part of the training state. A checkpoint of a momentum recipe has the format name `axl-stdlib-recipe-momentum-1` and stores one velocity per trainable leaf under the key `velocity`, with the same `{shape, data}` layout the moments use. A resumed run restores it, so interrupting and resuming at any point gives weights bit-identical to an uninterrupted run.
- The key is `velocity`, not `moments`, because that is where `torch-cpu` keeps it. `moments` stays AdamW's, and a momentum run records no optimizer state in its per-update audit trace, exactly as `torch-cpu` does, so that `verify` does not report a spurious "Missing optimizer state".
- A momentum checkpoint cannot resume a plain SGD or AdamW recipe, nor a momentum recipe with a different `momentum` value. All are refused with `E-CHECKPOINT`.
- A velocity that becomes infinite stops the run with `E-NUMERIC` ("Nonfinite momentum velocity"); a parameter that overflows does too, and no model is written.

**Pitfalls for an author.**
- **This unlocks fewer shipped recipes than momentum alone suggested.** `plan --target stdlib-cpu` passes for 13 of the 26 recipes in the shipped examples, up from 8. Twelve shipped recipes declare `momentum`, and five of them are the newly passing ones: `recall`, `order_recall`, `key_value`, `jobs` and `job_tests`. The other **seven momentum recipes are still blocked, by other things**: `orders` and `train_dispatch` by `recipe:corpus`; `tiny_lora` and `tiny_workflow` by `recipe:corpus`, `recipe:adapter` and `recipe:from_model`; and the three `docks` recipes (`dock_head`, `dock_full`, `dock_replay`) by `recipe:corpus` and `recipe:from_model`. Of the 13 recipes that remain blocked, the other six do not use momentum: `starter-text` and `shared_decoder` (`recipe:corpus`), `import_tiny` (`recipe:corpus`, `recipe:from_model`), `select_epoch` (`recipe:accumulate`), and the two `hybrid13` recipes (hybrid operators, adapters, `recipe:from_weights`).
- **A recipe that plans is not necessarily practical to run here.** The pure-Python backend took 33 seconds for 12 updates of `order_recall` (1,152 rows, batch 96, about 2.7 s per update), so its 600-update recipe would take on the order of half an hour or more and was not run to completion. `recall` (32 rows) and `jobs` (11 rows) finish in about a second.
- The `torch-cpu` and `stdlib-cpu` checkpoints are separate formats, as for AdamW. Use the same backend for `--resume`.
- `accumulate`, `clip_norm`, `warmup`, `decay_to`, adapters and text corpora remain outside the portable recipe subset, each reported by its own `recipe:*` blocker.

**Files touched.** (Working copy first; merged to the repository after verification.)
- `axl/portable_momentum.py` — new: `PortableMomentum`, with the same `update`, `snapshot` and `restore` interface as `PortableAdamW`, plus two class attributes `key` and `in_audit_trace`.
- `axl/portable_adamw.py` — adds the matching attributes `key = "moments"` and `in_audit_trace = True`. No behavior change.
- `axl/portable_recipe.py` — builds `PortableMomentum` when an SGD recipe has `momentum`, gives it its own checkpoint format, and reads the checkpoint key and audit-trace behavior from the optimizer instead of hard-coding `moments`. `portable.run_inputs` is unchanged: it already accepted one stateful optimizer, under the keyword `adamw`, which now means "the stateful optimizer" for either class.
- `axl/targets.py` — `optimizer:momentum` is no longer an `stdlib-cpu` blocker.
- `axl/cli.py` — `capabilities` describes momentum and adds an `sgd_momentum` field. `recipe_optimizers` stays `["sgd","adamw"]`, which are the compiler's optimizer names.
- `tests/test_portable_momentum.py` — new, 24 tests (23 run, 1 skips without PyTorch).
- `tests/test_portable_recipes.py` — `test_plan_rejects_unsupported_controls` used `momentum` as its example of an unsupported control, which this entry makes false. It now covers the four controls still unsupported (`accumulate`, `clip_norm`, `warmup`, `decay_to`), each by its own blocker.
- `AXL_REFERENCE.md` — the portable-recipe paragraph describes momentum and no longer lists it as outside the subset.

**Verification.** Python 3.12.10, Windows, no PyTorch installed.

| Claim | Status | Evidence |
|---|---|---|
| A momentum recipe plans with no blockers; plain SGD still reports `optimizer:sgd`; momentum with AdamW is still `E-OPTIMIZER` | **Verified** | `tests.test_portable_momentum.Plan`, 4 tests. |
| The build equals an independent heavy-ball replay exactly, for `momentum` 0.5, 0.9 and 0.25, with a partial last batch, with and without shuffling | **Verified** | `Replay`, 6 tests, compared with `assertEqual`, not a tolerance. The replay is written from the definition with the documented `splitmix64-fisher-yates-v1` shuffle. Example: `starter-numeric` with `momentum 0.5` gives `[2.0020898665309663, 2.989771973074181]` from both. |
| Resuming after 1, 2, 5, 9 and 19 updates gives weights bit-identical to an uninterrupted run, and the checkpoint holds the velocity a replay predicts | **Verified** | `CheckpointResume`, 6 tests. |
| Ten kinds of damaged velocity, a stale hash, a checkpoint of another optimizer, and a different `momentum` value are all refused, and no model is written | **Verified** | `CheckpointResume`; `E-CHECKPOINT`, and `E-ARTIFACT` for the stale hash. |
| The tests would catch the bugs most likely in this feature | **Verified** | Mutation check, run by hand: a resume that discards the saved velocity fails 5 subtests, dampened momentum `v = m*v + (1-m)*g` fails 3, and a `1e-7` relative error in the step fails 3. The intact code passes. |
| Parameter groups scale the step and not the velocity; a diverging run stops with `E-NUMERIC` and writes no model; selection, `probe` and `--audit-updates` work with momentum; the AdamW audit trace is unchanged | **Verified** | `Interactions`, 6 tests. |
| **The real shipped `examples/jobs.axl`** (`lr 0.065`, `momentum 0.6`, batch 4, 25 epochs, 11 rows so a partial batch of 3) matches an independent replay, and interrupting after 31 updates and resuming matches too | **Verified** | Weights `[1.999999995769155, 3.0000000140501233]` from the full build, the resumed build and the replay, all equal. |
| **The real shipped `examples/recall.axl`** recipe (`momentum 0.5`) trains to completion | **Verified** | `build --recipe recall --target stdlib-cpu`: 128 updates in about 1.2 s; training loss `1.0294 -> 0.0072`; training and validation accuracy `1.0` (from `0.84` and `0.625`), which meets the example's own `held_out_accuracy >= 0.95` bar. |
| The real `order_recall` recipe starts, runs updates and writes a correct momentum checkpoint | **Verified** | 12 updates in 33 s; checkpoint format `axl-stdlib-recipe-momentum-1` with a velocity for all six trainable leaves. **Not run to completion** (see the pitfalls). |
| The AdamW and plain-SGD paths are unchanged | **Verified** | The 14 independent checks (including the AdamW replay against `ADAMW_ACCEPTANCE.md`'s published numbers) and the per-test outcomes of `test_portable_adamw` and `test_portable_recipes` are identical to the baseline. |
| No existing program changed meaning, and no regression in the existing suite | **Verified** | All 43 examples compile to identical typed output; per-test outcomes of the existing tests are identical before and after (168 failing rows both times), except the one test updated above. |
| `stdlib-cpu` and `torch-cpu` agree on a momentum recipe and its restart, including through `verify` | **UNVERIFIED** | `tests.test_portable_momentum.UnverifiedTorch` runs `verify --backends torch-cpu stdlib-cpu`. Never executed: PyTorch is not installed. The key naming and the audit-trace layout were chosen from reading `axl/dataset.py` and `axl/recipe_verify.py`, not from running them together. |

To close the UNVERIFIED row, install `torch==2.7.1+cpu` and run `python -m unittest tests.test_portable_momentum -v`, then append a new entry with the result.

### 2026-11-26 — Sequence operators run on `stdlib-cpu`: `time_at`, `gather_time`, `cumsum`, `expand_kv_heads`, paired accuracy

**Change.** Seven more operators that already worked on `torch-cpu` now also run on `stdlib-cpu`, with gradients where they have any: `time_at`, `gather_time`, `cumsum`, `cumsum_time`, `expand_kv_heads`, `paired_accuracy` and `paired_accuracy_by_id`. **No syntax changed**, so the expression grammar above is unchanged. Only the two hybrid models still need PyTorch for operators.

**Syntax.** Exactly as before:
- `time_at(x, i)` — `[B,T,F]` to `[B,F]`, the step at literal position `i`; a negative `i` counts from the end, so `time_at(x, -1)` is the last step. A position outside `-T..T-1` is `E-INDEX` at check time.
- `gather_time(x, positions)` — `[B,T,F]` and an `i64` `[B]` to `[B,F]`, a different step per row. A position outside `0..T-1` is `E-INDEX` at run time; a negative position is rejected, not counted from the end.
- `cumsum(x, axis=A)` and `cumsum_time(x)` — a running sum along the named axis.
- `expand_kv_heads(x, H)` — `[B,Hkv,T,D]` to `[B,H,T,D]`, repeating each key/value head for the query heads that share it. `H` must be a positive multiple of `Hkv`, otherwise `E-HEADS`.
- `paired_accuracy(logits, labels, pair_ids)` — the fraction of pairs in which both members are classified correctly. Every pair ID must occur exactly twice (`E-PAIR`). With two arguments it pairs consecutive rows and needs an even row count. The three-argument form reaches the backend as `paired_accuracy_by_id`.

**Semantics.**
- Forward values come from the existing independent reference interpreter. The new work is the reverse-mode rules in `axl/portable_reverse.py` and the registration in `axl/portable.py`.
- `time_at` and `gather_time` send the gradient to exactly the step they read; every other step receives exactly zero.
- `cumsum`: `y_i = y_(i-1) + x_i` along the axis, so `x_j` receives the sum of the incoming gradient at every position `i >= j`, a reversed running sum. For `loss = sum(cumsum(x) * w)` with `w = [1,10,100,1000]` the gradient is `[1111,1110,1100,1000]`.
- `expand_kv_heads`: each key/value head receives the **sum** of the gradients of the query heads that share it.
- `paired_accuracy` and `paired_accuracy_by_id` are metrics with no gradient. They join `accuracy`, `masked_accuracy` and `argmax_class` in the set the reverse pass skips, so they may sit inside a loss function without disturbing it.

**Pitfalls for an author.**
- **The example's own native tests mostly cannot run on `stdlib-cpu`, for reasons unrelated to these operators.** `recall.axl` and `order_recall.axl` declare tests that bind to a saved model trained on `torch-cpu`; `stdlib-cpu` correctly refuses to load it with `E-MODEL` ("Source, runtime or parameter roots differ from the saved model"). Tests that assert on `grad(...)` or on `time_at(result, i)` fail with `E-CAPABILITY` because the portable test runner accepts only `assert result == literal` or `result ~= literal`. The expected values in those tests were checked directly instead (see the table).
- **Recipes remain a separate boundary from operators.** `recall.axl`, `order_recall.axl` and `key_value.axl` all declare `momentum`, which `stdlib-cpu` does not support (`optimizer:momentum`). Train them with `train` on a fixed batch.
- **`gather_time` does not accept a negative position**, while `time_at` does. Use `time_at` for "the last step" with a literal index.
- Operators still unsupported on `stdlib-cpu`, across all 43 shipped examples, are exactly: `causal_conv1d`, `delta_decay`, `gated_delta`, `one_plus`, `rope`, `slice_last`. They are used only by `hybrid13/hybrid.axl` and `qwen35-text/text.axl`.
- Incremental decoding is unchanged: this work touched only the `stdlib-cpu` backend.

**Files touched.** (Working copy first; merged to the repository after verification.) Both source edits are purely additive.
- `axl/portable.py` — seven names added to the stdlib operator set.
- `axl/portable_reverse.py` — reverse-mode rules for `time_at`, `gather_time`, `cumsum`, `cumsum_time` and `expand_kv_heads`; the two paired-accuracy operators join the skipped metrics.
- `tests/test_portable_sequence_ops.py` — new, 36 tests (35 run, 1 skips without PyTorch).
- `tests/test_portable_ports.py` — one "still rejected" test changed from `cumsum` (now ported) to `one_plus`, because it asserted the opposite of this change.
- `AXL_REFERENCE.md` — operator list updated.

**Verification.** Python 3.12.10, Windows, no PyTorch installed.

| Claim | Status | Evidence |
|---|---|---|
| Capability layer accepts all seven, and the three-argument `paired_accuracy` compiles to `paired_accuracy_by_id` | **Verified** | `tests.test_portable_sequence_ops.Capability`, 4 tests. |
| `stdlib-cpu` values match hand calculation: `time_at` with positive, negative and from-the-start indices; per-row `gather_time`; `cumsum` over each of the three axes of a rank-three tensor; head expansion; pair counting with interleaved IDs | **Verified** | `Values`, 13 tests. |
| Reverse-mode gradients match an independent central difference and the independent forward mode | **Verified** | `Gradients`, 10 tests, to 6 or 7 places, including `cumsum` over every axis, unread time steps getting exactly zero, and head expansion summing shared heads. |
| A decoder with grouped-query attention, `expand_kv_heads` and `time_at` has correct gradients for all five weight matrices | **Verified** | `test_a_decoder_with_grouped_query_attention_has_correct_gradients`. |
| **The real shipped `examples/key_value.axl`** (two decoder blocks, width 24, positions, `gather_time`) trains with a strictly falling loss, and its own `score` and `pairs` metrics reach `1.0` | **Verified** | `ShippedExamples`, learning rate `0.02`, 12 steps: loss `2.9377 -> 0.1036` before the last update and `0.0936` after it; `next_token` returns `[5,1,8,7]`, exactly the labels. |
| The same model's gradients match a central difference | **Verified** | Largest entry of each of 6 leaves, relative error under `1e-6`. |
| **The real shipped `examples/shared_decoder.axl`** (imports `order_model.axl`, one block repeated twice, one shared kv head expanded to two query heads, output head tied to the embedding) has correct gradients for every leaf | **Verified** | Worst relative error `4.17e-09` over all 10 leaves, including the embedding that is used twice. A direct check of the same run; `ShippedExamples` asserts every leaf has a nonzero gradient and the loss falls. |
| The real shipped `examples/recall.axl` (embedding, `cumsum`, `time_at`) trains | **Verified** | Loss `2.2138 -> 0.6113` over 6 steps. |
| `recall.axl` asserts `grad(weights) == [[1,1],[3,3],[0,0]]` for repeated embedding IDs, and `order_recall.axl` asserts exact causal-mask values | **Verified** | Both reproduced exactly on `stdlib-cpu` by running the example's own source: the repeated-ID gradient in both gradient modes, and the mask rows `[1,0,0]`, `[0.5,0.5,0]` and `[1/3,1/3,1/3]` with maximum error `0.0`. |
| The examples' own native tests are refused on `stdlib-cpu` for stated reasons, not because of an operator | **Verified** | `E-MODEL` for the torch-trained `recall.model.json`, `E-CAPABILITY` for `grad(...)` assertions. Asserted in `test_the_examples_own_native_tests_are_refused_...`. |
| More shipped examples pass the `stdlib-cpu` capability check | **Verified** | Using each tree's own `supported()`: 36 of 43 before, 40 of 43 after, 0 regressions. Newly supported: `key_value`, `order_recall`, `recall`, `shared_decoder`. The other 3 are the two hybrid models and `qwen35-tokenizer/text.axl`, which does not compile on this machine (a missing optional dependency, the same fault as before). |
| No existing program changed meaning, and no regression in the existing suite | **Verified** | All 43 examples compile to identical typed output; per-test outcomes of the existing tests are identical before and after (168 failing rows both times). |
| `stdlib-cpu` and `torch-cpu` agree on these operators' values and gradients | **UNVERIFIED** | `UnverifiedTorch` (1 test) compares them. Never executed: PyTorch is not installed. |

To close the UNVERIFIED row, install `torch==2.7.1+cpu` and run `python -m unittest tests.test_portable_sequence_ops -v`, then append a new entry with the result.

### 2026-11-26 — Verification pass on `stdlib-cpu` (no language change)

**Change.** None to the language or the runtime. This entry records what was checked against independent code, what was found, and what could not be measured. One new test file, `tests/test_portable_independent_checks.py`, keeps the checks true.

**Syntax.** Unchanged.

**What was checked, each against code written without reference to AXL's implementation.**
- **SGD and the shuffle.** `examples/starter-numeric` trained with `build` gives weights `[2.091635570369082, 2.645097335347027]`. A plain-Python replay of the documented `splitmix64-fisher-yates-v1` shuffle, batching and mean-squared-error update gives the same two numbers with a difference of exactly `0.0`, and `predict` reproduces them.
- **AdamW.** `examples/jobs_adamw.axl` runs 240 updates. Textbook AdamW (bias-corrected moments, decoupled decay) reproduces every number published in `ADAMW_ACCEPTANCE.md`: first-update loss `21.75` to `20.334000001546972`, gradient `[-10.5, -7.5]`, second moments `[0.11025, 0.05625]`, final weights `[1.99995470139154, 3.0000228987052373]` against `[1.9999547013915402, 3.0000228987052373]` (agreement to about `1e-16`).
- **Checkpoint and resume.** Interrupting that AdamW run after 1, 2, 7, 100 and 239 updates and resuming gives final weights bit-identical to the uninterrupted run every time. A checkpoint with a stale hash is refused with `E-ARTIFACT`. A checkpoint altered and re-hashed consistently is refused by a second layer: `E-CHECKPOINT` for a bad step, signature, moment, cursor or missing field, and `E-INPUT` for bad weights. No model is written from any damaged checkpoint.
- **Numeric edges.** `sigmoid`, `silu`, `tanh` and `exp` agree with Python's `math` library to `1e-12` relative at inputs from `-745` to `745`. `1/5e-324`, `1e10/1e-300` and `1e308*10` are `E-NUMERIC`, never `inf`. `softmax([1e308,-1e308])` is `[1,0]` and `cross_entropy` on logits `[800,-800]` is exactly `1600`. Negating `0.0` gives `-0.0`. The gradient of `rms_norm` at an all-zero row is `1000` per element, which is the true slope `1/sqrt(eps)` for `eps=1e-6`, confirmed by a central difference.
- **Work done.** Counted, not timed: `[N,N]@[N,N]` performs exactly `N^3` multiplies and `N^3 + N^2` adds (the extra `N^2` is `sum_all`'s accumulator). A `train` step performs exactly twice the forward arithmetic, because it evaluates the forward pass again after the update to report `after`. The reverse pass adds no dual-number arithmetic. The reverse pass itself costs about `0.02` to `0.06` seconds for `N` from 48 to 72, small beside the forward pass.
- **Real models.** The shipped `order_model.axl` (two blocks, width 24, 259-token vocabulary) has gradients matching a central difference to `1.03e-08` across 6 leaves. The whole-model gradient pass takes about `0.35` seconds.
- **The failing rows in the existing suite.** The suite records 173 failure, error and subtest-failure events, which are 166 distinct failing tests (the "168 failing rows" used elsewhere in this log counts rows slightly differently and is stable at 168 in every before-and-after comparison). Of the 166 tests, 143 name the missing PyTorch in their final error line. The other 23 were each checked: 21 raise the PyTorch fault inside the test process, and the last two (`test_terminated_writer_recovers_last_committed_update` and `test_both_blocks_update_and_resume_same_next_batch`) spawn a subprocess that exits with `E-BACKEND: PyTorch could not be loaded`, confirmed by running their exact commands. So the statement that every one fails only because PyTorch is absent is verified per test, not assumed.
- **Hostile input.** 32 malformed programs and inputs (empty file, unbalanced parentheses, unknown names, ragged tensors, `NaN` and `Infinity` in JSON, 200-deep parentheses, a 500-term expression, CRLF and tab whitespace, wrong language tag) all fail with a coded fault, and the parse and name faults carry a source line and column. Deep nesting and long chains run correctly.

**Findings, none of them a defect that needed a code change.**
- **Errors about the input file are not located, by design.** `E-INPUT`, `E-SHAPE` and `E-ENTRY` describe the inputs file and the command line, so they have no source position.
- **File problems become a generic `E-RUNTIME`.** Through the real command line, a source file that is not valid UTF-8 (Latin-1, or UTF-16 as many Windows tools save it), an input file that is not valid JSON (trailing comma, truncated, empty), a missing file, and a checkpoint holding `inf` or `nan` all exit with code `1`, print a structured `{"code": "E-RUNTIME", "phase": "host", ...}` and no traceback, and write no output. The message is Python's own wording. A more specific code such as `E-JSON` or `E-ENCODING` with the file name would help an AI author act on it, but that changes the diagnostic contract and no test or document asks for it, so it was left alone and is listed here as a suggestion. Calling `command()` from Python, as the test suite does, raises the raw exception instead; only `main()` converts it.
- **A UTF-8 byte-order mark is accepted** in both the source and the input JSON. A non-ASCII identifier is rejected with `E-NAME`; non-ASCII text in comments is fine.

**Pitfalls for an author.**
- **Timing on the authoring machine is unreliable.** An AXL-free busy loop runs at a steady `0.122` s for 24 rounds and then becomes about five times slower and stays slow, even after 20 seconds of rest. A measured "cliff" in matmul training time (`0.34` s at `N=48`, `2.76` s at `N=64`) was this throttling and not a property of AXL: the per-phase timings, taken while the machine was still fast, scale smoothly. No claim in this log depends on a wall-clock measurement, and the new tests count work instead. Real timing should be taken on the machine with PyTorch.
- `profile` and `plan` need a declared training recipe, so they cannot be pointed at a file that has none.

**Files touched.**
- `tests/test_portable_independent_checks.py` — new, 14 tests, all passing.
- `AXL_CHANGELOG.md` — this entry.

**Verification.** Python 3.12.10, Windows, no PyTorch installed.

| Claim | Status | Evidence |
|---|---|---|
| SGD, the documented shuffle, batching, MSE gradient and `predict` reproduce an independent replay exactly | **Verified** | `SGDReplay`, 3 tests; weights equal with `assertEqual`, not a tolerance. |
| `jobs_adamw.axl` matches textbook AdamW and every number published in `ADAMW_ACCEPTANCE.md` | **Verified** | `AdamWReplay`, 1 test. |
| Resuming at five different points reproduces the uninterrupted weights bit for bit | **Verified** | `CheckpointResume.test_resuming_at_any_point_is_bit_identical_to_an_uninterrupted_run`. |
| A damaged checkpoint is refused with a coded fault and writes no model, with a stale hash and with a consistent one | **Verified** | `CheckpointResume`, 2 tests covering 18 different damages. |
| Elementwise operators, overflow, huge logits, signed zero and the degenerate `rms_norm` gradient behave correctly at the limits of f64 | **Verified** | `NumericEdges`, 5 tests. |
| Matmul and the training step do exactly the minimum arithmetic | **Verified** | `WorkCounts`, 2 tests, counting `Dual.__add__` and `Dual.__mul__` calls. |
| No existing program changed meaning, and no regression in the existing suite | **Verified** | All 43 examples compile to identical typed output; per-test outcomes of the existing tests are identical before and after (168 failing rows both times). |
| Every one of the 168 failing rows fails only because PyTorch is absent | **Verified** | Checked per test, as above. |
| `torch-cpu` agrees with any of the above | **UNVERIFIED** | PyTorch is not installed. |
| Wall-clock speed, and how it compares with PyTorch | **UNVERIFIED** | Not measurable here: the machine throttles. Take it on the PyTorch machine. |

### 2026-11-25 — Attention runs on `stdlib-cpu`: `batch_matmul`, `causal_weights`, `add_positions`, `masked_accuracy`

**Change.** Four more operators that already worked on `torch-cpu` now also run on `stdlib-cpu`, with gradients where they have any. Together with the earlier ports, the shipped decoder language models now train on `stdlib-cpu` with no PyTorch. **No syntax changed**, so the expression grammar above is unchanged.

**Syntax.** Exactly as before:
- `batch_matmul(a, b)` — `[..,R,K]` by `[..,K,C]` over matching leading axes (rank 3 or 4).
- `causal_weights(q, k)` — `[B,T,D]` or `[B,H,T,D]` to `[..,T,T]`: row `t` is `softmax(q_t . k_s / sqrt D)` over the keys `s <= t`, and exactly `0` for `s > t`.
- `add_positions(x, table)` — `x` is `[B,T,D]`, `table` is `[Capacity,D]` with `Capacity >= T`; adds table row `t` at time `t`. A longer sequence is `E-POSITION`.
- `masked_accuracy(logits, targets, mask)` — the fraction of active tokens whose argmax equals the target. A metric: it has no gradient.

**Semantics.**
- Forward values come from the existing independent reference interpreter. The new work is the reverse-mode rules in `axl/portable_reverse.py` and the registration in `axl/portable.py`.
- `causal_weights`: the gradient flows through the softmax over the eligible prefix only. The first query attends to itself alone, so its row is the constant `1` and contributes zero gradient to `q` and `k`. A single-token sequence gives zero gradient to both.
- `add_positions`: the input passes straight through, and table row `t` receives the sum over the batch of the gradient at time `t`. Table rows beyond `T` receive exactly zero.
- `batch_matmul`: independent matrix products, one per leading index.
- `masked_accuracy` is skipped by the reverse pass like `accuracy` and `argmax_class`, so it may appear in a loss function without disturbing the gradient.
- **Limits of the `stdlib-cpu` `causal_weights`.** The reference interpreter has no `offset` argument and no grouped-query heads (queries and keys must have the same head count). `torch-cpu` supports both, so a program using them still needs PyTorch.

**Pitfalls for an author.**
- **A too-large learning rate stops cleanly.** On the shipped `order_model`, `lr 0.5` on all 19 parameter leaves diverges (the loss before each update is `5.54`, `3.73`, `17.0`) and within 10 steps fails with `E-NUMERIC` ("Nonfinite adjoint") at a source line, rather than continuing with `nan`. `lr 0.02` on 15 leaves falls strictly; `lr 0.1` on all 19 reaches a loss of `0.13` after 10 steps but overshoots on some steps.
- **Recipes are a separate boundary from operators.** The newly supported examples still cannot run their declared recipes on `stdlib-cpu`: text corpora report `recipe:corpus` and SGD momentum reports `optimizer:momentum` (see the last table row for the per-example breakdown). Train a decoder on `stdlib-cpu` by giving `train` a fixed batch of token IDs.
- Operators still unsupported on `stdlib-cpu`, across all 43 shipped examples, are exactly: `causal_conv1d`, `cumsum`, `delta_decay`, `expand_kv_heads`, `gated_delta`, `gather_time`, `one_plus`, `paired_accuracy_by_id`, `rope`, `slice_last`, `time_at`.
- Incremental decoding is unchanged: this work touched only the `stdlib-cpu` backend.

**Files touched.** (Working copy first; merged to the repository after verification.)
- `axl/portable.py` — four names added to the stdlib operator set.
- `axl/portable_reverse.py` — reverse-mode rules for `add_positions`, `batch_matmul` and `causal_weights`; `masked_accuracy` joins the metrics the reverse pass skips.
- `tests/test_portable_attention.py` — new, 27 tests (26 run, 1 skips without PyTorch).
- `tests/test_portable_text_ops.py` — one "still rejected" test changed from `causal_weights` (now ported) to `one_plus`, because it asserted the opposite of this change.
- `AXL_REFERENCE.md` — operator list updated.

**Verification.** Python 3.12.10, Windows, no PyTorch installed.

| Claim | Status | Evidence |
|---|---|---|
| Capability layer accepts all four and a whole attention block, and still rejects an unported operator | **Verified** | `tests.test_portable_attention.Capability`, 3 tests. |
| `stdlib-cpu` values match hand calculation: `[[1,2],[3,4]] @ [[5,6],[7,8]] = [[19,22],[43,50]]`; attention row 2 equals an independent `softmax([1,1,2]/sqrt 2) = [0.248255, 0.248255, 0.50349]`; later keys never change earlier rows | **Verified** | `Values`, 9 tests. |
| Reverse-mode gradients match an independent central difference and the independent forward mode, over batch and head axes | **Verified** | `Gradients`, 10 tests, to 6 or 7 places, including a full decoder block with embedding, positions, split heads, causal attention, merge and a masked loss. |
| A small decoder language model trains and its loss falls at least 30% over 8 steps | **Verified** | `test_a_small_decoder_language_model_trains_and_the_loss_falls`. |
| **The real shipped `examples/order_model.axl`** (two decoder blocks, width 24, 2 heads, 259-token vocabulary) starts near the uniform guess `ln 259 = 5.557` (measured `5.539`) and trains with a strictly falling loss | **Verified** | `ShippedExamples`, learning rate `0.02` on 15 leaves, 10 steps: the loss before each update runs `5.5392 -> 5.1828 -> 4.9143 -> 4.6417 -> 4.3453 -> 4.0227 -> 3.6685 -> 3.2843 -> 2.8828 -> 2.4957`, and is `2.1653` after the last update; about 3 seconds on this machine. |
| The same model's gradients match an independent central difference across both blocks | **Verified** | Worst relative error `1.03e-08` over 18 entries from 6 leaves (`embed`, `first.q`, `first.down`, `second.v`, `second.attn_scale`, `head`); one gradient pass takes about `0.35` seconds. `ShippedExamples` re-checks the largest entry of 5 leaves to `1e-6`. |
| Divergence stops with a located `E-NUMERIC` instead of `nan` | **Verified** | `test_a_learning_rate_that_is_too_large_stops_with_a_located_numeric_fault`. |
| More shipped examples pass the `stdlib-cpu` capability check | **Verified** | Using each tree's own `supported()`: 25 of 43 before, 36 of 43 after, 0 regressions. Newly supported: `decoder`, `docks`, `import_tiny`, `order_contract`, `order_model`, `orders`, `tiny_core`, `tiny_lora`, `tiny_standalone`, `tiny_workflow`, `train_dispatch`. |
| No existing program changed meaning | **Verified** | All 43 example `.axl` files compile to identical typed output before and after (same one fault, `qwen35-tokenizer/text.axl`). |
| No regression in the existing suite | **Verified** | Per-test outcomes of the existing tests are identical before and after: 168 failing rows both times, 0 new, 0 fixed. All fail only because PyTorch is absent. |
| `stdlib-cpu` and `torch-cpu` agree on these operators' values and gradients | **UNVERIFIED** | `UnverifiedTorch` (1 test) compares them directly. Never executed: PyTorch is not installed. |
| The newly supported examples' own training recipes and workflows run end to end on `stdlib-cpu` | **Not supported** | Only their operators pass the capability check. Measured with `plan --target stdlib-cpu`: `import_tiny` is blocked by `recipe:corpus`; `orders`, `tiny_lora`, `tiny_workflow` and `train_dispatch` by `optimizer:momentum`; `decoder`, `order_contract`, `order_model`, `tiny_core` and `tiny_standalone` declare no training recipe (`E-RECIPE`), so there is nothing to plan; `docks` declares three recipes and needs one named. To train one of these models on `stdlib-cpu`, give `train` a fixed batch, as the verified `order_model` rows do. |

To close the UNVERIFIED rows, install `torch==2.7.1+cpu` and run `python -m unittest tests.test_portable_attention -v`, then append a new entry with the result.

### 2026-11-25 — `embedding`, `split_heads`, `merge_heads`, `masked_cross_entropy` and tensor literals run on `stdlib-cpu`

**Change.** Four operators that already worked on `torch-cpu` now also run, with gradients, on `stdlib-cpu`, and tensor literals (`[2, 3]`) are no longer rejected there. **No syntax changed**, so the expression grammar above is unchanged.

**Syntax.** Exactly as before:
- `embedding(ids, table)` — `ids` is an `i64` tensor `[B,T]`, `table` is `[V,D]`, result `[B,T,D]`. An ID outside `0..V-1` is `E-INDEX`.
- `split_heads(x, 2)` — `[B,T,W]` to `[B,H,T,W/H]`. `merge_heads(x)` — `[B,H,T,D]` back to `[B,T,H*D]`.
- `masked_cross_entropy(logits, targets, mask)` — logits `[B,T,V]`, `i64` targets and mask `[B,T]`. The mean over the positions where the mask is `1`. A mask entry other than `0` or `1` is `E-MASK`.
- Tensor literals such as `x * [2, 3]` and `x + [[1, 2], [3, 4]]`.

**Semantics.**
- Forward values come from the existing independent reference interpreter. The new work is the reverse-mode rules in `axl/portable_reverse.py`, registration in `axl/portable.py`, and one shared helper in `axl/reference.py`.
- `embedding` has a gradient for the table only (the IDs are integers). A table row looked up by several positions receives the **sum** of their gradients, and a row never looked up receives exactly zero.
- `split_heads` and `merge_heads` are permutations of the elements. `reference.head_indices` returns the flat input index each output element reads. The forward pass gathers through it and the reverse pass scatters back through it, so the two cannot drift apart. `merge_heads(split_heads(x, 2))` passes the gradient straight through.
- `masked_cross_entropy` gives every masked-out token a gradient of exactly zero, and averages over the number of active tokens, not over all tokens. With every token active it equals `cross_entropy` on the flattened rows in value and gradient.
- The capability check in `axl/portable.py` and the planner's own copy in `axl/targets.py` both accept the `literal:` prefix now. They are separate lists and must be changed together.

**Pitfalls for an author.**
- **`reshape` stops at rank 2.** A `[B*T, V]` logits matrix cannot be reshaped back to `[B,T,V]`. Produce rank-3 logits with a rank-3 `matmul`, as `order_model.axl` does: `embedding(tokens, p.embed) @ p.head`.
- **A text recipe still needs PyTorch.** The `text` declaration, tokenizers and `corpus` are blocked on `stdlib-cpu` with `E-CAPABILITY` on `recipe:corpus`. After this change that is the *only* blocker `plan` reports for `examples/starter-text/model.axl`; its operators are all supported. To train that model on `stdlib-cpu`, give `train` a fixed batch of token IDs.
- **This is still not a transformer.** The remaining operators that block the shipped decoder examples are `batch_matmul` and `causal_weights` (attention), `add_positions`, `masked_accuracy`, `gather_time`, `time_at`, `paired_accuracy_by_id`, `cumsum`, `expand_kv_heads`, and for the hybrid models `rope`, `slice_last`, `one_plus`, `causal_conv1d`, `delta_decay` and `gated_delta`.
- Incremental decoding is unchanged: this work touched only the `stdlib-cpu` backend.

**Files touched.** (Working copy first; merged to the repository after verification.)
- `axl/portable.py` — four names added to the stdlib operator set; the capability check accepts `literal:`.
- `axl/targets.py` — the planner's copy of the same check accepts `literal:`.
- `axl/portable_reverse.py` — reverse-mode rules for `split_heads`, `merge_heads`, `embedding` and `masked_cross_entropy`.
- `axl/reference.py` — the two head-index generators moved into a shared `head_indices` function; the forward gather is otherwise unchanged.
- `tests/test_portable_text_ops.py` — new, 25 tests (24 run, 1 skips without PyTorch).
- `AXL_REFERENCE.md` — operator list and text-recipe boundary updated.

**Verification.** Python 3.12.10, Windows, no PyTorch installed.

| Claim | Status | Evidence |
|---|---|---|
| The capability layer accepts the four operators and tensor literals, still rejects `causal_weights`, and the planner's whitelist agrees | **Verified** | `tests.test_portable_text_ops.Capability`, 4 tests. |
| `stdlib-cpu` values: embedding rows and repeated IDs, out-of-range IDs, head splitting and merging, masked averages, tensor literals | **Verified** | `Values`, 7 tests; e.g. masked loss `0.7531091265562451` with both tokens active and `1.0986122886681098` (`ln 3`) with the second masked off. |
| The shared head index map is a permutation, and split then merge is the identity | **Verified** | `HeadIndices`, 2 tests. |
| Reverse-mode gradients match an independent central difference and the independent forward mode | **Verified** | `Gradients`, 11 tests, to 6 or 7 places, including the table gradient with repeated IDs, an unused row, masked tokens, and an embedding to head-split to loss chain. |
| Masked tokens get exactly zero gradient; with every token active the gradient equals `cross_entropy`'s | **Verified** | `test_masked_cross_entropy_gives_inactive_tokens_zero_gradient`, `..._matches_the_unmasked_form_...`. |
| A small embedding-and-head language model trains and its loss falls | **Verified** | `test_a_tiny_language_model_trains_and_the_loss_falls`: at least a 20% fall over six steps. |
| The shipped `starter-text` `Bigram` model, taken verbatim from the example, trains on a fixed batch | **Verified** | `test_the_shipped_starter_text_model_trains_with_a_fixed_batch`: the first loss is `ln(259) = 5.556828`, the exact uniform-guess value, then falls to `5.060951` after six steps at learning rate `0.5`. |
| The starter text recipe is still blocked, on `recipe:corpus` only | **Verified** | `test_the_starter_text_recipe_is_still_blocked_on_its_corpus_not_on_an_operator`; `plan --target stdlib-cpu` lists `recipe:corpus` as the only blocker. |
| More shipped examples run end to end on `stdlib-cpu`'s capability check | **Verified** | Using each tree's own `supported()`: 23 of 43 examples before, 25 of 43 after. Newly supported: `examples/layout.axl` and `examples/starter-text/model.axl`. No example regressed. |
| No existing program changed meaning | **Verified** | All 43 example `.axl` files compile to identical typed output before and after (same one fault, `qwen35-tokenizer/text.axl`). |
| No regression in the existing suite | **Verified** | Per-test outcomes of the existing tests are identical before and after: 168 failing rows both times, 0 new, 0 fixed. All fail only because PyTorch is absent. |
| `stdlib-cpu` and `torch-cpu` agree on these operators' values and gradients | **UNVERIFIED** | `UnverifiedTorch` (1 test) compares them directly. Never executed: PyTorch is not installed. |

To close the UNVERIFIED row, install `torch==2.7.1+cpu` and run `python -m unittest tests.test_portable_text_ops -v`, then append a new entry with the result.

### 2026-11-25 — `sigmoid`, `silu`, `reshape`, `transpose` and `rms_norm` run on `stdlib-cpu`

**Change.** Five operators that already worked on `torch-cpu` now also run, with gradients, on `stdlib-cpu`, so they need no PyTorch. **No syntax changed**, so the expression grammar above is unchanged.

**Syntax.** Exactly as before:
- `sigmoid(x)`, `silu(x)` — elementwise, any shape.
- `reshape(x, [3, 2])` and `reshape(x, [-1, 2])` — row-major, rank at most 2, one extent may be `-1`.
- `transpose(x, [1, 0])` — rank at most 2. `transpose(x, [0, 1])` is the identity.
- `rms_norm(x, scale, axis=A, eps=0.000001)` — `scale` has shape `[A]`, `eps` is a positive literal.

**Semantics.**
- Forward values come from the existing independent reference interpreter. The new work is the reverse-mode (training) rules in `axl/portable_reverse.py` and the registration of the names in `axl/portable.py`.
- `sigmoid` and `silu` are stable for extreme inputs: `sigmoid(-800) = 0`, `sigmoid(800) = 1`, `silu(800) = 800`.
- `rms_norm` rescales by the row maximum first, so a row of `1e200` values normalises to `1` without overflow. Both the input and the scale receive gradients. A row with an empty axis is `E-EMPTY`.
- `reshape` and `transpose` move gradients back through the same element permutation. An identity transpose passes the gradient straight through.

**Pitfalls for an author.**
- **This does not yet make a transformer portable.** None of the 43 shipped examples became newly runnable on `stdlib-cpu`: 23 of 43 are fully supported before this change and 23 of 43 after. Every shipped example that uses these five operators is still blocked by other operators. Measured by listing every missing operator, not just the first: `hybrid13/hybrid.axl` lacks 13 (`batch_matmul`, `causal_conv1d`, `causal_weights`, `delta_decay`, `embedding`, `expand_kv_heads`, `gated_delta`, `masked_cross_entropy`, `merge_heads`, `one_plus`, `rope`, `slice_last`, `split_heads`), `qwen35-text/text.axl` lacks 12 (the same list without `masked_cross_entropy`), and `order_recall.axl` lacks 6 (`add_positions`, `batch_matmul`, `causal_weights`, `embedding`, `paired_accuracy_by_id`, `time_at`). These ports are a prerequisite, not the unlock.
- `layout.axl` is blocked only by `literal:tensor`, a tensor literal, which the capability check rejects even though the reference interpreter evaluates it.
- `silu(-800)` returns `-0.0`, which equals `0` but prints with a sign.
- Incremental decoding is unchanged: this work touched only the `stdlib-cpu` backend.
- `rms_norm` uses the same declared-axis rules as before: the axis name must occur exactly once in an `f64` operand's type.

**Files touched.** (Working copy first; merged to the repository after verification.) Both source edits are purely additive: no existing line was changed or removed.
- `axl/portable.py` — five names added to the stdlib operator set.
- `axl/portable_reverse.py` — reverse-mode rules for `reshape`, `transpose`, `sigmoid`, `silu` and `rms_norm`.
- `tests/test_portable_ports.py` — new, 25 tests (23 run, 2 skip without PyTorch).
- `AXL_REFERENCE.md` — operator list updated.

**Verification.** Python 3.12.10, Windows, no PyTorch installed.

| Claim | Status | Evidence |
|---|---|---|
| The capability layer accepts all five and still rejects an operator outside the set | **Verified** | `tests.test_portable_ports.Capability`, 3 tests (`cumsum` still gives `E-CAPABILITY`). |
| `stdlib-cpu` values for all five, including extreme inputs, both axes of `rms_norm`, an empty axis fault | **Verified** | `Values`, 7 tests; e.g. `sigmoid(2) = 0.8807970779778823`, `silu(2) = 1.7615941559557646`, `rms_norm([3,4])` is `[0.8485, 1.1314]`. |
| Reverse-mode gradients match an independent central difference and the independent forward mode | **Verified** | `Gradients`, 12 tests, each checked against both modes to 6 or 7 places, including `rms_norm` over either axis and through a following `matmul`. |
| The identity transpose does not lose its gradient to the interpreter's aliasing | **Verified** | `test_the_identity_transpose_passes_the_gradient_through`. |
| A feed-forward block (norm, two projections, silu gate, projection back) has correct gradients for all five inputs | **Verified** | `test_a_gated_block_written_from_the_ported_operators`. |
| A model using `silu` trains and its loss falls by at least 10% over five steps | **Verified** | `test_a_block_trains_and_the_loss_falls`, with `xavier_uniform` initial weights. |
| No existing program changed meaning | **Verified** | All 43 example `.axl` files compile to identical typed output before and after (same one fault, `qwen35-tokenizer/text.axl`). |
| No regression in the existing suite | **Verified** | Per-test outcomes of the existing tests are identical before and after: 168 failing rows both times, 0 new, 0 fixed. All fail only because PyTorch is absent. |
| `stdlib-cpu` and `torch-cpu` agree on these operators' values and gradients | **UNVERIFIED** | `UnverifiedTorch` (2 tests) compares them directly. Never executed: PyTorch is not installed. |

To close the UNVERIFIED row, install `torch==2.7.1+cpu` and run `python -m unittest tests.test_portable_ports -v`, then append a new entry with the result.

### 2026-11-25 — `exp`, `log`, `tanh`, `mean` and `softmax`

**Change.** Five operators join the language, enough to write attention weights, a log-loss and a normalised score from parts.

**Syntax.** All are called by name:
- `exp(x)`, `log(x)`, `tanh(x)` — elementwise on a scalar, rank-zero tensor or tensor of any shape.
- `mean(x)` — the average of every element; returns a rank-zero tensor (use `tensor_to_scalar(mean(x))` for an `f64`).
- `softmax(x, axis=A)` — `A` is an axis name from the operand's declared type, exactly as in `cumsum(x, axis=T)`.

**Semantics.**
- **`log` of a value that is zero, negative or `-0.0` is `E-NUMERIC`** ("log requires a positive operand"), located at the call. It never returns `-inf` or `nan`.
- **`exp` that overflows the f64 range (about 710) is `E-NUMERIC`.** `exp(700)` succeeds.
- **`mean` of an empty tensor is `E-EMPTY`.** `softmax` over an empty axis is `E-EMPTY` at run time. A literal-zero extent such as `Tensor[0; f64]` has no named axis to select, so it is rejected earlier with `E-AXIS`.
- `softmax` subtracts the maximum along the axis before exponentiating, so `softmax([1000, 1001])` is `[0.2689…, 0.7311…]` with no overflow. Each slice along the axis sums to 1, and adding a constant to a slice does not change the result.
- Gradients: `d exp = exp(x)`, `d log = 1/x`, `d tanh = 1 - tanh(x)²`, `d mean = 1/count` per element. For `softmax` with probabilities `p` and incoming gradient `g`, `dx_i = p_i (g_i - Σ_j g_j p_j)` along the axis.
- `mean` returns a rank-zero tensor (`()`), like `sum_all`. `cross_entropy` returns a plain scalar. Do not wrap `cross_entropy` in `tensor_to_scalar`.

**Pitfalls for an author.**
- **These five names are now reserved.** A function named `exp`, `log`, `tanh`, `mean` or `softmax` fails with `E-NAME` ("Duplicate definition"). No shipped example used any of them. One existing test helper named `mean` was renamed `average`.
- **`softmax` needs a named axis from the declared type.** `softmax(x)` without `axis=` is a parse error. The axis must occur exactly once in an `f64` operand, so `Tensor[N,N; f64]` has no usable axis, and an `i64` tensor reports `E-AXIS`, as `cumsum` does. `scores` computed by `q @ k` takes its axis names from that result type, so name the axis in a helper whose parameters declare it.
- **No numerically fused forms yet.** `log(softmax(x, axis=C))` works but computes the softmax first; it can fault with `E-NUMERIC` ("log requires a positive operand") when a probability underflows to `0`. For a classification loss use `cross_entropy`, which is stable.
- **There is no `max`, `sqrt` or `where`**, so stabilising by hand (subtracting a maximum) is not possible; use `softmax`.
- **`mean` is whole-tensor only.** For a per-row mean, `sum` is not axis-aware either; use `matmul` with a column of `1/n`.
- Incremental decoding (`cache incremental`) refuses `exp`, `tanh` and `softmax` with `E-CACHE-GRAPH`.

**Files touched.** (Working copy first; merged to the repository after verification.)
- `axl/ir.py` — `exp`, `log`, `tanh`, `mean`, `softmax` registered; type rules and eager functions added.
- `axl/compiler.py` — the axis-argument branch for `cumsum` and `rms_norm` now also handles `softmax`.
- `axl/portable.py` — the five operators added to the stdlib set.
- `axl/reference.py` — `transcendental` helper for `exp`, `log`, `tanh`; `mean` and `softmax` evaluation with forward-mode tangents.
- `axl/portable_reverse.py` — reverse-mode rules for all five.
- `axl/inspection.py` — `inspect` reports the axis of `softmax`, as it does for `cumsum`.
- `tests/test_math_operators.py` — new, 36 tests (33 run, 3 skip without PyTorch).
- `tests/test_division_negation.py` — one helper renamed from `mean` to `average`, because `mean` is now a built-in.
- `AXL_REFERENCE.md` — operator list updated.

**Verification.** Python 3.12.10, Windows, no PyTorch installed.

| Claim | Status | Evidence |
|---|---|---|
| Registration, result types, composition, rejections, reserved names | **Verified** | `tests.test_math_operators.Registration`, 6 tests pass. |
| `stdlib-cpu` values: `exp`, `log`, `tanh`, `mean`, scalar operand, empty tensor, `log(exp(x)) = x` | **Verified** | `Values`; e.g. `exp(1) = 2.718281828459045`, `tanh(1) = 0.7615941559557649`, `mean([1,2,3,6]) = 3`. |
| `softmax` on a vector, either axis of a matrix, the middle axis of a rank-three tensor, a single-element axis | **Verified** | `Values`; `softmax([1,2,3]) = [0.0900…, 0.2447…, 0.6652…]`. |
| `softmax` rows sum to 1, are shift-invariant and do not overflow for inputs near 1000 | **Verified** | `test_softmax_rows_sum_to_one_and_are_shift_invariant`, `test_softmax_is_stable_for_large_inputs`. |
| Domain and size faults are located `E-NUMERIC` / `E-EMPTY`; `log(softmax)` can underflow where `cross_entropy` cannot | **Verified** | `Faults`, 7 tests; line and definition are checked. `log(softmax([0, 800]))` is `E-NUMERIC`; `cross_entropy` on the same scores returns `800`. |
| Gradients: reverse mode and independent forward mode agree, and match hand derivations | **Verified** | `Gradients`; `softmax` gradient `[0.25, -0.25]` at `x=[0,0]`. |
| `softmax` gradient matches an independent central difference, along each axis | **Verified** | `test_softmax_gradient_matches_central_difference` and the per-axis variant; agreement to 7 places. |
| A cross-entropy written from parts equals the built-in `cross_entropy` in value and gradient | **Verified** | `test_softmax_cross_entropy_written_from_parts_matches_the_builtin`, 12 places. |
| Training with `log`, `exp` and `mean` in the loss lowers it over three steps | **Verified** | `test_trains_with_a_stabilized_log_loss`. |
| `inspect` and the stdlib capability layer handle the new operators | **Verified** | `inspect` shows `softmax` with `axis: {name: C, index: 1}`; `portable.supported` accepts `softmax` and `tanh`. |
| Incremental decoding refuses `exp`, `tanh` and `softmax` and accepts the same graph without them | **Verified** | `IncrementalDecode`, 2 tests. |
| No existing program changed meaning | **Verified** | All 43 example `.axl` files compile to identical typed output before and after (same one fault, `qwen35-tokenizer/text.axl`). |
| No regression in the existing suite | **Verified** | Per-test outcomes of the existing tests are identical before and after: 168 failing rows both times, 0 new, 0 fixed. All fail only because PyTorch is absent. |
| `torch-cpu` evaluates and differentiates the five operators | **UNVERIFIED** | Implemented with `Tensor.exp`, `.log`, `.tanh`, `.mean` and a max-subtracted softmax. Never executed: PyTorch is not installed. |
| `torch-cpu` turns `log` of a non-positive value and `exp` overflow into `E-NUMERIC` | **UNVERIFIED** | `log` checks its operand before calling PyTorch; `exp` relies on the runtime's finite check. Needs PyTorch. |
| `axl verify` and cross-backend `verify` with the new operators | **UNVERIFIED** | Needs PyTorch. `tests.test_math_operators.UnverifiedTorch` (3 tests) stops skipping once it is installed. |

To close the UNVERIFIED rows, install `torch==2.7.1+cpu` and run `python -m unittest tests.test_math_operators tests.test_division_negation tests.test_scalar_broadcast tests.test_subtraction -v`, then append a new entry with the result.

### 2026-11-25 — Division (`/`, `div`) and unary minus (`-a`, `neg`)

**Change.** Two operators join the language: division and negation.

**Syntax.**
- Division: `a / b` or `div(a, b)`. Same level as `*`, left-associative: `a / b / c` is `(a / b) / c`, and `a + b / c` is `a + (b / c)`.
- Negation: `-a` or `neg(a)`. `-a * b` is `(-a) * b`; `--a` is `a`; `-sum_all(x)` and `-(a + b)` are valid.
- `//` still starts a comment, so `a // b` is `a` followed by a comment, not division.
- Scalar broadcast applies to `/`: `x / 2`, `1 / x`, `x / s`.

**Semantics.**
- `div` uses the same type rule as `add`, `sub` and `mul` (identical types, or a scalar or rank-zero tensor beside a tensor). `neg` returns its operand's type, so it works on a scalar, a rank-zero tensor and a tensor.
- **A zero divisor is a fault, not `inf` or `nan`.** On `stdlib-cpu` it raises `E-NUMERIC` ("Division by zero") with the source line and column, for `0` and `-0.0` alike, and for any element of a tensor divisor. Overflow to infinity (`1e308 / 1e-10`) is also `E-NUMERIC`. The fault phase is `verify`, the same as every other `stdlib-cpu` runtime fault.
- Gradients: `d(a/b)/da = 1/b` and `d(a/b)/db = -(a/b)/b`. A broadcast scalar numerator or divisor receives the sum over the elements it touched. `d(-a)/da = -1`.
- Unary minus is a real operator, not `mul(a, -1)`, so it also works on a rank-zero tensor, which scalar broadcast does not cover.

**Pitfalls for an author.**
- **A literal minus sign is still part of a literal.** `-1` is the single constant `-1`. `- 1` (with a space) is `neg` applied to the constant `1`. Both have the same value; they differ only in the typed graph.
- **After an operand, `-` is still subtraction.** `a-1`, `a -1`, `a - 1` and `a--b` (`a - (-b)`) are subtraction, unchanged.
- **Incremental decoding rejects both.** `h / 2` and `-h` on the sequence path fail `check` with `E-CACHE-GRAPH`. Use `--cache full`, or fold the scale into a fixed weight.
- **Integer tensors cannot be divided or negated.** `Tensor[B; i64]` with `/` or `-` is `E-TYPE`.
- **Division by a value that may be zero needs a guard you must write yourself.** There are no comparisons or `where` yet, so add a small constant to the divisor (`x / (y + 1e-8)`) when a zero is possible.
- **`mean` can now be written from parts:** `tensor_to_scalar(sum_all(x)) / 4` for four elements. It matches the built-in `mse` in value and gradient when written as a halved sum of squares.

**Files touched.** (Working copy first; merged to the repository after verification.)
- `axl/compiler.py` — `INFIX` gains `"/": (2, "div")`. `atom` reads a leading `-` as `neg`. The comment on `split_signed_literal` is updated.
- `axl/ir.py` — `div` and `neg` registered; `negate_type` added.
- `axl/portable.py` — `div` and `neg` added to the stdlib operator set.
- `axl/reference.py` — `Dual.__neg__` and `Dual.__truediv__` (quotient rule written as `(da - q*db)/b`), `neg` and `div` evaluation.
- `axl/portable_reverse.py` — reverse-mode rules for `neg` and `div`.
- `tests/test_division_negation.py` — new, 27 tests (24 run, 3 skip without PyTorch).
- `tests/test_subtraction.py` — one rejection case changed: `return - a` is now valid, so the case is `return a - -`.
- `AXL_REFERENCE.md` — operator list and syntax note updated.

**Verification.** Python 3.12.10, Windows, no PyTorch installed.

| Claim | Status | Evidence |
|---|---|---|
| Parsing, precedence, associativity, `//` comment, literal handling, rejections | **Verified** | `tests.test_division_negation.Syntax`, 10 tests pass. |
| `stdlib-cpu` values: scalar, vector, matrix, empty, rank-zero, negation of a reduction, double negation | **Verified** | `tests.test_division_negation.Stdlib`; e.g. `7/2=3.5`, `24/4/3=2`, `-a*b` at 3,4 is `-12`, `-sum_all` of `[1,2,3]` is `-6`. |
| Zero divisor, `-0.0` divisor and overflow are located `E-NUMERIC` faults | **Verified** | `test_division_by_zero_is_a_located_fault` (checks line and definition), `test_negative_zero_divisor_is_also_a_fault`, `test_division_does_not_hide_a_nonfinite_result`. |
| Gradients: reverse and independent forward mode agree, including into a broadcast divisor and numerator | **Verified** | Four gradient tests in both modes; e.g. `a/b` at 6,3 gives `1/3` and `-2/3`; `sum(x/s)` at `x=[2,6]`, `s=2` gives `d/ds = -2`. |
| A loss written from parts equals the built-in `mse` | **Verified** | `test_mean_squared_error_written_from_parts_matches_mse`: identical loss and gradient. |
| Training a model with a division in the loss | **Verified** | `test_trains_a_model_with_a_division_in_the_loss`: loss 3.25, gradient `[[-1],[-1.5]]`, loss decreases. |
| `stdlib-cpu` capability check accepts `div` and `neg` and still rejects `silu` | **Verified** | Direct call to `portable.supported`: accepted; `silu` gives `E-CAPABILITY`. |
| Incremental decoding refuses both operators and accepts the same graph without them | **Verified** | `tests.test_division_negation.IncrementalDecode`, 2 tests. |
| No existing program changed meaning | **Verified** | All 43 example `.axl` files compile to identical typed output before and after (same one fault, `qwen35-tokenizer/text.axl`). |
| No regression in the existing suite | **Verified** | Per-test outcomes of the existing tests are identical before and after: 168 failing rows both times, 0 new, 0 fixed. All fail only because PyTorch is absent. |
| `torch-cpu` evaluates and differentiates `div` and `neg` | **UNVERIFIED** | Implemented as `operator.truediv` and `operator.neg` on PyTorch tensors. Never executed: PyTorch is not installed. |
| `torch-cpu` turns a zero divisor into `E-NUMERIC` | **UNVERIFIED** | The expectation is that PyTorch yields `inf`/`nan` and the runtime's existing finite check raises `E-NUMERIC`, but the fault will not carry the "Division by zero" message. Needs PyTorch. |
| `axl verify` and cross-backend `verify` with `div` and `neg` | **UNVERIFIED** | Needs PyTorch. `tests.test_division_negation.UnverifiedTorch` (3 tests) stops skipping once it is installed. |

To close the UNVERIFIED rows, install `torch==2.7.1+cpu` and run `python -m unittest tests.test_division_negation tests.test_scalar_broadcast tests.test_subtraction -v`, then append a new entry with the result.

### 2026-11-25 — Scalar broadcast for `+`, `-`, `*`

**Change.** A scalar or rank-zero tensor may now be combined with a tensor in `add`, `sub` and `mul`. This is the only broadcast in the language.

**Syntax.** No new tokens. These now compile where they were `E-SHAPE`:
- `x * 0.5`, `0.5 * x`, `x + 1`, `1 + x`, `x - 1`, `10 - x`
- `0 - x` and `x * -1` (tensor negation), `sub(10, x)`
- `x * s` where `s: f64`, and `x * r` where `r: Tensor[; f64]`

**Semantics.**
- The result has the shape of the tensor operand. The scalar is applied to every element.
- Only rank zero broadcasts: `f64` (including literals) or `Tensor[; f64]`, against a tensor of rank one or more. The tensor may have a symbolic or concrete shape, or be empty (`[]` stays `[]`).
- Two tensors still need identical shapes: `Tensor[N]` with `Tensor[M]` is `E-SHAPE`, and rank one with rank two is `E-SHAPE`. A scalar beside a rank-zero tensor is still `E-SHAPE`, as before. An `i64` tensor with a scalar is still `E-TYPE`.
- Gradients: the tensor side behaves as before. A broadcast scalar parameter receives the **sum** of the gradients over every element it touched. For `sum((x - s) * (x - s))` with `x=[3,5]`, `s=1`, `d/ds = -12`.
- `mse` keeps its strict rule (identical shapes). Only `add`, `sub` and `mul` changed.

**Pitfalls for an author.**
- Broadcast is scalar-only. There is no row or column broadcast, no expand, and no `[N]` against `[B,N]`. Use `add_bias` for the bias case.
- Incremental decoding (`cache incremental`) does not accept it. A graph containing `h * 2` on the sequence path fails `check` with `E-CACHE-GRAPH`. Use `--cache full`, or move the scalar scaling onto a fixed weight instead.
- This does not add unary minus or division. Negate with `0 - x` or `x * -1`; scale by a reciprocal literal, e.g. `x * 0.25`, in place of `x / 4`.

**Files touched.** (Working copy first; merged to the repository after verification.)
- `axl/ir.py` — new `elementwise` type rule used by `add`, `sub`, `mul`. `same` is unchanged and still serves `mse`.
- `axl/reference.py` — new `broadcast` helper used by the `add`, `sub`, `mul` cases.
- `axl/portable_reverse.py` — reverse rules for `add`, `sub`, `mul` index each operand modulo its length, so a one-element operand accumulates every output gradient. `add_bias` keeps its own rule.
- `tests/test_scalar_broadcast.py` — new, 16 tests (14 run, 2 skip without PyTorch).
- `AXL_REFERENCE.md` — operator paragraph updated.

**Verification.** Python 3.12.10, Windows, no PyTorch installed.

| Claim | Status | Evidence |
|---|---|---|
| Typing: accepted forms, result shapes, and the four rejections above | **Verified** | `tests.test_scalar_broadcast.Typing`, 5 tests pass. |
| `stdlib-cpu` values for vector, matrix, empty, rank-zero operand, precedence, tensor negation | **Verified** | `tests.test_scalar_broadcast.Stdlib`; e.g. `x*0.5` of `[2,4,6]` is `[1,2,3]`; `10-x` is `[8,6,4]`; `x*-1` is `[-2,-4,-6]`. |
| Gradients, reverse mode and independent forward mode agree, including into a broadcast scalar | **Verified** | `Stdlib.test_gradient_reaches_a_broadcast_scalar` (`d/ds = -12`) and two companions, both modes. |
| Training a model with a scaled loss | **Verified** | `Stdlib.test_trains_with_a_scaled_loss`: loss 6.5, gradient `[[-2],[-3]]`, loss decreases. |
| Incremental decoding refuses it and accepts the same graph without it | **Verified** | `tests.test_scalar_broadcast.IncrementalDecode`, 2 tests. |
| No existing program changed meaning | **Verified** | All 43 example `.axl` files compile to identical typed output before and after (same one fault, `qwen35-tokenizer/text.axl`). |
| No regression in the existing suite | **Verified** | Per-test outcomes of the 235 existing tests are identical before and after: 168 failing rows both times, 0 new, 0 fixed. All fail only because PyTorch is absent. |
| `torch-cpu` evaluates and differentiates scalar broadcast | **UNVERIFIED** | Relies on PyTorch's own broadcasting of 0-d tensors; the compiler emits the same `add`/`sub`/`mul` ops. Never executed: PyTorch is not installed. |
| `axl verify` and cross-backend `verify` with broadcast | **UNVERIFIED** | Needs PyTorch. `tests.test_scalar_broadcast.UnverifiedTorch` (2 tests) stops skipping once it is installed. |

To close the UNVERIFIED rows, install `torch==2.7.1+cpu` and run `python -m unittest tests.test_scalar_broadcast tests.test_subtraction -v`, then append a new entry with the result.

### 2026-11-25 — Add subtraction (`-` and `sub`)

**Change.** Subtraction is now a language operator.

**Syntax.**
- Infix: `a - b`.
- By name: `sub(a, b)`. Identical meaning; use whichever reads better.
- All of these are subtraction: `a - b`, `a-b`, `a -1`, `a-1`, `a - 1`.

**Semantics.**
- `sub` registers in the operator table with the same type rule as `add`: both operands must have identical declared types, otherwise `E-SHAPE` (mismatched shapes) or `E-TYPE` (mismatched dtype, e.g. `i64` minus `f64`) with a source location.
- `-` has the same precedence as `+` and associates left: `10 - 4 - 3` is `3`, and `a - b * c` is `a - (b * c)`.
- Gradients: `d(a-b)/da = +1`, `d(a-b)/db = -1`.

**Pitfalls for an author.**
- **A signed literal after an operand is subtraction.** Before this change `a-1` was a parse error because `-1` lexed as a negative literal. The parser now splits it into `-` and `1` when it follows an operand. A negative literal anywhere else (`let z = -1`, `return -2.5`) is unchanged.
- **There is no unary minus.** `-a` is rejected (`E-NAME`). Negate a scalar as `0 - a`.
- **A tensor cannot be negated in one token.** `0 - x` and `x * -1` are rejected with `E-SHAPE` when `x` is a tensor, because a literal is a scalar and AXL has no broadcasting. This is a pre-existing gap, not caused by this change.
- Operands must match exactly, including symbolic dimensions: `Tensor[N]` minus `Tensor[M]` is an error even if `N` and `M` are equal at runtime.

**Files touched.**
- `axl/compiler.py` — `INFIX` gains `"-": (1, "sub")`; new `split_signed_literal` called after each operand in `expr`.
- `axl/ir.py` — `OPS["sub"] = Operator(2, same, operator.sub)`.
- `axl/portable.py` — `sub` added to the stdlib operator set.
- `axl/portable_reverse.py` — reverse-mode rule for `sub`.
- `axl/reference.py` — `Dual.__sub__` and a `sub` case in the independent reference interpreter.
- `axl/decode.py` — `sub` treated as an elementwise operator in incremental decoding.
- `tests/test_oracle.py` — hand-written oracle evaluates `sub`.
- `tests/test_subtraction.py` — new, 15 tests.
- `AXL_REFERENCE.md` — operator list and syntax note updated.

**Verification.** Python 3.12.10, Windows, no PyTorch installed.

| Claim | Status | Evidence |
|---|---|---|
| Parsing, precedence, associativity, signed-literal handling | **Verified** | `tests.test_subtraction.Syntax`, 6 tests pass. |
| `stdlib-cpu` values for scalars, vectors, matrices, empty tensors | **Verified** | `tests.test_subtraction.Stdlib`, passes; e.g. `5-3=2`, `10-4-3=3`, `10-2*3=4`, `[5,7]-[1,2]=[4,5]`. |
| `stdlib-cpu` gradients, reverse mode and independent forward mode agree | **Verified** | `(a-b)*(a-b)` at a=5, b=3 gives loss 4 and gradients `{a: 4, b: -4}` in both modes. |
| Training a model whose loss subtracts a target | **Verified** | `test_trains_a_model_with_a_subtracted_target`: loss 13, gradient `[[-4],[-6]]`, loss decreases. |
| No existing program changed meaning | **Verified** | All 43 example `.axl` files compile to identical typed output (operands, types, source offsets) before and after. One file (`qwen35-tokenizer/text.axl`) faults both before and after for a missing optional dependency. |
| No regression in the existing suite | **Verified** | Failing-test set identical before and after (167 failing both times, 0 new, 0 fixed). All 167 fail only because PyTorch is absent. |
| `torch-cpu` evaluates `sub` and differentiates it | **UNVERIFIED** | Implemented as `operator.sub` on PyTorch tensors. Never executed: PyTorch is not installed on the authoring machine. |
| `axl verify` (reference interpreter vs PyTorch autograd) on `sub` | **UNVERIFIED** | Needs PyTorch. |
| Cross-backend `verify --backends torch-cpu stdlib-cpu` on `sub` | **UNVERIFIED** | Needs PyTorch. |

To verify the three UNVERIFIED rows, install `torch==2.7.1+cpu`, then run `python -m unittest tests.test_subtraction -v`. The 4 tests in `UnverifiedTorch` and `Stdlib.test_verify_checks_sub_against_the_independent_reference` stop skipping. When they pass, add a new entry recording the result.

### 2026-11-25 — Baseline (release 0.41.0 as received)

**Change.** Initial state recorded when this log began. No syntax changed.

**Expression operators at baseline.** `+` (`add`), `*` (`mul`), `@` (`matmul`). Registered operators callable by name: `add`, `mul`, `matmul`, `add_bias`, `relu`, `silu`, `sigmoid`, `sum_all`, `mse`, `tensor_to_scalar`, `cross_entropy`, `accuracy`, `argmax_class`, and the layout, attention and sequence operators listed by `axl capabilities`.

**Types at baseline.** `f64` scalars; `Tensor[...; f64]` ranks 0–4; `Tensor[...; i64]` ranks 1–2.

**Verification at baseline.** Python 3.12.10 without PyTorch: `stdlib-cpu` `doctor`, `check`, `run` and `train` match documented values (`11.0`; loss `2.5 -> 1.40625`). Full suite: 220 tests, 53 pass, 5 skipped, 167 fail only because PyTorch is absent.
