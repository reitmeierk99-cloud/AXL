# Qwen3.5-4B native GGUF vocabulary qualification

This is an independent **metadata-only** gate, not a production GGUF export,
full pretrained checkpoint conversion, native model forward, GPU-fit result,
or release. It exercises the real external converter and a linked native
llama.cpp CPU library on the already qualified AXL local text asset package.

## Inputs and consumer

* Publisher Qwen3.5-4B revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`;
  use the three pinned local tokenizer files from
  [the prior metadata qualification](../verification/qwen_tokenizer_metadata_gate.py).
  AXL's checked source declares the publisher config and 426 text inventory
  names; no weight shard is needed. The explicit metadata-additions,
  tokenizer-dispatch and caller-stop policies are the existing opt-in policies.
* llama.cpp converter and library source
  [02d8662d58ebc41bbe364f57f7ec19f0e550c790](https://github.com/ggml-org/llama.cpp/tree/02d8662d58ebc41bbe364f57f7ec19f0e550c790),
  tree `adfe13f377c5b078b790e5aaaf033eb883b95e7b`. No edits to
  converter/runtime source. Actual converted architecture is
  `Qwen3_5ForCausalLM`; converter selects `qwen35`.
* Reference: Python 3.12.14, Transformers 5.3.0, Tokenizers 0.22.2. The
  converter is a separate environment: Python 3.12.14, CPU Torch 2.11.0,
  Transformers 4.57.6, NumPy 2.2.6, Tokenizers 0.22.2, SentencePiece 0.2.3,
  protobuf 7.37.1, PyYAML 6.0.5, Requests 2.34.2, tqdm 4.70.2, regex
  2027.1.1, Jinja2 3.1.6. These are the versions actually executed, not
  a requirement to change AXL's existing reference dependencies.
  Build CMake 3.31.6, GCC 14.2.0, Linux CPU-only shared libraries.

## Reproduce

From the AXL checkout, with the pinned external source, dependencies, and
local publisher files already available, build using the isolated CMake:

```sh
cmake -S "$LLAMA_CPP" -B "$LLAMA_BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF -DGGML_NATIVE=OFF \
  -DGGML_CUDA=OFF -DGGML_OPENMP=OFF
cmake --build "$LLAMA_BUILD" --target llama -j 4
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  python -m verification.qwen_gguf_vocab_gate "$PUBLISHER_TOKENIZER_ASSETS" \
  "$LLAMA_CPP" "$LLAMA_BUILD" "$CONVERTER_VENV/bin/python"
```

The harness checks source/asset digests and build scope, stages only the
five checked JSON files in a temporary directory, invokes the unmodified
converter with `--vocab-only --outtype f32`, checks the GGUF header for
zero tensors, compiles a C++ probe linked to the supplied library, and
loads vocabulary only with `n_gpu_layers=0`. It enumerates all token
IDs, text, runtime attributes and `llama_vocab_is_eog`; it does not
create a model context. No network or model weight download is needed
during qualification. The Python test suite's receipt classification
tests need neither the converter nor the external library.

## Observed results and limits

See [the measured receipt](../examples/qwen35-text/evidence/native-gguf-vocab-receipt.json).
Two fresh runs produced the same GGUF SHA-256
`56326a11dacfa01f437f735899ae367f7863afcd8dc4cb980b4d350f2f962e5d`
(10,942,412 bytes, version 3, 37 metadata fields, zero tensors),
native row digest and output receipt. The pinned converter warns that
Transformers 4.57.6 does not recognize the text-only configuration and
loads the local JSON instead. It also warns about its default RoPE type.
Neither fallback is a qualification of architecture/weight semantics.

* **Identities and capacity:** Every one of the 248,077 publisher IDs
  (0 through 248076) matches the native token text exactly and none is
  marked UNUSED. All 243 additional allocated rows 248077–248319 have
  the expected `[PAD{id}]` text and UNUSED attribute, not EOG. This
  is the complete configured capacity of 248,320, not extra publisher
  tokens. The seven metadata-only special IDs are native CONTROL,
  none is native EOG.
* **Native tokenization:** 32 of 35 comparisons on identical input
  bytes match the publisher and explicitly derived AXL consumer.
  All four HF-rendered ordinary/thinking-on/thinking-off/tool-turn
  prompts match when passed verbatim to native tokenization with
  `add_special=false, parse_special=true`. Plain text comparisons
  use `parse_special=false`; an independent role marker with
  `parse_special=false` is a literal-token control, not an equality
  requirement. Native stored template bytes hash exactly to the
  publisher sidecar, but native Jinja rendering is not verified.
* **Normalization discrepancy:** Publisher NFC normalizer yields
  `é` and `e\u0301` as [933]. Native gives [933] for composed
  `é`, but [68,52033] for decomposed `e\u0301`. The prefixed
  word shows the same divergence; the original mixed-language
  probe containing a decomposed accent also differs. Converter
  metadata includes NFC=true, but pinned BPE runtime
  [normalizer path](https://github.com/ggml-org/llama.cpp/blob/02d8662d58ebc41bbe364f57f7ec19f0e550c790/src/llama-vocab.cpp#L1003-L1013)
  explicitly limits this normalization to other pre-tokenizer types.
  This explains the observed discrepancy; do not modify the
  converter or claim complete parity. A future explicit input
  normalization experiment must separately test control/special
  boundaries and string semantics before offering a caller policy.
* **Stop semantics:** Native `llama_vocab_is_eog` returns exactly
  248044, 248046, 248063, 248064, 248065. The first two are shared
  with the AXL explicit caller stop set [248046,248044]. The three
  native-only control IDs are FIM pad, repo name, file separator.
  The native BOS field is 11, but both automatic BOS and EOS flags
  are false. The native stop set is **not identical** to caller
  stops; do not reinterpret the caller policy or alter native EOG.

This gate is evidence for native compatibility decisions. Full-tokenizer
parity, native template rendering, reduced/full tensor conversion and
reload, actual model inference and memory/accelerator capacity all remain
unverified. AXL syntax, default behavior, and public export flags are
unchanged.

## Explicit NFC caller experiment (verification only)

The additional flag `--nfc-experiment` runs the original metadata gate
plus 83 paired probes on the same pinned publisher and native runtime.
It does **not** enable a production normalization policy. Each pair
preserves the original input, computes Python 3.12.14 Unicode 15.0.0 NFC
(not NFKC), passes the same two native flags, and hashes both input
bytes and each of four token sequences. The reference is the publisher's
complete Rust backend, checked against the staged backend; parsed-marker
comparisons also check the ordinary Transformers tokenizer. In the
literal-marker case the reference explicitly sets
`Tokenizer.encode_special_tokens=True`; this preserves ordinary
non-special added-token recognition while splitting special tokens.
This is a comparison of two named modes, not an assertion that those
flags have equivalent semantics.

The test covers decomposed and composed accents, reordered combining
marks, Hangul, Arabic, Devanagari, Hebrew, emoji, compatibility forms,
whitespace, an explicit automatic-special flag, every one of the 33
publisher metadata markers with combining marks immediately adjacent
on both sides, each with parse flags on and off, and four HF-rendered
ordinary/thinking/tool prompts with decomposed user content. The exact
input is synthetic, not user data.

**Observed:** raw native input matched 5/83 of these deliberately
decomposition-heavy probes. NFC repaired 72 more, reaching **77/83**;
all reference tokenizations were invariant under explicit NFC and no
previously matching probe regressed. All 37 parsed-marker/chat cases
matched. Six cases did not: native `parse_special=false` splits
IDs 248060–248065 (FIM prefix/middle/suffix/pad, repo name, file separator)
where the publisher's literal-special mode still recognizes the
non-special added tokens. For example, the reference encodes
`é<|fim_prefix|>́ Å` as [933,248060,52033,76533], native as
[933,27,91,244288,13573,91,29,52033,76533]. All six match with native
parsing enabled. **Do not silently enable parsing or normalize all
input.** Changing that flag changes treatment of control markers.
Finite fixtures cannot establish universal normalization/Unicode-version
equivalence or native template parity.

The separate decision audit enumerates the full 248,320 native
capacity: 248,315 IDs continue in both modes, two stop in both, zero
stop only in the caller, three stop only in native. It computes caller
membership and the actual observed native EOG predicate independently.
This is not an executed sampling/generation loop; no native stop
override or production behavior was added. A subsequent tensor gate
should accept explicit trusted token IDs and independently evaluate
model forward, cache and caller-managed stopping before advertising
deployment support.

Reproduce by appending `--nfc-experiment` to the command above. The
[compact evidence](../examples/qwen35-text/evidence/native-gguf-nfc-receipt.json)
retains the complete new experiment and stop-decision audit plus the
exact common provenance. The full command prints the expanded
comparison (including original gate controls); the checked compact
JSON is the same data projected to the documented keys below with
sorted UTF-8 keys and compact separators:

```python
import hashlib, json
from pathlib import Path
x = json.loads(Path("nfc-full.json").read_text())
keys = (
    "scope", "publisher_revision", "asset_sha256", "staged_asset_sha256",
    "llama_cpp_revision", "llama_cpp_tree", "converter_dependencies",
    "native_library_sha256", "native_compiler", "reference_dependencies",
    "gguf", "native_metadata", "native_vocab_rows_sha256",
    "source_normalizer", "nfc_experiment", "stop_decision_comparison",
    "original_assets_unchanged", "production_normalization_enabled",
    "native_generation_stop_behavior_verified", "full_model_inference_verified",
    "device_fit_verified",
)
out = {k: x[k] for k in keys}
prior = Path("examples/qwen35-text/evidence/native-gguf-vocab-receipt.json")
out["prior_vocab_receipt_sha256"] = hashlib.sha256(prior.read_bytes()).hexdigest()
print(json.dumps(out, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
```

No AXL language syntax, runtime defaults, stop policy, public GGUF
export flags, external source or model weights were modified.
