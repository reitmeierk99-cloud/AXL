# AXL language reference · implementation 0.41.0

AXL is an AI-primary, human-auditable model language. An author writes the model, loss, parameter selection, and training recipe in AXL. A reviewer can read the same source, inspect the typed graph, and check a real update. Python implements the current runtimes. The version in `module … @v0_2` identifies the source language. **0.41.0** identifies the implementation baseline described here. The combined checkout is a 0.42 integration candidate, not a released 0.42 runtime. Use the generated [capability snapshot](CAPABILITIES.md) and the recipe-specific planner instead of assuming every historical changelog entry is present.

## Tool-using text models

This draft extends generation with typed local `fixture` declarations and generation tests with `table` groups. Use `generate --fixture` to dispatch one round trip, `generate --replay` to verify a receipt, and `test --case ... --row ...` to reproduce a single quality assertion. The [grammar, complete example and measured coverage](examples/inventory-spec/TOOL_TESTS.md) include tool errors and direct answers.

The training field `objective tool_turns(TOOL)` prepares an assistant-target mask from typed JSONL conversations. A `study NAME for RECIPE` declares optimizer update numbers, a development table, inclusive metric thresholds and a reserved final table. Run it with `axl study SOURCE --case NAME --out DIRECTORY`. See the [supported rows, metric definitions and matched training runs](examples/inventory-spec/tool-training/README.md).

A `conversations NAME for TOOL` declaration expands typed groups into training or validation data. Use inclusive integer result ranges, a list of prompt variants, and named wording families. A study can require a rate and minimum eligible count per coverage tag and reserve arguments, results or wording families by split. The [complete grammar examples, limits and experiment](examples/inventory-spec/capabilities/README.md) show both selection and fixed-budget comparison.

## Choose an execution path

| Task | Backend and boundary | Runnable example or entry point | Acceptance test |
|---|---|---|---|
| Run a function or train one fixed batch | `torch-cpu` is the default. `stdlib-cpu` supports the small f64 operator set below and plain SGD. Select the backend on the command line. | [Linear](examples/linear.axl) and [its inputs](examples/linear.json) | [Portability and resume](tests/test_portability.py) |
| Train on a dataset | `torch-cpu` executes numeric and text recipes, minibatches, SGD, momentum and AdamW. CPU f64 is the default. A main module can request `runtime cpu f32`. | [Numeric AdamW recipe](examples/jobs_adamw.axl) and [text recipe](examples/train_dispatch.axl) | [AdamW](tests/test_adamw.py) and [training controls](tests/test_training_controls.py) |
| Work without PyTorch | Python 3.12 runs functions, fixed-batch training, portable numeric recipes, probes, model prediction and literal result assertions on `stdlib-cpu`. Each backend resumes its own checkpoints. Cross-backend verification runs both implementations. | [Linear quickstart](README.md#run-one-model) | [Source edit, gradients, checkpoint reload](tests/test_portability.py) |
| Plan or diagnose training | `plan --target` checks declared support. `probe` observes one actual recipe update, including trainable and frozen leaves. `doctor` exercises a small CPU backend-specific update; `doctor --target torch-cuda --device-index 0` is hardware preflight only, not an AXL execution target. | [Restricted CPU profile](examples/no_matmul_gradient.json) | [Training targets](tests/test_training_targets.py) |
| Deploy on an accelerator | CPU execution has release evidence. GPU training, distributed execution, and cross-device performance remain open. | [Current roadmap](AXL_Roadmap.md) | Target-device evidence pending |

## Core syntax

[The authoring walkthrough](AUTHORING.md) pairs complete programs with inputs, commands, expected outputs, and an edit that changes an assertion.

This complete program comes from the vector fixture. Save it as an `.axl` file or use the shipped copy.

```axl
module demo.vector @v0_2

fn step[N: dim](x: Tensor[N; f64], w: Tensor[N; f64]) -> Tensor[N; f64] {
    let p = x * w
    return p + x
}

fn loss[N: dim](x: Tensor[N; f64], w: Tensor[N; f64]) -> f64 {
    return tensor_to_scalar(sum_all(step(x, w)))
}
```

- Start with a module header. Put local imports before the declarations that use them. Declare callees before callers. Shape parameters such as `N: dim` bind consistently across a call. Named constants such as `dim Width = 24` can also define extents.
- `let` binds an immutable value. A function can declare its return type or let the compiler infer it. Elementwise `+` and `*` require matching shapes. Use `@` for a supported matrix product and `add_bias` for the explicit bias operation.
- A scalar `f64` and a rank-zero tensor are distinct types. A reduction produces a rank-zero tensor. `tensor_to_scalar` extracts a scalar. Floating-point tensors carry numeric values. Typed `i64` tensors carry indices, labels, and masks on the PyTorch path.
- A `model` has a `params` record and a `forward` definition. Inside the definition, `p:Self.params` is the parameter argument. Outside, refer to the record by name, such as `p:Linear.params`, and call `Linear.forward(p,x)`.

[Vector source](examples/vector.axl) · [Linear model declaration](examples/linear.axl) · [Type and shape tests](tests/test_frontend.py)

## Authoring features

Use the linked source as the syntax template. The test column gives the check to run after an edit.

| Feature | Source pattern and meaning | Example | Test |
|---|---|---|---|
| Tensor layout and gradients | `reshape`, `transpose`, `assert grad(x)`, and `verify grad(x[1,2])` | [Layout and pullback](examples/layout.axl) | [Language updates](tests/test_language_updates.py) |
| Model composition | Local `import`, nested parameter records, and `repeat(Depth,SharedBlock.forward,p.block,x)` for shared weights. Model stacks can instead allocate independent blocks. | [Shared decoder](examples/shared_decoder.axl) and [Qwen graph](examples/qwen35-text/text.axl) | [Shared layers](tests/test_shared_layers.py) and [generation plans](tests/test_generation_plan.py) |
| Initialization and selection | `parameters native` uses declared initializers. `trainable [p.w]` selects one leaf. `p.*` selects a subtree. Exclusions and parameter groups refine the update. | [Shared decoder](examples/shared_decoder.axl) | [Authoring](tests/test_authoring.py) |
| Dataset fields and batch preview | A numeric `fields { id "row" x "features" target "label" }` maps JSONL keys to AXL arguments. A text `fields { document "message" }` selects the string to tokenize. `preview --batch 1` shows epoch-one sampler order. | [Numeric and text starters](axl/starter.py) | [Starter, field mapping and publication](tests/test_portability.py) |
| Optimization and validation | `training` names the loss, learning rate, batch size and epochs. `accumulate` combines microbatches. `select min loss` chooses a validation checkpoint. | [Selection and holdout](examples/select_epoch.axl) | [Resume, clipping, selection, shards](tests/test_training_controls.py) |
| Text generation and release | A `text` declaration specifies tokenization, boundaries and context. `generation` chooses decoding. `evaluation` scores outputs. A `workflow` can build, validate, and release a reloadable model. | [Model and tokenizer](examples/order_model.axl) and [release workflow](examples/train_dispatch.axl) | [Generation](tests/test_generation.py) and [release](tests/test_scratch_release.py) |
| Weight import and adaptation | `weights` maps local tensor names to AXL leaves. `from_model` starts a new run from saved parameters. `adapter` declares LoRA factors. `merge` folds a trained adapter into a standalone model. | [State dictionary mapping](examples/import_tiny.axl), [Safetensors mapping](examples/hybrid13/hybrid.axl), [LoRA](examples/tiny_lora.axl) | [Import](tests/test_weight_import.py), [LoRA](tests/test_lora.py), [merge](tests/test_merge.py) |
| Deployment and benchmarks | `deployment` selects checks and component-specific decode kernels. `benchmark` compares a candidate with a named reference. Strict and approximate policies have different evidence requirements. | [Trained routing contract](examples/order_contract.axl) and [contract syntax](CONTRACTS.md) | [Contracts and replay](tests/test_contracts.py) |
| Source inspection and edits | `inspect` reports a typed entry. `edit`, `history`, and `undo` support audited source revisions. | [Historical worked edit](MILESTONE_NOTES.md#inspect-preview-commit-and-undo-an-axl-edit) | [Revisions](tests/test_revisions.py) |

## Operators and backend scope

The current **standard-library** operator set is `add`, `mul`, `matmul`, `add_bias`, `relu`, `sum_all`, `mse`, `tensor_to_scalar`, `cross_entropy`, `accuracy`, and `argmax_class`. Reverse mode computes the parameter gradients in one backward traversal. Use `--gradient-mode forward` on stdlib builds or fixed-batch training for independent coordinate derivatives. Initializers support explicit weights, zeros, ones and seeded Xavier matrices.

The PyTorch registry also includes layout, head manipulation, attention, recurrence, embeddings, loss, and accuracy operations. Use `axl capabilities` to retrieve the installed operator names, then check the operator’s type rule or a fixture for its accepted ranks, axes and argument types. Supported ranks vary by operation. Text and advanced optimizer recipes run on PyTorch CPU. BF16 and INT8 deployment experiments apply to selected single-token decode operations. Training precision and deployment precision have separate evidence. [Typed registry](axl/ir.py) · [Standard-library backend](axl/portable.py) · [Deployment scope](CONTRACTS.md)

## Portable classification

`cross_entropy` consumes f64 scores `[B,C]` and signed integer class IDs `[B]`, and returns the mean negative log probability of the labeled classes. Both dimensions must be positive. The portable implementation subtracts each row's maximum before exponentiation. `accuracy` reports the fraction of correct rows. `argmax_class` returns the lowest column index among tied maxima. All three use zero-based class IDs.

An AXL test can write `assert result == [2,0,1]` against an i64 result. Integer expectations preserve all 64 bits. The verifier checks integer predictions exactly on reload and across backends, independently of floating-point tolerances. Use `--prediction-entry classify` when the model's forward entry returns scores and another function selects class IDs. See the [sensor classifier](examples/three-class/model.axl) and [tests](tests/test_portable_classification.py).

## Portable numeric recipes

`axl build SOURCE --recipe NAME --target stdlib-cpu` executes an unsharded `axl-dataset-1` numeric recipe using f64, constant-rate SGD or AdamW and the operator set above. Parameter groups scale the learning rate. Validation selection snapshots the best weights and patience counts consecutive evaluations without improvement. Use `--model-out` to export prediction weights and `--checkpoint` to write resume state. Use the same backend for `predict` and `--resume`. Each checkpoint binds the recipe, source digest, dataset digest, sampler and next position. AdamW checkpoints also store both optimizer moments per selected parameter. Both backends accept a final partial batch. A standard-library probe runs one update in isolation. Accumulation, clipping, SGD momentum, warmup, scheduled decay and adapters are outside the portable recipe subset.

On `torch-cpu`, `axl build SOURCE --recipe NAME --factorized-lora` and `axl probe SOURCE --recipe NAME --factorized-lora` opt into checked, factorized LoRA training for eligible unsharded non-corpus adapter recipes. Keep the same flag for resume. Incompatible graph uses and backend requests are rejected; inference and merges still use dense adapters. See [scope and authoring](design/Factorized_LoRA_Runtime.md).

For the checked frozen tied-head loss pattern, add `--bounded-loss-rows N` to `build` or `probe` with `--factorized-lora` on ordinary `torch-cpu` recipes without a separate metric. Keep both flags and the same positive tile size when resuming. It bounds output vocabulary projection rows during training and epoch loss evaluation, not total model memory. [Usage and limits](design/Bounded_Loss_Runtime.md). Optionally add `--bounded-eval-examples N` for epoch losses only, after a checked sample-independent leading-B prefix proof; retain N on resume. It does not bound training activations or change the standalone workflow holdout route. For a separate final test of a checkpoint-selected packed-base adapter, use `score-adapter` with `--checkpoint`, `--model`, `--adapter` and optional bounded loss/example flags. [Selected holdout scoring](design/Selected_Adapter_Holdout.md). [Evaluation batching](design/Bounded_Epoch_Evaluation.md). [Measured synthetic full-vocabulary CPU RSS](design/Native_CPU_Memory_Qualification.md) is evidence for that workload only. [Frozen BF16 storage with tiled FP32 projection](design/Frozen_Storage_Qualification.md) is an isolated CPU verification experiment, not a new runtime precision or pretrained/GPU fit claim. [Tied BF16 embedding/head with token and vocabulary tiling](design/Tied_Storage_Qualification.md) qualifies only a synthetic reduced-width full-vocabulary CPU fixture; it is not a native execution mode. [Mixed frozen storage across the complete reduced-width 32-block graph](design/Mixed_Storage_Qualification.md) verifies explicit per-leaf role selection and bounded FP32 compute on identical synthetic packed bytes, not a new runtime mode or a full-model fit claim.

For a separate opt-in packed-base CPU f32 adapter recipe, use `axl build SOURCE --recipe NAME --mixed-storage POLICY.json`. This selects explicit frozen BF16 storage with FP32 compute and bounded tied loss/evaluation; no automatic rounding. The policy includes exact matrix paths and positive projection, gather, loss, vocabulary and evaluation limits. Keep its contents unchanged for resume. JSON and binary `.axlc` mixed checkpoints are qualified for exact decoded resume, probe and selected holdout parity on the synthetic CPU fixture. Requires an ordinary `.axlw` from_model recipe; no separate metric, corpus/shards or combined execution flags. Use `axl probe SOURCE --recipe NAME --mixed-storage POLICY.json [--resume RUN.ck]` to verify one real update without saving artifacts or cloning frozen leaves. Mixed probes require actual changed factors, unchanged raw frozen bytes, and expected CPU placement. After the completed validation-selected run, use `axl score-adapter SOURCE --recipe NAME --model BASE.axlw --checkpoint RUN.ck --adapter ADAPTER.json --mixed-storage POLICY.json` with the same policy to score a reserved test split without widening the frozen base. Missing or changed mixed policy is rejected. [Policy, scope and verification](design/Mixed_Storage_Recipe.md). Actual Qwen pretrained weights and GPU memory fit remain unverified.

For the completed validation-selected mixed CPU f32 adapter, `axl export-adapter SOURCE --recipe NAME --model BASE.axlw --checkpoint RUN.axlc --adapter ADAPTER.json --mixed-storage POLICY.json --out NEW_DIRECTORY` exports only selected F32 LoRA factors, with explicit transposed external linear weight mappings, rank/alpha/scale and checkpoint/base provenance. No heldout scoring, dense merged base or automatic PEFT compatibility. [Safetensors factor export layout and limits](design/Selected_Adapter_Safetensors.md). Optional `--peft-qwen-text MAP.json` adds a scoped, explicitly mapped [Qwen3.5 text-only PEFT package](design/Selected_Adapter_PEFT_Package.md) alongside the original artifacts. The pinned synthetic reference tests exercise the actual PEFT loader; arbitrary architecture mapping, full pretrained model qualification, and GPU fit remain unverified. Optional `--merged-qwen-text MAP.json` also emits a [bounded merged Qwen3.5 text-only weight package](design/Selected_Merged_Qwen_Package.md) from that checked packed base. The synthetic CPU reference tests exercise a fresh Transformers load and AXL reimport with tied embedding identity; the optional map field `local_text_assets` stages the consumed config and caller-pinned compatible tokenizer JSON files for local text input, with scoped synthetic cached/uncached generation tests. Nested optional `stop_policy` (`axl-caller-stop-policy-1`) preserves model and tokenizer EOS IDs, validates the caller-selected stop set and pad against pinned assets, and stages a separate minimal generation config. Synthetic controlled-token tests qualify both stopping paths and the length cap without overriding the packaged IDs. Nested optional `tokenizer_metadata_additions` (`axl-tokenizer-metadata-additions-1`) explicitly pins every contiguous metadata-only special token and flags, preserving raw tokenizer bytes/IDs; default remains fail-closed. Nested optional `tokenizer_dispatch` (`axl-qwen-tokenizer-dispatch-1`) accepts the exact pinned derived Qwen2Tokenizer → TokenizersBackend consumer metadata digest, retains source metadata and records both hashes. The publisher metadata-only test qualifies fresh default `AutoTokenizer` with this explicit policy; the unmodified negative control differs. No full model/GPU fit or full-weight GGUF qualification. The independent [native GGUF metadata gate](design/Native_GGUF_Vocabulary_Qualification.md) checks vocabulary identities, Unicode preprocessing and separate stop decisions for pinned llama.cpp; it does not alter AXL's inference defaults or qualify native model execution.

New shuffled numeric recipes use `splitmix64-fisher-yates-v1`. Every epoch begins with input row indices in file order. The 64-bit SplitMix64 state starts at `(seed + zero_based_epoch) modulo 2^64`. For each remaining size from N down to 2, draw until the value is below the largest multiple of size at most 2^64, then swap index size−1 with draw modulo size. An unshuffled recipe uses `sequential-v1`. Resuming an earlier PyTorch checkpoint marked `cpu-randperm-epoch-v1` selects its original permutation generator. Epoch-one preview follows the sampler for a new run. Standalone PyTorch `fit` retains its historical shuffle default. Pass `--sampler splitmix64-fisher-yates-v1` for the same row order as a new numeric recipe. Resume automatically honors the recorded supported sampler when no override is given.

`axl verify SOURCE --recipe NAME --backends torch-cpu stdlib-cpu` compares the ordered row IDs, before/after losses, selected gradients, AdamW first and second moments, and all parameter values for each update. It reloads a checkpoint saved after the first update in a new interpreter for each backend, compares the remaining updates to uninterrupted execution and reloads the exported models for validation predictions. At least two updates are required. Use `--atol` and `--rtol` to set numerical tolerances. IDs match exactly. For a single backend, `build --audit-updates` includes full step traces for small unsharded fixtures. [Recipe parity tests](tests/test_portable_recipes.py)

## Evidence an AI can report

- **Checked** means the source compiled or a target plan accepted its requirements. **Executed** means the named backend ran the operation. Cite the fixture, backend, precision, and result when claiming execution.
- **Cross-backend parity** for Linear covers five forward intermediates, two SGD updates, and a fresh-process continuation on each backend. The measured losses were `2.5 → 1.40625 → 0.791015625` with zero comparison tolerance. Checkpoint interchange between backends remains unverified.
- **Qwen evidence** includes tokenizer fixtures, a reduced-width CPU comparison, and full-dimension graph and tensor-name checks. Full pretrained 4B training and accelerator performance remain unverified. Label measured fixture timings and full-model forecasts separately. [Qwen graph experiments](examples/qwen35-text/README.md) · [Tokenizer evidence](examples/qwen35-tokenizer/README.md)
- **Artifacts have different jobs.** A training checkpoint carries the state needed for resume. An exported model supplies weights for prediction or generation. A workflow receipt records what ran and how the release decision was made. [Dataset and checkpoint tests](tests/test_dataset.py) · [Workflow tests](tests/test_workflow.py)

For an installed version, `axl --help`, subcommand help, and `axl capabilities` expose its CLI surface. For a measured claim, use the matching entry in [TEST_RESULTS.json](TEST_RESULTS.json). The original design and milestone notes provide historical context. When a new feature ships, update this reference with its syntax, backend scope, smallest example, and acceptance test.


## Bounded-memory text training

Pass `--stream-text` to `build`, `probe`, `preview` or `plan` for a text recipe. The backend is PyTorch CPU. The flag is an execution option and requires no source edits. A schedule plan counts indexed windows. A target plan checks backend capabilities.

On entry the runtime reads the training and validation files record by record and tokenizes one document at a time. It writes unpadded next-token windows to a temporary SQLite database and checks train/validation document overlap on disk. The database uses a 512 KiB page-cache target. The input limit is 1 MiB per physical record including its newline. RAM use also depends on the tokenizer, model, context, batch size, and chosen optimizer. Temporary disk use grows with window count. Each command rebuilds the index and removes it on exit. Keep temporary disk space available for both splits.

Plain UTF-8 lines and mapped JSONL use the recipe's tokenizer, document boundaries, right padding and mask. Interleaved sources retain their component and line in window IDs. With shuffle disabled, window order matches the in-memory loader. With shuffle enabled, `text-feistel-blake2s-v1` computes each window position from the epoch and seed without allocating a corpus-sized permutation. `preview --batch` uses this order for epoch one. Checkpoints bind source, window contents, source IDs, sampler and cursor. Resume with the same mode. Existing in-memory training and its checkpoints keep their original sampler.

Epoch evaluation uses minibatches and weights each batch result by its count of scored tokens. The supported return operators are direct `masked_cross_entropy` and `masked_accuracy` with the recipe's input mask. Models whose logits depend on other rows in a batch are evaluated in those minibatches. Use `probe` for a single update. Full per-step traces are unavailable in bounded mode. Epoch summaries are retained.

Run `python benchmarks/text_stream.py` for the fresh-process Windows/Linux peak-memory measurement and `python -m unittest -v tests.test_text_stream` for window, mask, score, shuffle and restart comparisons.

## Share one acceptance case between trained models

Write one numeric test with data and expected outputs. Pass the exported weights at run time with `axl test SOURCE --case NAME --model FILE --target TARGET`. A supplied model takes precedence over the case's default model. With `axl verify SOURCE --recipe RECIPE --case NAME --backends torch-cpu stdlib-cpu` the same test runs on both full and both resumed exports. See [the thermostat program](examples/thermostat/model.axl).

Use `axl plan SOURCE --target stdlib-cpu` to get all static target blockers with source locations. Input files are checked during execution. Use `axl profile SOURCE --target stdlib-cpu --steps 5 --repeats 3` to compare forward and reverse gradient modes in separate CPU processes. Its JSON includes each sample, median build time per update and peak process memory.

## Inherited recipes, phase profiles and sampler seeds

Use `training CHILD extends PARENT { ... }` to override fields of a preceding recipe. `axl plan SOURCE --recipe CHILD` shows the effective differences and schedule. Use `study NAME for RECIPE uses PREVIOUS_STUDY` to apply the same evaluation rules to another recipe. `axl profile SOURCE --recipe CHILD --breakdown --steps N` measures a bounded CPU training run. `--study NAME --breakdown` measures a complete study. `axl experiment SOURCE --case NAME --seeds 17 29 --out DIRECTORY` trains a matched pair for each sampler seed. See the [inventory commands and report fields](examples/inventory-spec/capabilities/README.md#inherit-profile-and-repeat-an-experiment).

### Saved-model compatibility diagnostics

Strict reload still rejects a mismatch in the saved and current environment,
roots, parameter record names, or model source/typed identity. `E-MODEL`
in the bind phase now lists `mismatch_fields` and, when a saved environment
object is present, `environment_mismatches`: field and presence flags plus
saved/current values for recognized runtime fields. This does not authorize
cross-environment reload or alter saved weights. For a Python patch mismatch,
restore the pinned interpreter and rerun the original verification.
