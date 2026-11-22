# Historical AXL implementation notes through 0.36.0

These are the original milestone walkthroughs. Statements about the current release, prerequisites, planned work, and unsupported features refer to the milestone that introduced each section. For current behavior, use the [language reference](AXL_REFERENCE.md). For a new project, start with the [quickstart](Runtime-Quickstart.md).

## Portable training and project starters

Run from the extracted project root. `stdlib-cpu` uses only Python 3.12 and its standard library. The standard install and Windows setup still provide PyTorch. For the small backend alone, run from source with Python 3.12 or install with `python -m pip install --no-deps .`.

```powershell
python -m axl doctor --target stdlib-cpu --text
python -m axl train examples/linear.axl --entry loss --inputs examples/linear.json --trainable p.w --lr 0.25 --target stdlib-cpu --checkpoint step1.json
python -m axl train examples/linear.axl --entry loss --inputs examples/linear.json --trainable p.w --lr 0.25 --target stdlib-cpu --resume step1.json
.\axl.cmd verify examples/linear.axl --entry loss --inputs examples/linear.json --backends torch-cpu stdlib-cpu --trainable p.w --lr 0.25 --atol 0 --rtol 0
```

The small backend interprets f64 AXL functions, calls, parameter records, add, multiply, matrix multiplication, bias addition, ReLU, total sum, MSE, and scalar extraction. Coordinate-wise forward differentiation makes it suitable for small conformance fixtures. It supports explicit weights and zero/one initialization. Its fixed-batch SGD checkpoints bind source, inputs, trainable leaves and rate. Each backend resumes its own checkpoint. Recipe training, AdamW, text operators and accelerators use other implementation paths. Cross-backend verification requires PyTorch and compares the initial forward trace, two updates, gradients, all leaf values, and a fresh-process continuation for each backend. A failed comparison identifies its phase and value path. A gradient disagreement triggers a directional replay.

```powershell
.\axl.cmd init my-model --template numeric
.\axl.cmd preview my-model/model.axl --batch 1
.\axl.cmd probe my-model/model.axl
.\axl.cmd build my-model/model.axl --model-out my-model/trained.json
.\axl.cmd predict my-model/model.axl --entry Linear.forward --model my-model/trained.json --inputs my-model/inputs.json
.\axl.cmd init my-text --template text
.\axl.cmd preview my-text/model.axl --batch 1 --text
.\axl.cmd build my-text/model.axl --model-out my-text/trained.json
.\axl.cmd generate my-text/model.axl --generation complete --prompt bin
```

Replace the starter train and validation JSONL files with your data and edit the `fields` mapping in the training declaration. A numeric mapping such as `fields { id "row" x "features" target "label" }` maps each top-level JSON key to its AXL argument. Use unique string IDs across both splits and match each row's declared tensor shape. A text mapping such as `fields { document "message" }` tokenizes the selected string and derives next-token targets and masks. Local mapped splits are held in memory. Numeric manifests can be packed into shards with `axl shard`. Numeric preview currently supports unsharded manifests. `--batch N` shows the entire one-based batch in epoch-one order, including a final partial batch. Text rows include actual token IDs, shifted targets and padding masks. Existing text window previews remain available.

## Check a training target and observe one update

Run these commands from the extracted project. The Windows command launcher can use your existing environment.

```powershell
.\axl.cmd doctor --text
.\axl.cmd plan examples\jobs_adamw.axl --target torch-cpu
.\axl.cmd probe examples\jobs_adamw.axl
.\axl.cmd probe examples\tiny_lora.axl
.\axl.cmd plan examples\jobs_adamw.axl --target examples\no_matmul_gradient.json
```

`doctor` exercises matrix multiplication, backward and SGD on each advertised CPU precision. Omit `--text` for JSON. The registered backend is PyTorch CPU. A successful smoke test covers that kernel path and the reported precision.

`plan --target` checks the typed loss graph, called functions, adapter operations, gradients along selected parameter paths, precision and optimizer. It reads source and compile-time assets before opening training splits or binding checkpoint values. The result reports declared support. The ordinary `plan` command still resolves the data-dependent schedule. The final command above deliberately restricts an existing backend with a JSON profile and exits 1 with the source location of the missing gradient. Unknown backends also exit 1. Restriction files can remove named requirements from the installed backend. They cannot install kernels. This release reports equivalent implementations and device transfers only through the existing CPU execution policy; there is no automatic substitution or mixed-device execution.

`probe` uses the same data binding, sampler, autograd and optimizer as `build`. It runs through one optimizer update, including any pending gradient accumulation. It reports an example from the first microbatch, loss before and after on the last microbatch, applied gradient norms after averaging/clipping, changed parameters, frozen checks, and observed tensor devices. A zero update is reported explicitly and can be valid at an optimum. Use `--recipe NAME` to select a recipe or `--resume FILE` to inspect the next update from an existing checkpoint. Probing keeps the checkpoint read-only and skips model publication. The probe takes a diagnostic copy of weights. The planner estimates parameter payload for concrete shapes. Neither tool measures peak training memory.

Use the same `--target` with `build` to enforce the capability check before training. Run `python -m unittest -v tests.test_training_targets` for the fresh-project, unavailable-gradient, adapter, accumulation and checkpoint acceptance cases.

## Benchmark contracts and deployment plans

Declare component precision once, run paired CPU trials against an AXL reference, and get a JSON verdict for each speed, memory and quality requirement. Use the emitted replay arguments to identify a changed source expression or cache entry on identical token history. The trained order-routing fixture exercises the same deployment in ordinary text generation. [Syntax, metrics, scope and reproduction](CONTRACTS.md)

## Bytes read per generated token

The weight-traffic experiment runs the three feed-forward projections with FP32, BF16 and two INT8 kernels. It compares CPU latency, logical weight bytes, one-time encoding cost and prediction drift on the same inputs. It also runs a single feed-forward block at Qwen3.5-4B's official dimensions. [Measurements and reproduction commands](qwen35-text-README.md#feed-forward-weight-traffic)

## Feed-forward projection experiment

The CPU benchmark compares the usual AXL feed-forward expression, the same operations with a specialized execution path, and a single packed gate/up matrix multiplication. The experiment runs on local tensors and measures packing time, extra weight storage, logits, cache state and end-to-end generation latency. The shipping decoder continues to use independent projections. [Results and reproduction commands](qwen35-text-README.md#feed-forward-projection-experiment)

## Checked incremental decoding

Cached CPU generation now checks groups of small intermediate tensors together. If a group contains a NaN or infinity, AXL inspects the original values in program order and reports the first offending source expression. A request with a failed forward cannot resume from its partial cache. Training and traced forwards retain instruction-by-instruction diagnostics.

One-token generation also reuses rotary position factors across layers and specializes the convolution, normalization and state update. These execution choices apply automatically to eligible AXL graphs. [Benchmark and reproduction commands](qwen35-text-README.md#checked-decoding-in-033)

## Prompt recurrence

The existing `gated_delta` operator processes eligible CPU inference prompts in blocks of at most 32 tokens. A block computes the contributions of the ordered writes together and passes its final state to the next block. The cached and full-prefix executors share the implementation. Single-token generation and autograd use the serial recurrence. AXL model authors keep the same operator, model definition and checkpoint. [Measurements and reproduction](qwen35-text-README.md#prompt-recurrence-in-032)

## Model stacks and framework benchmarks

Declare an independent layer schedule once in a model's parameter record with `stack l = [LinearBlock,LinearBlock,LinearBlock,FullBlock] * 8`. Apply it with `stack(l,p,x)`. The compiler emits 32 ordinary checked calls with independent parameter paths `p.l0` through `p.l31`; the expanded definitions appear in `axl check`. Existing import mappings and model identities continue to work for the equivalent graph.

Run `axl benchmark examples/qwen35-text/performance.axl` with the optional reference dependencies. The declaration selects the architecture, dimension profile, local weights, prompts, reference adapter, tolerances and trial lengths. The report contains time to first token, later-token latency, total time, logit error, greedy agreement, reserved KV bytes and process peak memory. A failed comparison identifies the affected step and replays matching decoder layer boundaries when available.

## Cached generation

Use `cache incremental` in a text generation declaration or supply `--cache incremental` to `generate`. For a local model with token IDs, `axl decode` uses the incremental path by default. Supported causal graphs retain attention keys and values, convolution history, recurrent state and absolute positions for each request. [Qwen CPU example and framework benchmark](qwen35-text-README.md#cached-generation)

## Qwen3.5 text inference on CPU

The Qwen3.5-4B text decoder is defined in AXL. The full-size configuration compiles and covers the official index's 426 text tensors. A reduced-width fixture executes the same 32 layers and compares their outputs, final logits, greedy token choices and three gradients with Hugging Face Transformers. Both profiles share one forward definition and its weight mappings. See [the CPU parity example](qwen35-text-README.md) for the tested scope and reproduction commands.

## Load a checkpoint under a memory budget

AXL can now import local Safetensors into a portable binary base model and train from it with the existing `from_weights pretrained` declaration. The importer streams one aligned chunk at a time, checks finite values and hashes, validates ties, and atomically publishes the verified file. The store retains each independent tensor once in its original dtype and records the AXL orientation. The loader checks the manifest and payload checksums and creates private CPU tensor views or converts to execution precision as required. A moved store is independent of its source shards.

From the extracted project with your existing Windows environment:

```powershell
$env:AXL_PYTHON = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
$m = "examples\hybrid13\hybrid.axl"
.\axl.cmd import-weights $m --plan --budget-mib 16
.\axl.cmd import-weights $m --out base.axlw --budget-mib 16
.\axl.cmd predict $m --entry Hybrid.forward --model base.axlw --inputs examples\hybrid13\prompt.json
.\axl.cmd build $m --recipe low_rank --adapter-out low_rank.json
.\axl.cmd predict $m --entry Hybrid.forward --model base.axlw --adapter low_rank.json --inputs examples\hybrid13\prompt.json
& $env:AXL_PYTHON benchmarks\weight_memory.py
```

| Setting or output | Meaning |
|---|---|
| `budget_mib 16 buffer_bytes 1048576` | Optional fields inside a Safetensors `weights` declaration. They follow the mapping into a training recipe. The CLI accepts `--budget-mib` and `--buffer-bytes`. The smaller of the declared budget and CLI budget applies. |
| `estimated_import_working_bytes` | Planning estimate above an initialized CPU backend. It includes the payload buffer, a metadata allowance based on tensor counts and header sizes, and an 8 MiB backend reserve. The CLI rejects an estimate above budget. This is an estimate, not an OS-enforced process limit. |
| `checkpoint_file_bytes`, `stored_bytes`, `packed_payload_bytes` | File bytes, external tensor bytes including tied copies, and unique packed tensor bytes. The store also contains alignment padding and a checksummed manifest. |
| `execution_weight_bytes`, `training_bytes_by_recipe` | Base weights in the selected execution dtype, and per-recipe estimates for weights, gradients and optimizer slots. Activations, temporary matrices, allocator overhead and mapped source pages can raise execution peak memory. |
| Storage compatibility | `.axlw` selects binary Safetensors import. Explicit `.json` import, PyTorch state dictionaries and existing saved models remain available. Existing JSON-based training checkpoints resume on the original storage path. Full trained models, merges, and inference bundles still serialize as JSON. The memory benchmark covers import. |

The benchmark generates 32 MiB and 128 MiB single-tensor checkpoints locally. It measures peak resident memory against the warmed process baseline in a separate process per size and fails if the increase exceeds 16 MiB. The exact host measurements are in `TEST_RESULTS.json`. The packed and JSON paths are also compared after one and two rank-2 LoRA updates, including a fresh-process checkpoint resume and reload.

## Verify the real Qwen3.5-4B tokenizer

The release includes Qwen's tokenizer JSON, tokenizer configuration, upstream license and pinned token vectors. Only the Qwen text profile needs the optional Unicode regex dependency. From the same PowerShell session:

```powershell
& $env:AXL_PYTHON -m pip install "regex==2026.11.19"
$q = "examples\qwen35-tokenizer\text.axl"
.\axl.cmd tokenize $q --goldens examples\qwen35-tokenizer\goldens.json
.\axl.cmd tokenize $q --text "<|im_start|>user" --special
```

The compiled AXL text contract uses the pinned JSON, NFC normalization, the Qwen Unicode split expression, byte-level BPE, and `bos none`. The goldens cover 114 cases and 553 token occurrences. They check exact IDs and decoded UTF-8 bytes in ordinary and special-token modes. NFC can change decomposed input bytes during encoding. The boundary tests take already-formatted chat strings. Chat-template rendering and multimodal processing remain outside this release. The tokenizer fixture and the four-layer synthetic model use different vocabularies. The synthetic model retains its own tokenizer.

The release was exercised on Linux x86-64 with Python 3.12.14, PyTorch 2.7.1+cpu and regex 2026.11.19. The independent tokenizer oracle uses tokenizers 0.22.2 and is optional at runtime. Reproduce the complete suite with:

```powershell
& $env:AXL_PYTHON -m pip install "tokenizers==0.22.2"
& $env:AXL_PYTHON -m unittest discover -s tests -v
```

A real model checkpoint is still required to measure real inference and verify a fixed prompt's logits. The release includes no Qwen model weights.

## Run the portable hybrid decoder

The four-layer example defines its model, loss, tokenizer contract, import mappings, low-rank adapter and training recipes in AXL. It uses 4,704 independent parameters and ships with two small synthetic Safetensors shards. Run the following in PowerShell from the extracted directory. The launcher works with the existing Python 3.12.14 / PyTorch 2.7.1+cpu environment.

```powershell
$env:AXL_PYTHON = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
$m = "examples\hybrid13\hybrid.axl"
.\axl.cmd capabilities
.\axl.cmd check $m --brief
.\axl.cmd tokenize $m --text " hello<turn>hi" --special
.\axl.cmd import-weights $m --plan
.\axl.cmd import-weights $m --out base.json
.\axl.cmd export-weights $m --model base.json --out exported-shards
.\axl.cmd verify $m --model base.json --entry loss --inputs examples\hybrid13\loss-inputs.json --direction examples\hybrid13\direction.json --text
.\axl.cmd workflow $m --runs-dir hybrid-runs --text
.\axl.cmd profile $m --recipe adapt
.\axl.cmd build $m --recipe low_rank --adapter-out low_rank.json
.\axl.cmd merge $m --model base.json --adapter low_rank.json --out merged.json
.\axl.cmd generate $m --model merged.json --prompt "hello"
& $env:AXL_PYTHON -m unittest discover -s tests -p test_portable_hybrid.py -v
```

Choose a new directory for each export. The workflow receipt gives the path of the standalone bundle. Run `axl.cmd infer <bundle> --inputs examples\hybrid13\prompt.json` to score that token-ID batch. The source, pinned configuration, tokenizer bytes and native weights travel together.

| Authoring feature | Behavior in 0.27.0 |
|---|---|
| Pinned assets | `config "config.json" sha256 "…"` and `dim Width = config.hidden_size` read numeric sizes. A text declaration pins a local tokenizer and declares BOS, EOS and PAD. Changing an asset requires updating its digest in source. |
| Text and generation | Open UTF-8 byte tokenizer or deterministic Hugging Face JSON ByteLevel BPE with a complete byte alphabet, dense IDs and exact special-token spellings. `tokenize --special` recognizes explicitly allowed special strings. Ordinary corpus/prompt text treats them literally. The separately shipped Qwen profile supports its exact NFC and split pipeline. |
| Weights | Shard header preflight needs no PyTorch or weight-payload read. `map p.l*.qkv = "model.layers.*.linear_attn.in_proj_qkv.weight" transpose` expands only matching declared leaves. `tie "lm_head.weight" = p.embed` checks both copies on import. The optional inventory_sha256 pin covers external names, shard names, dtypes, shapes and payload hashes. The importer checks it before writing weights. Source SHA-256 and per-tensor inventory are recorded. Export restores external layout and dtype; exact hash round trips were checked for the untouched f64 execution of this fixture. |
| Hybrid text model | Three separate gated-delta layers, one gated full-attention layer, partial rotary positions, causal depthwise convolution, feed-forward blocks and shared input/output weights. Use `verify` for eager, dual-number and optional finite-difference checks. Inference recomputes context. |
| Training from external weights | One `from_weights pretrained` binds the declared checkpoint to a full-weight or LoRA recipe. The shipped recipe updates the final norm. The second trains rank-2 factors on the full-attention query and value projections. Mapped Safetensors now train through the binary base store. |
| Execution | Default CPU f64. After module/import lines, `runtime cpu f32` selects f32 lowering for the existing float types. `runtime cuda f32 fallback cpu` explicitly allows CPU on this CPU backend. Omitting the fallback rejects CUDA. Saved models and resume state check the execution environment. |
| Profiling | `profile SOURCE --recipe NAME` runs the entire full-weight recipe twice in fresh processes, using f64 and f32. It reports wall time for import/build/save, updates/s, whole-process peak resident bytes, validation loss, selected steps and maximum final parameter difference. The peak includes the interpreter and PyTorch. `import-weights --plan` separately estimates the raw resident weight bytes. |
| Release checks | `capabilities` lists registered primitives, implemented devices, precisions and local formats. `TEST_RESULTS.json` records this release's scoped test and benchmark evidence. |

The independent PyTorch oracle uses a scalar-time recurrence, explicit convolution shifts, complex rotations and PyTorch scaled-dot-product attention to check the AXL fixture. The bundled weights, corpus and tokenizer goldens are synthetic. A real 4B checkpoint, accelerator execution, offload, quantization, GGUF and distributed execution remain open. The numerical tests establish fixture compatibility, not useful language generation. Architecture and format references are [the published Qwen configuration](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json), [Transformers Qwen3.5 implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py) and [Safetensors format](https://github.com/huggingface/safetensors#format).

## Select weights, control training and reuse layers

Run these commands from the extracted project. They use the same CPU environment as 0.25.0.

```powershell
$env:AXL_PYTHON = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
.\axl.cmd check examples\select_epoch.axl --brief
.\axl.cmd plan examples\select_epoch.axl
.\axl.cmd workflow examples\select_epoch.axl --text
.\axl.cmd build examples\select_epoch.axl --max-batches 7 --checkpoint latest.axlc --model-out selected.json --brief
.\axl.cmd build examples\select_epoch.axl --resume latest.axlc --checkpoint latest.axlc --model-out selected.json --brief
.\axl.cmd build examples\shared_decoder.axl --model-out shared.json --brief
.\axl.cmd build examples\xor_classifier.axl --model-out classifier.json --brief
```

| AXL spelling | Semantics |
|---|---|
| `select min loss` or `select max correct` | Compare validation loss or the AXL function named by `metric`. The first evaluation qualifies. Later candidates must improve on the selected value by strictly more than `min_delta` (default 0). The earlier candidate wins ties. |
| `patience 2`, `eval_every 3` | Stop after two consecutive evaluated candidates miss. Evaluate every third completed epoch and at the configured final epoch. Default evaluation interval is one epoch. Omitting patience keeps training through the epoch limit. |
| `accumulate 3` | Combine three microbatch gradients at the same weights. Weight by row count, divide by rows actually present, and flush the final group at each epoch boundary. For a custom nonlinear batch loss this defines a row-weighted average of microbatch objectives. |
| `clip_norm 1` | Clip the global L2 norm across selected, averaged gradients before the optimizer update. |
| `warmup 2`, `decay_to 0.005` | Update 1 uses half the base LR and update 2 reaches the base LR. Decay is linear to the given value at the planned final update. Early stopping truncates this schedule. Without warmup the first update uses the base LR. |
| `group embeddings [p.embed] lr_scale 0.5` | Multiply the scheduled LR by 0.5 for that group in SGD or AdamW. Groups must select disjoint trainable leaves. Other leaves receive the scheduled rate. |
| `repeat(Depth,DecoderBlock.forward,p.block,x)` | Apply a preceding AXL function to the previous result while reusing its fixed arguments. Depth is a concrete integer from 1 through 1024. The checker expands typed calls and verifies the state type and shape. A single parameter record receives gradients from every use. |
| `expand_kv_heads(keys,Heads)`, `silu(x)` | Repeat each key/value head across its query group, or apply the elementwise SiLU activation. Both operators support eager gradients and the independent reference interpreter. |
| `audited = holdout fit_line using trained.model` | Evaluate the exported model on the numeric manifest's separate `test` split. The training loop does not open this file. The holdout stage checks IDs against the other splits and records test loss independently of validation. |

With selection enabled, `--model-out` publishes the best evaluated weights. The model step records the selected update. `--checkpoint` always saves the latest sampler position, optimizer state, pending gradient sums and selection history. A pause before the first evaluation returns a null model path. Resume with the same AXL recipe. Use `.axlc` for a binary tensor checkpoint or `.json` for a readable checkpoint. Both use atomic replacement and verify the state digest. The existing inference bundles retain their original format.

`plan` resolves the maximum update count, final effective batch, LR endpoints and group settings without updating the model. `--trace-updates` on `build` includes every actual base LR and effective row count. `--brief` omits the full run history. A workflow with a single declaration can omit `--case`. The full receipt retains candidate values and reasons.

### Sharded numeric data

`axl shard` converts an existing numeric dataset into a new directory. For example, run `.\axl.cmd shard examples\select_epoch.axl --rows 2 --out examples\selection-parts`, then set the recipe's dataset to `"selection-parts/dataset.json"`. Training and validation use the ordinary `build` and `workflow` commands. To supply existing independent-row shards directly, use an `axl-shards-1` manifest with arrays of split paths in `train` and `validation`, `reduction "row_mean"` expressed as a JSON key/value pair, and an integer `max_shard_bytes`. Parameters may come from the recipe or the manifest. Numeric sharded training currently requires `shuffle false`.

The shard reader enforces the serialized input limit on each read, checks IDs using a temporary on-disk index and checks content digests on reload. The byte limit controls source reads. PyTorch, model tensors, optimizer state, deserialized rows and each active batch also consume memory. Validation computes a row-weighted mean across batches, so supply row-mean loss and metric functions. The packer reads one original JSON split into memory. The training path reads shards. Raw-text corpora and pair-dependent metrics still use the eager data path.

For an offline Windows memory benchmark, run `& $env:AXL_PYTHON benchmarks\shard_memory.py`. For the new regression suites, run `& $env:AXL_PYTHON -m unittest discover -s tests -p test_training_controls.py -v` and repeat with `-p test_shared_layers.py`.

## Train and release a model from AXL

Two complete programs ship with this release. `examples/train_dispatch.axl` trains a two-block decoder from local text and requires exact continuations on its validation split. `examples/jobs_adamw.axl` defines a regression model, initializes its weights, trains with AdamW and sets an upper bound on held-out loss. Each workflow publishes a single inference bundle when its declared check passes. The bundle contains the AXL source, imported modules, trained weights, inference target and validation evidence. The installed AXL CPU runtime executes it.

From the extracted project directory, use your existing environment:

```powershell
$env:AXL_PYTHON = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
$dispatch = .\axl.cmd workflow examples\train_dispatch.axl --case train_and_release | ConvertFrom-Json
.\axl.cmd infer $dispatch.stages.ready.output.path --prompt 'PACK PIN/1/EAST -> '
$jobs = .\axl.cmd workflow examples\jobs_adamw.axl --case train_and_release | ConvertFrom-Json
.\axl.cmd infer $jobs.stages.ready.output.path --inputs examples\jobs.new.json
```

To try the trained examples immediately, substitute `examples\dispatch.bundle.json` or `examples\jobs.bundle.json` for the corresponding output path. Use `--text` on a workflow to see its stages and results, or inspect a saved receipt with `axl.cmd inspect <source> --receipt <receipt> --text`. Use the JSON output when chaining commands. A failed check returns exit code 1 and withholds the gated bundle. Each run writes to a fresh directory.

The text evaluator compares generated IDs, including EOS, on every validation row. The numeric validator uses the held-out loss at the exported epoch. Each release names its gate explicitly. Bundles verify content integrity and require the recorded runtime environment.

An AXL training recipe may specify `optimizer adamw` with optional `beta1` (0.9), `beta2` (0.999), `epsilon` (1e-8) and decoupled `weight_decay` (0.01). Bias correction uses completed optimizer steps across resumes. Decay applies to the selected trainable leaves. The default optimizer remains SGD. See [AXL_Roadmap.md](AXL_Roadmap.md) for the current scope and acceptance criteria for each remaining milestone. Earlier milestone sections record the capabilities of those versions.

## Train, verify and assess the same artifacts

`examples/tiny_workflow.axl` defines the training recipe, publication checks, behavior assertions and the stages that use them. From the extracted project directory, run:

```powershell
$env:AXL_PYTHON = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
.\axl.cmd workflow examples\tiny_workflow.axl --case adapt_and_check --runs-dir .\axl-runs --text
```

The shipped run deliberately finishes with one failed retention assertion and exit code 1. Omit `--text` for JSON. To inspect the same run later, pass its printed receipt path to `axl.cmd inspect examples\tiny_workflow.axl --receipt <path> --text`. To run the regression tests, use `& $env:AXL_PYTHON -m unittest discover -s tests -p test_workflow.py -v`.

```axl
workflow adapt_and_check {
    trained = build short_sequences
    attached = assess goals using trained.adapter
    published = merge publish using trained.adapter
    standalone = assess goals using published.model
}
```

Each invocation creates a unique directory under `--runs-dir`. Output references have a kind and can refer to earlier stages in the same workflow. A build yields an adapter or a model according to its recipe. A merge consumes its declared adapter type and yields a model. The compiler rejects incorrect kinds, forward references and duplicate labels. The runtime checks the producer's digest before using its output; a merge's `using` reference takes precedence over any default adapter path in the merge declaration. Each receipt records the resolved paths, content digests, lineage, verification summaries and assertion results. A failed assertion allows later stages to run. An execution or publication error stops dependent work and preserves the receipt and earlier artifacts. `inspect --receipt` reads the historical record and indicates if the current source has changed.

```axl
behavior goals for generation tiny {
    pass stop_after_ab prompt "AB" expect ""
    retain complete_b prompt "B" expect "ABA"
}
```

Both rules compare the UTF-8 continuation and EOS token exactly. `pass` requires the candidate to match. `retain` requires both the baseline and candidate to match. The generation policy supplies the baseline artifact and decoding settings; the workflow selects the candidate. Failure records identify the case, side, and zero-based offset and IDs of the first differing token. In this fixture, both the attached adapter and merged model learn to stop after AB. For prompt B, each produces AB then EOS; the required continuation is ABA then EOS.

```axl
suite release_checks for generation tiny {
    logits bos {tokens:[[256]]}
    logits batch {tokens:[[256,65,66],[256,67,68]]}
    logits utf8 {tokens:[[256,195,169]]}
    generate stop_after_ab "AB"
    generate complete_b "B"
    generate alternate "CD"
    generate empty ""
}

merge publish for task_delta {
    base "tiny.imported.model.json"
    verify_suite release_checks
}
```

The suite checks the serialized candidate against the attached adapter. It checks each tensor's exact shape and values. For generation it launches one fresh Python backend process to load the candidate once and reproduce every prompt's token IDs and stopping reason using the same AXL policy. The worker checks source, environment and candidate fingerprints. A mismatch identifies the named case and the first differing coordinate or token. The previous output stays in place if verification fails. A passing fixture reports 2,590 logits and 10 generated token decisions without printing the arrays. Independent PyTorch reference tests still check the backend's numerical implementation.

## Milestone 9B — publish a standalone LoRA model

`merge` folds one CPU f64 adapter into its recorded base and writes ordinary `axl-model-2` weights. The bundled deployment uses three files: `tiny.short.merged.model.json`, `tiny_standalone.axl`, and its import `tiny_core.axl`. With the existing backend installed, these files support inference without the training source, original base, adapter or external PyTorch checkpoint.

```axl
merge short_model for task_delta {
    base "tiny.imported.model.json"
    adapter "tiny.short.adapter.json"
    verify_inputs "tiny.merge.inputs.json"
}
```

The merge validates the adapter contract and exact base digest. It applies `W + (alpha/rank) * (A @ B)` to the selected matrices and carries forward all other parameter values, the model identity, and the text contract. The output records the base and adapter digests and steps, target paths, rank and scaling. Its step is the adapter's training step. Merging performs no optimizer update.

`verify_inputs` takes an ordinary JSON input fixture for the adapter's forward entry. When supplied, AXL writes a temporary candidate, reloads it, compares every output to the attached adapter exactly, then publishes the verified file atomically. A failed check preserves the previous output. The JSON receipt includes the output digest, verified shape, element count and error. Without a fixture, the receipt reports `verification: null`. The supplied recipe verifies 1,554 logits on a two-row batch.

Run in PowerShell from the extracted project directory:

```powershell
$env:AXL_PYTHON = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
.\axl.cmd merge examples\tiny_lora.axl --case short_model --out short.local.model.json
.\axl.cmd generate examples\tiny_standalone.axl --model short.local.model.json --prompt B --text
.\axl.cmd predict examples\tiny_standalone.axl --model short.local.model.json --entry Tiny.forward --inputs examples\tiny.merge.inputs.json
.\axl.cmd compare examples\tiny_lora.axl --case published --text
& $env:AXL_PYTHON -m unittest discover -s tests -p test_merge.py -v
```

`compare` uses the bundled merged artifact; the test suite verifies it is byte-identical to a fresh merge. Both attached and standalone models score 1/2 on the 9A completion fixture, gaining row 1 and losing row 2 relative to the base. The three independent input cases cover 2,590 logits. Additional tests check fresh-process generation in an isolated deployment, untouched base and adapter files, a zero adapter, a rectangular target with nonunit scaling, and failure before publication.

To merge your own trained adapter, supply `--model` and `--adapter` together with the AXL source that declares it. Add `--verify-inputs` to verify that direct merge. Alternatively, select `--case` and override individual paths. Declaration paths are relative to the AXL source; command-line paths are relative to the working directory. The release supports native CPU f64 weights. Quantized, GGUF and external-format exports remain future work.

## Milestone 9A — native LoRA adapters

The `tiny_lora.axl` experiment trains two low-rank updates against the imported CPU f64 Tiny decoder. The shared model definition lives in `tiny_core.axl`. The adapter, its training recipe, the independent-logit parity test, and the held-out evaluation are all declared in AXL.

```axl
adapter task_delta for Tiny.forward {
    lora [p.block.q, p.block.v] rank 2 alpha 2
}
```

In a training recipe, `from_model "tiny.imported.model.json"` supplies frozen weights and `adapter task_delta` selects the trainable factors. For a selected matrix `W[in,out]`, the eager backend evaluates `W + (alpha/rank) * (A @ B)`. It materializes a dense effective matrix in memory. A and B have shapes `[in,rank]` and `[rank,out]`. A uses a CPU generator seeded by the recipe and uniform bounds ±1/√in, in target declaration order. B starts at zero. The two 8×8 targets here introduce 64 trainable f64 values. See `inspect` for factor shapes, scaling and the frozen parameter list.

From the extracted project directory in PowerShell:

```powershell
$env:AXL_PYTHON = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
.\axl.cmd inspect examples\tiny_lora.axl --text
.\axl.cmd test examples\tiny_lora.axl --case initial_logits --text
.\axl.cmd build examples\tiny_lora.axl --adapter-out short.local.adapter.json
.\axl.cmd generate examples\tiny_lora.axl --adapter short.local.adapter.json --prompt AB --text
.\axl.cmd evaluate examples\tiny_lora.axl --case completions --adapter short.local.adapter.json
.\axl.cmd compare examples\tiny_lora.axl --case adaptation --text
& $env:AXL_PYTHON -m unittest discover -s tests -p test_lora.py -v
```

`compare` uses the bundled `examples/tiny.short.adapter.json`; the release test checks that the recipe reproduces its bytes. To compare a different run, change the adapter path in the comparison declaration. The `evaluate` command returns exit code 1 when any row fails exact matching. Here row 1 (prompt AB) is gained and row 2 (prompt B) is lost. Both models score 1/2. These two cases test behavior change and retention.

| Capability | 9A behavior |
|---|---|
| Training and prediction | Local CPU f64 SGD with optional momentum. Choose concrete matrix leaves and share the base across multiple adapters. `predict`, `generate` and `evaluate` accept one `--adapter`. |
| Initial parity | The shipped zero-step adapter reproduces base logits exactly and matches all 2,590 independently computed PyTorch logits within tolerance. |
| Portable adapter | `axl-adapter-1` contains the factor tensors, target contract, name, environment, step and digest of its exact base. Reuse the matching base and AXL declaration. |
| Resume | Use `--checkpoint`, then `--resume` with the same recipe. The checkpoint records factor values, momentum and data cursor. A fresh-process fourth update reproduces uninterrupted training byte for byte. |
| Current limits | One adapter per execution, fixed rank and alpha across selected targets, local eager CPU f64. Merging, quantized bases, fused kernels and Qwen-scale execution are outside 9A. |

The import and adapter experiments keep the same AXL model namespace. Factoring Tiny into a shared file refreshed the source fingerprint in the bundled native base. Its external checkpoint and numerical weights are unchanged. Artifacts from a previous import must be paired with their recorded base.

## Reuse a model and compose its replay data

`orders.axl` and `docks.axl` share their model, loss, metric and text contract through a single header declaration. Edit their common implementation in `examples/order_model.axl`. The dock replay recipe now builds its training stream directly from two local UTF-8 files.

```axl
import "order_model.axl"

corpus replay = interleave {
    pack "orders.train.txt"
    route "docks.train.txt"
}
```

Inside a training recipe, `corpus replay` selects that composition. Keep the validation split explicit, for example `validation "docks.validation.txt"`. Each pass takes one document from each component in declaration order until all files are exhausted. Write `pack "orders.train.txt" take 2` for two PACK documents per round. Shorter components drop out when exhausted. Every input document appears once per pass, including any duplicate rows present in the source data. This ratio controls document order. Epoch shuffling still follows the recipe's sampler and seed. Use `shuffle false` to train in the displayed order.

`preview` identifies the component and original line for every training window it shows. Content shared between any training component and the configured validation file raises `E-SPLIT`. Repeated component paths or labels are errors. Checkpoints include the resolved source dependencies and a fingerprint of the ordered windows and their component origins.

Imports use relative local `.axl` paths in the module header. Libraries can contain dimensions, dimension constraints, functions, models, text contracts and further imports. Shared dependencies compile once per root. Conflicting names and cycles produce diagnostics. Imported functions participate in the same type checks, gradient execution, model compatibility checks and inspection as local functions. Inspect the caller to see dependency fingerprints and the defining file of each function. Open the defining file to edit an imported declaration. Training recipes, tests, evaluations and corpus declarations belong in the experiment file in this release. Corpus composition supports line-based text datasets.

Run from the extracted project directory with the existing Windows CPU environment:

```powershell
$env:AXL_PYTHON = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
.\axl.cmd preview examples\docks.axl --recipe dock_replay --split train --limit 4 --text
.\axl.cmd build examples\docks.axl --recipe dock_replay --model-out replay.local.model.json
.\axl.cmd evaluate examples\docks.axl --case docks --model replay.local.model.json
.\axl.cmd evaluate examples\orders.axl --case routes --model replay.local.model.json
& $env:AXL_PYTHON -m unittest discover -s tests -p test_modules_replay.py -v
```

The replay build uses 48 PACK and 48 ROUTE training documents. With the pinned environment, 720 updates produced the same parameter values as the original hand-interleaved replay fixture. Both held-out evaluations scored 16/16 through EOS. The older replay text file remains in the examples as a test oracle.

## Verify an import and measure retention

From the extracted project directory in PowerShell, use the existing CPU environment:

```powershell
$env:AXL_PYTHON = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
.\axl.cmd test examples\import_tiny.axl --case import_logits --text
.\axl.cmd compare examples\transfer.axl --case adaptation --text
& $env:AXL_PYTHON -m unittest discover -s tests -p test_parity_comparison.py -v
```

Both AXL commands also emit machine-readable JSON when you omit `--text`.

```axl
test import_logits for Tiny.forward {
    model "tiny.imported.model.json"
    reference "tiny.pytorch.logits.json"
    compare logits atol 1e-12 rtol 1e-12
}
```

The test binds each fixture's inputs to the typed entry, verifies the imported model's recorded checkpoint SHA-256, then compares every output element in row-major order. Expected and actual tensor shapes must match. An element passes when `abs(actual - expected) <= atol + rtol * abs(expected)`. Specify at least one tolerance. An omitted tolerance is zero. The JSON report includes the fixture's SHA-256 and native model digest. A failed comparison exits with code 1 and identifies the first failing case and coordinate or the two incompatible shapes.

The local `axl-reference-1` JSON file declares `entry`, `source_sha256`, and ordered `cases`. Each case has a unique string `id`, named data `inputs`, and finite f64 `logits` in AXL's tensor fixture format. To recreate the shipped fixture using the independent PyTorch implementation, run:

```powershell
& $env:AXL_PYTHON examples\external_tiny.py --checkpoint examples\external_tiny.pt --reference tiny.reference.json
Get-FileHash tiny.reference.json, examples\tiny.pytorch.logits.json
```

```axl
comparison adaptation {
    parent "orders.model.json"
    child head "docks.head.model.json"
    child full "docks.full.model.json"
    child replay "docks.replay.model.json"
    task route "docks.axl" docks
    task pack "orders.axl" routes
}
```

A task names an AXL source file and one of its existing evaluations. Paths resolve relative to the declaring file. The runner verifies every child's recorded direct-parent digest before scoring. For each task it evaluates the same documents and generation policy with each model, including the parent. Scores count exact generated continuations through EOS. Gained and lost rows use one-based document IDs within the indicated split. JSON includes model, task source and split digests. The command exits successfully for a valid comparison, including one that measures a regression. A missing task, incompatible model or lineage mismatch yields an error.

## Milestone 8B — Import local PyTorch weights

An AXL `weights` declaration maps external tensor names to fields in an existing AXL model. The imported result is a native `axl-model-2` artifact and works with `predict`, `generate` and an 8A `from_model` training recipe. The AXL source supplies the architecture. Importing weights requires no model-specific Python adapter.

`examples/external_tiny.pt` comes from a separate PyTorch implementation in `examples/external_tiny.py`. That producer uses standard PyTorch modules, trains a one-block, two-head decoder for 80 SGD updates, and writes its tensor state dictionary. The AXL model has width 8, feed-forward width 16, a 259-ID byte vocabulary and 16 context positions. Both the external checkpoint and the imported AXL model are included.

From the extracted directory in PowerShell:

```powershell
$env:AXL_PYTHON = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
.\axl.cmd inspect examples\import_tiny.axl --text
.\axl.cmd import-weights examples\import_tiny.axl --case external --out tiny.reimported.model.json
.\axl.cmd generate examples\import_tiny.axl --model tiny.reimported.model.json --prompt AB --text
.\axl.cmd test examples\import_tiny.axl --case imported_prefix --text
.\axl.cmd build examples\import_tiny.axl --recipe adapt --model-out tiny.adapted.model.json
& $env:AXL_PYTHON -m unittest discover -s tests -p test_weight_import.py -v
```

The training recipe starts from the included `examples/tiny.imported.model.json`. The import test checks that a fresh conversion is byte-identical to that file and actually trains from the newly converted copy. To reproduce the external checkpoint independently, run `& $env:AXL_PYTHON examples/external_tiny.py --out tiny.reference.pt`. The tests compare the regenerated PyTorch parameters exactly.

| Import rule | Behavior |
|---|---|
| Format | One local PyTorch `state_dict` containing named dense f64 tensors. PyTorch reads it on CPU with `weights_only=True`. |
| Layout | A line such as `map p.block.q = "block.query.weight" transpose` converts a PyTorch linear layer's output-by-input matrix to the input-by-output matrix used by AXL's `@`. Embeddings and RMS-normalization scales use identity mappings. |
| Validation | All external keys and all destination leaves must be accounted for exactly once. The compiler checks names, mapping coverage, concrete extents and transpose rank. The importer checks actual keys, dtype, shape, shared storage and finiteness before atomically writing the model. A failed conversion preserves the prior output. |
| Provenance | The model stores the SHA-256 of the external file bytes, the import declaration and the complete key-to-field mapping. Imported training starts at AXL step zero. A later adapted child identifies this native artifact as its parent. |
| Tokenizer | The optional `text` field attaches an AXL text contract. The author supplies this contract from knowledge of the external model. Tensor shapes alone cannot establish vocabulary order or token meaning. |

**Numerical parity on CPU f64.** Across four input configurations including BOS alone, a batch of two ASCII prompts, multibyte UTF-8 text and a full 16-position context, all 9,842 logits matched the original PyTorch decoder within 1.34e-15 absolute error. Five greedy prompts produced the same 17 token choices. On a separately masked training batch the losses matched (4.725389425641833) and the largest difference in any parameter after one SGD update was 2.78e-17. A control removed the transpose from a square query matrix. It passed the shape check but changed the logits, demonstrating why numerical comparison is needed.

This importer covers local f64 PyTorch state dictionaries with identity and rank-two transpose mappings. Other serialization formats, subword tokenizer import, automatic architecture conversion, tied-parameter mappings, sharded checkpoints, quantized weights and Qwen-specific architecture support remain outside 8B.

## Milestone 8A — Adapt a saved model

`from_model "orders.model.json"` in an AXL training recipe starts a fresh run from the saved parameter values. The path is relative to the AXL source. The new recipe chooses the loss, dataset, trainable leaves, learning rate, epoch count and shuffle seed. The optimizer starts with zero velocity and the new dataset starts at epoch zero, row zero. The child's step counter counts its own updates. To continue this run after an interruption, use its `--resume` checkpoint and the same base model.

The three training recipes in `examples/docks.axl` use one decoder and the same saved parent. For example, the head-only recipe contains:

```axl
training dock_head {
    from_model "orders.model.json"
    corpus "docks.train.txt"
    validation "docks.validation.txt"
    text order_bytes
    loss loss
    metric score
    trainable [p.head]
    lr 0.015
    momentum 0.85
    batch_size 8
    epochs 120
    seed 19
}
```

### Dock-code learning and PACK retention

A `PACK` prompt asks for the original destination. A `ROUTE` prompt asks for the destination's dock code. EAST maps to D2, WEST to D4, NORTH to D1 and SOUTH to D3. The new corpus uses the original partition of product, quantity and destination combinations: 48 training combinations and 16 held out. Each exact score requires the entire suffix and EOS.

| Starting model or recipe | New ROUTE task | Original PACK task | Parameter tensors changed |
|---|---:|---:|---:|
| Saved base, before adaptation | 0/16 | 16/16 | 0 |
| `dock_head` on ROUTE | 0/16 | 0/16 | 1 of 19 |
| `dock_full` on ROUTE | 16/16 | 0/16 | 19 of 19 |
| `dock_replay` on ROUTE and PACK | 16/16 | 16/16 | 19 of 19 |

The head-only and full runs used the same minibatches and optimizer settings for 720 updates. Freezing both decoder blocks preserved their parameter values, but the output head still controlled the answer. The replay run interleaved the 48 original training documents with the 48 new training documents and trained for 60 epochs. All three runs used 720 updates and batch size 8. The replay run saw each ROUTE example half as often. Both validation sets stayed out of training. These measurements describe this synthetic task on CPU f64.

### Reproduce in PowerShell

Run from the extracted project folder:

```powershell
$env:AXL_PYTHON = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
foreach ($variant in 'head','full','replay') {
    .\axl.cmd build examples\docks.axl --recipe "dock_$variant" --model-out "docks.$variant.model.json"
    .\axl.cmd evaluate examples\docks.axl --case docks --model "docks.$variant.model.json"
    .\axl.cmd evaluate examples\orders.axl --case routes --model "docks.$variant.model.json"
}
.\axl.cmd generate examples\docks.axl --model docks.replay.model.json --prompt "ROUTE PIN/1/EAST -> " --text
& $env:AXL_PYTHON -m unittest discover -s tests -p test_adaptation.py -v
```

For these evaluation commands, exit status 1 with a score report means at least one continuation missed its expected suffix. The two ROUTE-only variants have the misses shown in the table. Use `--row 1` to inspect one example. The ZIP also contains all three adapted models under `examples`, ready for immediate evaluation.

### Initialization, lineage and resume

* Use `build --recipe dock_head --max-steps 0` with `--model-out` or `--checkpoint` to inspect step zero of an adaptation. Tests compare every logit in the validation batch with the base, verify zero optimizer velocity, and check all 18 frozen tensors after the first update.
* Adaptation accepts a compatible AXL inference model in `axl-model-2` format. It checks the artifact checksum, forward graph, parameter records, runtime environment, shapes and applicable text contract. A different loss over the same model is supported. For a JSON dataset, omit the manifest's parameter map. For a text recipe, `from_model` replaces `parameters native` or an external initializer file.
* The model payload's `lineage` records the canonical parent payload digest, its step, the child recipe and every selected parameter path. A checkpoint binds those values into its run signature. Replacing the parent with a different artifact prevents resume. Model and checkpoint output paths are checked against the base path before writing.
* A fresh-process test compares update two after interruption with uninterrupted execution. Both the child model file and the training checkpoint, including momentum and sampler position, match byte for byte.

The training declarations, loss and evaluations are AXL source. Python/PyTorch implements the backend and regression tests. This release supports local AXL model weights. External framework imports, Qwen, LoRA, GPUs, GGUF and distributed training remain outside this milestone.

## Named evaluations, native initialization and shared text specifications

Run from the extracted project folder in PowerShell:

```powershell
$env:AXL_PYTHON = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
.\axl.cmd evaluate examples\orders.axl --case routes
.\axl.cmd evaluate examples\orders.axl --case routes --row 1
.\axl.cmd inspect examples\orders.axl --text
.\axl.cmd build examples\orders.axl --model-out orders-rebuilt.model.json
.\axl.cmd evaluate examples\orders.axl --case routes --model orders-rebuilt.model.json
& $env:AXL_PYTHON -m unittest discover -s tests -v
```

**Evaluations.** This definition in the work-order program preserves the space after the arrow and defines what counts as success.

```axl
evaluation routes for generation dispatch {
    split orders.validation
    prompt through first " -> "
    expect remaining_text then eos
}
```

`evaluate` returns the model digest, exact-match count, stop-reason counts and failing row IDs. Each ID is a one-based line number in the declared split. Corpus changes can change line numbers. Use `--row ID` to run that document alone and see its generation trace. On mismatch, `first_difference` records the zero-based suffix offset and expected/actual IDs. A missing ID is JSON `null`. Exit status 0 means every evaluated document passed. A score failure returns status 1 with a report on stdout. Invalid input returns a diagnostic on stderr.

**Initializers.** Declare a rule directly on a parameter, for example `w:Tensor[2,1;f64] = ones` or `head:Tensor[Width,Vocabulary;f64] = xavier_uniform(110)`. Inside `params { ... }`, `default ones` or `default zeros` supplies a rule for unannotated tensor fields in that record. An explicit field rule overrides the default. A nested record keeps its own rules. `first:DecoderBlock.params seed_offset 90` adds 90 to the block's explicit random seeds. The second block uses offset 100. Inspecting a native training recipe shows every resolved leaf and seed. Concrete tensor extents are required for initialization, and Xavier requires a nonempty matrix.

`parameters native` selects these declarations in a training recipe. For a JSON dataset using native initialization, omit the manifest's parameter map. For fixed inputs, `check`, `run`, `train`, `verify` and `inspect` can initialize a missing model record from its declarations. Supplying the whole record explicitly takes precedence. Existing external initializer files remain supported. The old `orders.params.json` is retained as a regression fixture. The work-order program trains without reading it.

**Text compatibility.** Both training and generation now say `text order_bytes`, referencing this declaration:

```axl
text order_bytes {
    tokenizer utf8_bytes
    documents lines
    padding right
    context Context
}
```

The contract includes the 259-entry vocabulary, BOS 256, EOS 257 and PAD 258. The saved model contains the resolved settings and their SHA-256 fingerprint. A generator using a named text specification checks the contract before its first forward pass. A source containing the model, its text specification and its generation declaration can run without the training declaration or either corpus file. For older, untagged models use their original recipe-based generation declaration. A named text policy requires a tagged export. The new work-order artifact was rebuilt from native initializers for 720 updates. All 19 saved parameter tensors match the preceding release exactly.

**Attention-cache experiment.** Run `& $env:AXL_PYTHON benchmarks\kv_cache.py` to benchmark the two-block fixture. It compares full-prefix and cached execution using the same PyTorch CPU kernels, one thread, f64 and ten alternating timed runs per mode. Each timing covers prefill and generation for all 16 validation prompts. Model loading is excluded. One run produced medians of 16.56 ms full-prefix and 14.42 ms cached. Both selected the same 88 token IDs as AXL. Maximum difference across all logits was 1.34e-14 (rounded upward). This benchmark measures a decoder-specific prototype. The general AXL interpreter continues to use full-prefix generation.

## Milestone 7B — Generate text with a trained AXL model

Give the shipped work-order decoder a prompt ending at the arrow. It predicts the first destination byte, appends that byte to its input, and repeats until EOS or a configured limit. A single prompt requires only the AXL source and its saved model. Training and corpus evaluation read the two text splits.

```powershell
$env:AXL_PYTHON = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
.\axl.cmd generate examples\orders.axl --prompt "PACK PIN/1/EAST -> " --text
.\axl.cmd generate examples\orders.axl --evaluate validation --after " -> " --text
.\axl.cmd test examples\orders.axl --case route_east --text
& $env:AXL_PYTHON -m unittest discover -s tests -p test_generation.py -v
```

The first command generates `EAST` and stops at EOS. Keep the space after the arrow. Add `--trace` to see the context length, selected token ID and its raw logit at each step. The JSON output includes the effective policy, model digest, prompt, continuation, exact generated IDs (including EOS when selected), UTF-8 validity and stop reason.

The policy and its acceptance test live in `examples/orders.axl`:

```axl
generation dispatch for OrderLM.forward {
    text order_bytes
    model "orders.model.json"
    strategy greedy
    max_new_tokens 12
}

test route_east for generation dispatch {
    prompt "PACK PIN/1/EAST -> "
    expect "EAST"
}
```

The compiler checks the selected AXL entry accepts the recipe's model parameter records and one `tokens` input of shape `[B,T;i64]`, with variable time. Its result must be f64 logits of shape `[B,T,259]`. `axl inspect --text` shows the declaration. Declare another policy in the same program and choose it with `--generation NAME`. A model path in AXL is relative to the source file. The optional CLI override `--model PATH` uses the calling directory.

| Generation behavior | Tested scope |
|---|---|
| Greedy | Selects the highest logit among byte IDs 0–255 and EOS (257). Lowest ID wins a tie. BOS (256) starts the prompt and PAD (258) is excluded from outputs. |
| Seeded sampling | Set `strategy sample`, `seed`, `top_k` and `temperature` in AXL, or pass the CLI overrides below. Sampling uses a private CPU generator per prompt, stable top-k ordering and temperature-scaled softmax. Replay is scoped to the pinned backend. |
| Limits | The token budget counts EOS. A zero budget produces an empty continuation. At a full context the decoder can make one last prediction. A further step stops with `context_limit`. EOS takes precedence on the last permitted prediction. When the budget runs out first the reason is `max_new_tokens`. An oversized initial prompt gives `E-CONTEXT`. |
| UTF-8 and files | `--prompt` accepts one line, including an empty string. `--prompt-file` accepts one UTF-8 line, with an optional final newline. Context counts the initial BOS and payload bytes. Invalid or partial generated UTF-8 retains its exact IDs and sets `utf8_valid` to false. The display substitutes the Unicode replacement character. |
| Evaluation | `--evaluate validation --after " -> "` splits each line at the first literal delimiter. The prefix including the delimiter is the entire prompt. Exact match requires all expected suffix bytes followed by EOS. A native `expect` assertion uses the same criterion. |

```powershell
.\axl.cmd generate examples\orders.axl --prompt "PACK " --strategy sample --seed 42 --top-k 5 --temperature 0.8 --max-new-tokens 12 --trace
```

**Observed on the 16 held-out orders:** the original decoder completed all 16 destinations through EOS. An independent PyTorch implementation fed its own outputs back through both decoder blocks. Across 88 choices, including 16 end tokens, it selected the same ID at every step. The largest absolute difference in the chosen logits was 1.43e-14 (rounded upward). Tests also changed the expected suffix while keeping the prompt fixed and verified identical generated IDs and traces.

Execution uses CPU f64, recomputes the current prefix each step and keeps the configured context bound. The shipped experiment covers a synthetic work-order grammar. KV caching, sliding windows, batched decoding, pretrained-model loading, GPUs and distributed generation remain outside 7B. `TEST_RESULTS.json` retains earlier milestone results and records this release under `milestone_7b`.

## Milestone 7A — Train a causal language model from local text

Write one UTF-8 document per line in each of two local files. In `examples/orders.axl`, the `training orders` declaration selects both files, the tokenizer, the document boundary, the padding policy, the context length and the optimizer settings. The same AXL file defines the two-block decoder, its loss and its metric. The declaration `corpus orders validation` inside the held-out test reuses the recipe's validation text and checks at least 88% token accuracy. The causality test changes a future byte and checks earlier logits for equality. The model fields specify seeded initializers. The earlier JSON representation is included for compatibility tests. The backend implements the file reader, tensor operations, autograd and checkpoint I/O. Training requires no user-written Python or downloaded weights.

Run these commands from the extracted project directory in PowerShell using the existing environment. The Windows setup instructions below cover a new installation.

```powershell
$env:AXL_PYTHON = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
.\axl.cmd preview examples\orders.axl --split validation --limit 1 --text
.\axl.cmd preview examples\orders.axl --split validation --limit 1
.\axl.cmd build examples\orders.axl --model-out orders-rebuilt.model.json
.\axl.cmd test examples\orders.axl --text
& $env:AXL_PYTHON -m unittest discover -s tests -p test_text.py -v
```

`preview --text` shows each scored input/target pair, line number, byte offset and padding count. The JSON form includes the exact token, target and mask arrays. The native test uses the shipped `examples/orders.model.json`. The last command prints the ABC alignment, the independent PyTorch comparison and the baseline comparison. For all regression tests run `& $env:AXL_PYTHON -m unittest discover -s tests -v`.

### Text contract

| Feature | Behavior |
|---|---|
| `tokenizer utf8_bytes` | IDs 0–255 represent literal UTF-8 bytes. BOS is 256, EOS is 257 and PAD is 258. Decoding the payload bytes recovers the original Unicode text. Invalid UTF-8 is rejected. Spaces, a leading BOM and Unicode normalization forms are preserved. |
| `documents lines` | LF and CRLF delimit documents. A final newline closes the preceding line. An empty line contributes one BOS → EOS transition. A zero-byte file and a document present in both splits each produce a diagnostic. |
| `context Context`, `padding right` | For each document, shift the sequence by one to construct targets, then partition its prediction positions into fixed-width windows. Every byte and EOS is predicted once. A window never crosses a document boundary. A later window starts with the preceding byte and resets the decoder's attention history and position indices. Only the final short window of each document needs padding. |
| `masked_cross_entropy(logits,targets,mask)` | Takes f64 logits shaped `[B,T,V]` and two i64 tensors shaped `[B,T]`. Returns mean negative log probability over active targets. Mask values must be 0 or 1. Padded positions contribute zero loss and zero logit gradient. An entirely masked batch is an error. |
| `masked_accuracy(logits,targets,mask)` | Counts correct top-one predictions across active positions. Epoch reports include the numerator and denominator. Right padding and causal attention keep future padding out of every scored prefix. |
| Checkpoint and resume | `build --max-steps 1 --checkpoint pause.json` pauses after one minibatch. Add `--resume pause.json` to a later build to continue with the stored optimizer state and shuffle position. The checkpoint binds both corpus splits and the initializer configuration. |

Context counts bytes and boundary tokens. A window can end partway through a multibyte character. The human preview displays those bytes in hexadecimal. For a context of four, the documents `ABC` and `X` give this batch. Only the six active targets contribute to the loss.

| Document | Inputs | Next-token targets | Mask |
|---|---|---|---|
| ABC | BOS, A, B, C | A, B, C, EOS | 1, 1, 1, 1 |
| X | BOS, X, PAD, PAD | X, EOS, PAD, PAD | 1, 1, 0, 0 |

### Work-order experiment

The corpus contains 64 distinct synthetic orders such as `PACK PIN/1/EAST -> EAST`. Each combines one of four parts, four quantities and four destinations. Sixteen combinations are held out. The model has two decoder blocks, two heads per block, width 24, feed-forward width 48 and context 32. It trained on the other 48 documents for 120 epochs and 720 SGD updates with batch size 8, learning rate 0.025, momentum 0.85 and seed 19.

| Held-out measure | Train-only byte bigram | AXL two-block decoder |
|---|---:|---:|
| Mean next-token loss (nats) | 0.910967 | 0.178406 |
| Top-one predictions, all active bytes and EOS | 256/416 (61.54%) | 372/416 (89.42%) |
| Entire destination plus EOS correct after the arrow | 0/16 | 16/16 |

The baseline conditions on the preceding byte, counts training transitions only, adds 0.01 to each of 259 counts and resolves ties by lowest ID. Both models see the same split and vocabulary. Destination scoring uses the known preceding text at each position (teacher forcing). The remaining 44 decoder errors occur before the destination suffix, where fields such as the part and quantity can vary.

On the six-target ABC/X batch, the tests compare all logits with an independently written PyTorch decoder. Separate unpadded PyTorch forwards supply the gold loss, all 19 parameter gradients and one SGD update. Maximum observed absolute differences were 2.23e-16 for logits, 8.33e-17 for gradients and 5.56e-17 for updated weights (bounds rounded upward). Fresh-process resume reproduces the next checkpoint and model byte for byte.

Text training covers small, in-memory corpora on CPU f64 with Python 3.12.14 and PyTorch 2.7.1+cpu. Subword tokenizers, streamed corpora, Qwen loading, LoRA, GPU execution, GGUF and distributed training remain outside the implemented subset.

## Milestone 6B — two-block next-token prediction

`examples/key_value.axl` uses one AXL decoder block definition twice with separate parameters, token and position embeddings, and a projection onto the full ten-token vocabulary. The source contains the model, query-position readout, next-token selection, loss, training recipe, and four acceptance cases. The trained model is included as `examples/kv.model.json`.

Run from the extracted project folder in PowerShell:

```powershell
$env:AXL_PYTHON = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
.\axl.cmd build examples\key_value.axl --model-out examples\kv.model.json
.\axl.cmd test examples\key_value.axl --text
.\axl.cmd predict examples\key_value.axl --entry next_token --model examples\kv.model.json --inputs examples\kv.queries.json
.\axl.cmd inspect examples\key_value.axl --entry loss --trainable 'p.*' --text
& $env:AXL_PYTHON -m unittest discover -s tests -p test_key_value.py -v
```

The third command returns `[3,2,7]` (gold, blue, violet). Use `--entry answer` to see all ten logits per row. To try a query, save this as `my-query.json` and change the prediction command to `--inputs my-query.json`:

```json
{"tokens":[[0,2,1,3,1],[0,2,1,3,0]],"positions":[4,4]}
```

Both rows bind A to blue and B to gold. Query B predicts gold (3). Switching only the query to A predicts blue (2). Positions are zero-based. Keys A and B are 0 and 1, colors blue, gold, red, green, orange and violet are 2 through 7, and 8 and 9 are neutral tokens.

### Task and held-out split

Each logical prompt contains two distinct key–color bindings in either order, an optional neutral token, and the queried key. The supervised next token is the bound color. Fixed-size training rows contain neutral placeholders after the query. The loss reads only the ten logits at that row's query position, using a separate integer next-token label. The target color occurs earlier as a legitimate binding. The answer is never appended after the query as a training input. Unpadded prefixes also work in prediction.

The split was fixed before optimization. Of the fifteen unordered pairs of different colors, (2,3), (4,5) and (6,7) are reserved for validation in both orders at both query positions. Each split balances queried key, answer color, binding order and query position. A query-swap pair changes only the requested key. Both predictions must be correct to count.

| Acceptance check | Observed on Windows CPU f64 |
|---|---|
| Held-out row accuracy, minimum 95% | **192/192** correct. Final validation cross-entropy 0.0000941488. |
| Query-swap accuracy, minimum 90% | **96/96** complete pairs correct. |
| Independent block parameters | Both blocks receive nonzero gradients and change all eight parameter tensors on the first minibatch. Largest absolute changes were 0.0193387 in the first block and 0.0158590 in the second. |
| Causality | Replacing suffix tokens preserves prefix logits at both query positions. Removing every token after the query on all 192 validation rows preserves the ten logits within 1e-12 absolute and relative tolerances. |
| Fresh-process resume | A second process restored step 1. Its next 32 row IDs, pre-update loss (2.5736013) and post-update loss (2.1470042) matched uninterrupted execution. The step-2 checkpoint and exported model were byte-identical. |

The run used 768 training rows, 75 epochs, 1,800 SGD updates, batch size 32, learning rate 0.035, momentum 0.85 and shuffle seed 19. The model has width 24, two heads per block, a feed-forward width of 48 and 9,960 trainable f64 values. This is supervision at one designated next-token position on synthetic prompts. Natural-text tokenization, sequence-wide language-model training and pretrained adaptation remain outside this milestone.

Two typed operations support the example. `gather_time(x,positions)` selects one time position per batch row from a [B,T,F] tensor. Positions are i64 [B] with values from 0 through T−1. Gradients flow to the selected positions. `argmax_class(logits)` returns the highest-scoring class ID for each row of [B,C] f64 logits, with the lowest ID winning exact ties. Both operations also run through the independent reference interpreter.

## Parameter groups, named axes and local tensor inspection

The decoder now uses a checked product for its feed-forward width, refers to its concrete feature axis directly, and tests causality by replacing one token. All examples in this section run from the extracted project root.

```powershell
$env:AXL_PYTHON = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
.\axl.cmd inspect examples\decoder.axl --entry loss --trainable 'p.*' --exclude p.q --text
.\axl.cmd train examples\decoder.axl --entry loss --inputs examples\decoder.json --trainable 'p.*' --exclude p.q --lr 0.001
.\axl.cmd inspect examples\decoder.axl --entry DecoderBlock.forward --inputs examples\decoder.json --local context.attention --head 1 --text
.\axl.cmd test examples\decoder.axl --text
& $env:AXL_PYTHON -m unittest discover -s tests -p test_language_updates.py -v
```

**Parameter groups.** In an AXL training declaration, write `trainable [p.*]` and optionally `exclude [p.q]`. A trailing `.*` selects every numeric parameter leaf below the specified record in declaration order. For a nested model, `p.hidden.*` selects only that subtree. The same selectors work in `train`, `fit` and `inspect`. Source recipes are checked during compilation. Inspection lists the expanded trainable and frozen parameter paths, including for each declared recipe. Unknown paths, overlapping inclusions, overlapping exclusions, exclusions outside the selection and an empty final selection produce diagnostics. A checkpoint records the expanded paths, so an equivalent explicit CLI selection can resume a grouped run.

**Named dimensions.** Declare a concrete dimension as a literal or a product of earlier constants and literals. For example:

```axl
dim Heads = 2
dim HeadWidth = 6
dim Width = Heads * HeadWidth
```

If Width already has an independent declaration, write `require Width = Heads * HeadWidth` to check the relationship. Named-axis operations such as `rms_norm(x,scale,axis=Width,eps=1e-5)` and `cumsum(x,axis=Width)` resolve a unique axis by name even when other axes have the same size. Inspection JSON provides axis names alongside numeric types. A declared two-factor relationship lets `split_heads(x,Heads)` and `merge_heads(x)` recover unambiguous head-width and merged-width names. To declare the split width locally, use `split_heads(x,Heads,HeadWidth)`. Products here use compile-time constants. Ordinary literal sizes still work in existing programs.

**Nested locals.** `--local context.attention` follows the call to `context` from the selected entry and reads its local `attention` during normal execution. Use `--head 0` or `--head 1` to inspect a single head, or omit it for the full tensor. When the same function is called twice, qualify the local with the binding of the desired call result, such as `first.attention` or `second.attention`. An ambiguous call name raises `E-LOCAL`.

**Slice edits in tests.** `rerun(x[0,2]=[...])` replaces one token vector, while `rerun(tokens[0,2]=7)` replaces one integer token ID. Use nonnegative leading indices and half-open ranges, for example `x[0,1:3]` or `x[:,2,0]`. Omitted trailing axes select their full extent. Each rerun starts with the original arguments and accepts one edit per data argument. AXL checks replacement dtype and exact shape, checks bounds on concrete dimensions, and repeats the checks after binding symbolic dimensions. A failed prefix assertion reports the patched and original rows.

## Milestone 6A — an AXL decoder block

`examples/decoder.axl` defines a pre-normalized causal decoder block. Its input is a batch of continuous token representations. Width is 12, the default head count is 2 (6 features per head), and the ReLU feed-forward layer expands to 24 features. All six projection matrices, both learned normalization scales, both residual additions and the loss are visible in AXL. The fixture initializes the block deterministically. The squared-output loss exercises every parameter in a single reproducible optimizer step. Milestone 6B covers vocabulary prediction and dataset training.

From the extracted project root in PowerShell:

```powershell
$env:AXL_PYTHON = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
.\axl.cmd check examples\decoder.axl
.\axl.cmd test examples\decoder.axl --text
.\axl.cmd inspect examples\decoder.axl --entry weights --text
.\axl.cmd inspect examples\decoder.axl --entry attention --inputs examples\decoder.json --head 0 --text
.\axl.cmd inspect examples\decoder.axl --entry attention --inputs examples\decoder.json --head 1 --text
.\axl.cmd train examples\decoder.axl --entry loss --inputs examples\decoder.json --trainable 'p.*' --lr 0.001 --steps 1
& $env:AXL_PYTHON -m unittest discover -s tests -p test_decoder.py -v
```

Change `dim Heads = 2` to `dim Heads = 1` to run the same block with 12 features per head. Setting it to 5 produces a source-located `E-HEADS` at check time. The three-token inspection fixture lets you read the entire causal map for either head. The selected matrix is [batch, query position, key position].

| Feature | Implemented behavior |
|---|---|
| `split_heads(x,Heads)` | [B,T,W] → [B,H,T,D], where D=W/H. Requires positive compile-time W and H with exact division. Each head gets a contiguous group of input features. Batch and sequence length can be symbolic or zero. |
| `merge_heads(x)` | [B,H,T,D] → [B,T,H×D]. Restores feature order. |
| `causal_weights` and `batch_matmul` | Support both existing rank-three and per-head rank-four f64 operands. Batch and head dimensions must match. Attention scales by the square root of the per-head width. Future weights are exactly zero. |
| `rms_norm(x,scale,axis=Width,eps=1e-5)` | Multiplies by the learned scale after dividing by the square root of mean squared input plus epsilon along the selected axis. Accepts a unique named axis, a matching vector and a positive finite epsilon literal. |
| Initialization and inspection | `{"init":"ones"}` initializes scale parameters to their declared shape. Static inspection of `weights` shows the head count and derived head width. Runtime `inspect --head N` exports the complete axis-1 slice of a rank-four result. |

**Acceptance tests.** With copied Milestone 5 weights and one head, the new path reproduces the legacy attention matrices and projected logits. For one and two heads, a separate PyTorch calculation uses its native RMS normalization and scaled-dot-product attention. It compares every output, the loss, the input gradient, all eight parameter gradients and the full SGD update at absolute and relative tolerances of 1e-12. The tests also exercise future-token interventions, both per-head masks, incorrect splits, empty sequences and a non-trailing normalization axis. The AXL-native tests independently check one derivative in each parameter tensor.

Python still implements backend operators and the independent comparison against PyTorch. Ordinary block authoring, fixture execution, differentiation and the SGD step use AXL commands. This release covers CPU f64 and materialized attention matrices. Padding masks, KV caching, grouped-query attention, pretrained adapters and GPU execution remain outside this profile.

## Milestone 5 — order-sensitive causal attention

The model in `examples/order_recall.axl` learns to answer FIRST or LAST. Each example has four context tokens followed by the query. Two context tokens are different colors (IDs 0–3), the other two are distractors (IDs 4–7). Query 8 asks for the first color and 9 asks for the last. The AXL source declares the model, loss, metrics, optimizer recipe and five behavioral or derivative tests.

Run from the extracted project root in PowerShell. The Windows command launcher works with the existing AXL environment.

```powershell
$env:AXL_PYTHON = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
.\axl.cmd build examples\order_recall.axl --model-out examples\order_recall.model.json
.\axl.cmd test examples\order_recall.axl --text
.\axl.cmd predict examples\order_recall.axl --entry query_attention --inputs examples\order.queries.json --model examples\order_recall.model.json
& $env:AXL_PYTHON -m unittest discover -s tests -p test_order.py -v
```

The ZIP also includes the trained model, so the test and prediction commands can run immediately. Use `--entry classify` with the same prediction command to see the four logits. The last command independently compares the model against PyTorch and retrains both controls.

| Model trained from the seeded initialization | Held-out queries | Swapped pairs with both answers correct |
|---|---:|---:|
| Single-head attention with learned absolute positions | 1,152 / 1,152 | 576 / 576 |
| Same attention with position embeddings removed | 576 / 1,152 | 0 / 576 |
| Token embeddings, cumulative sum along time, linear readout | 576 / 1,152 | 0 / 576 |

All three runs used 600 CPU updates, 50 epochs, batch size 96, learning rate 0.15, SGD momentum 0.8 and shuffle seed 19. The full model reached validation cross-entropy 0.0000567321. The predeclared thresholds were 95% of rows and 90% of complete pairs. Each split has 1,152 unique rows and balances query, color order and color positions. Training uses distractor IDs whose sum is even. Validation uses odd sums, so even the unordered distractor combinations are held out. A validation pair keeps both distractors, their slots and the query fixed and swaps only the colors. This measures generalization to new distractor combinations in the same five-token task.

For the held-out context `[0,4,1,5]`, the trained model predicted color 0 for FIRST and color 1 for LAST. Its final query assigned these weights to the five input positions:

| Query | Color 0 | Distractor 4 | Color 1 | Distractor 5 | Query itself |
|---|---:|---:|---:|---:|---:|
| FIRST | 0.89231 | 0.01917 | 0.08472 | 0.00057 | 0.00323 |
| LAST | 0.00977 | 0.01472 | 0.76505 | 0.19226 | 0.01820 |

The three new typed operations are available to other AXL programs. The example explicitly forms the query, key and value projections in its source. A program can return an entire attention matrix or an individual row through the ordinary prediction interface.

| AXL operation | CPU f64 behavior |
|---|---|
| `add_positions(x,table)` | Adds the first T learned position vectors of a [capacity,H] table to each [T,H] sequence in a [B,T,H] batch. Exceeding capacity raises `E-POSITION`. |
| `causal_weights(q,k)` | Takes matching [B,T,H] queries and keys with positive H and computes [B,T,T] weights. Scales dot products by 1/√H. Each row includes its own position and earlier keys, normalizes across those keys, and assigns exactly zero to every future key. |
| `batch_matmul(a,b)` | Multiplies [B,M,K] by [B,K,N] to obtain [B,M,N]. Requires matching batch and contracted dimensions. |

The model uses hidden width 12 and five learned positions. Attention allocates weights proportional to batch size times sequence length squared. Multi-head attention, padding masks, text tokenization, pretrained weight loading and GPU execution are outside this implementation.

**Verification.** The native tests change suffix tokens at every non-final position, check a hand-calculated triangular attention matrix, and verify a gradient coordinate in each of the six parameter tensors against the independent reference interpreter. The Python suite uses PyTorch's separate scaled-dot-product attention implementation to compare every logit, the loss, every parameter gradient and one SGD update at absolute and relative tolerances of 1e-12. It also checks exact future-weight zeros in the trained model and confirms that deliberately removing the causal mask makes the prefix test fail. The complete command results are in `TEST_RESULTS.json`.

## Native comparisons, explicit pairs and named axes

The recall tests now express the 95% threshold as `assert result >= 0.95`. The native runner prints **32/32 rows correct** and **16/16 pairs correct**. The shipped validation split puts the first member of every pair before the second members, so neighboring rows belong to different pairs.

```axl
test future_token_invariance for Recall.forward {
    model "recall.model.json"
    given tokens = [[0,4,5,8],[2,6,7,8]]
    let changed = rerun(tokens=[[0,6,4,1],[2,4,5,3]])
    assert changed ~= result through 0 atol 1e-12
}
```

`result` is the baseline invocation. Each `rerun` calls the same entry with the same bound model and replaces the named data arguments with typed, shape-preserving literals. Unmentioned inputs are reused. `through t` compares every output up to and including position `t` on a [batch,time,features] tensor. For direct baseline/rerun comparisons, a mismatch reports the earliest differing time, row, component, both input rows and both output vectors. The regression suite deliberately injects a scan that reads future tokens and checks that position 0 fails.

A split can define a `pair_ids` object keyed by stable row ID. Every row must appear once in that map and every integer group must contain exactly two distinct rows. An entry can request these IDs as `pair_ids: Tensor[B;i64]` and pass them to `paired_accuracy(logits,labels,pair_ids)`. Metrics report their integer correct and total counts. This grouping works for shuffled rows and for partial scores. The original two-argument operator continues to score adjacent rows for existing programs.

Write `cumsum(vectors, axis=T)` to scan along dimension `T`. The compiler resolves a unique symbolic dimension of the f64 operand. Inspection shows the name and zero-based axis index. A [B,T,F] layout selects axis 1 and a [T,B,F] layout selects axis 0. Missing or repeated names produce a source-located `E-AXIS`.

```powershell
$env:AXL_PYTHON = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
.\axl.cmd test examples\recall.axl --text
.\axl.cmd inspect examples\recall.axl --entry Recall.forward --text
& $env:AXL_PYTHON -m unittest discover -s tests -p test_audit.py -v
```

## Milestone 4B — train a causal token-recall model

The complete model, loss, accuracy metric, training recipe and five acceptance tests are in `examples/recall.axl`. Run these PowerShell commands from the extracted project root using the existing CPU environment:

```powershell
$env:AXL_PYTHON = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
.\axl.cmd build examples\recall.axl --model-out examples\recall.model.json
.\axl.cmd test examples\recall.axl --text
& $env:AXL_PYTHON -m unittest discover -s tests -p test_sequence.py -v
```

The first command trains from two seeded parameter matrices. The second loads the resulting artifact. The third runs the separate PyTorch comparisons, data-split checks, context ablation and fresh-process checkpoint test. Full release evidence is in `TEST_RESULTS.json`.

### Task and observed results

Each row has four integer tokens: a color (0–3), two distractors (4–7), and a fixed query (8). The target is the color. Training and validation each contain 32 balanced rows. Even after ignoring distractor order, the validation combinations are absent from training. The two rows in each named validation pair share their distractors and query and have different colors. The model's forward function receives only tokens and parameters. Labels enter the loss and scorer.

Read IDs 0–8 as BLUE, GOLD, RED, GREEN, dot, dash, star, ring and QUERY, respectively. For example, the validation rows `[0,4,5,8]` and `[1,4,5,8]` differ only in the first token. The predicted classes are BLUE and GOLD.

The 9-by-8 embedding feeds a cumulative sum along time, then an 8-by-4 projection produces four logits at every position. The classifier reads the last position. Training uses 128 CPU SGD updates over 32 epochs, batch size 8, learning rate 0.18 and momentum 0.5. The build report gives per-epoch training and validation losses and scores.

| Acceptance check | Result |
|---|---|
| Held-out recall with a predeclared 95% minimum | 32/32 correct. Validation loss reached 0.007246055. Both members were correct in all 16 changed-prefix pairs. |
| Context ablation | Replacing `cumsum(vectors, axis=T)` with `vectors` and retraining with the same recipe gives 25% accuracy. Each final query then sees the same input. |
| Causality | Edited future tokens preserve earlier logits. Native tests check three positions with two input rows. Python integration tests check every non-final position for sequence lengths 2, 4 and 6. |
| Derivatives and parameter update | Native tests check all 72 embedding and 32 projection derivatives and a hand-computed repeated-ID gradient. A separate direct PyTorch implementation uses one-hot encoding, triangular matrix multiplication and a log-sum-exp loss to compare logits, loss, both full gradients and one SGD update at 1e-12 absolute and relative tolerances. |
| Resume | Pausing after update 5 and resuming in a fresh process produces the same update-6 minibatch, losses and byte-identical checkpoint as six uninterrupted updates. |

### Language additions

| Form | Type and behavior |
|---|---|
| `Tensor[B,T; i64]`, `Tensor[B; i64]` | Integer token and label tensors. Binding requires signed 64-bit JSON integers. IDs must be in range at lookup or scoring time. The compiler rejects `grad` of an integer leaf. Parameters and floating computations use CPU f64. |
| `embedding(ids, table)` | `[B,T]` IDs and `[V,D]` weights produce `[B,T,D]`. Repeated IDs accumulate contributions to the same row during backward. |
| `cumsum_time(x)` | Inclusive prefix sum on axis 1 of `[batch,time,features]`. Each position sees only itself and earlier positions. |
| `x @ head`, `time_at(x,-1)` | A rank-3 sequence multiplied by a shared rank-2 head projects each position. Selecting a literal time index returns a batch matrix. Negative positions count from the end. Selecting from an empty time axis is an error. |
| `cross_entropy(logits,labels)` | Stable mean negative log likelihood on nonempty `[B,C]` f64 logits and `[B]` integer labels. Returns scalar f64. |
| `accuracy`, `paired_accuracy` | Argmax with the first class winning ties. A pair is correct when both members are correct. The recall example uses explicit pair IDs. |
| `metric score` and `split "file.json"` | A training recipe can name a scalar metric with the loss function's argument signature. A native test can consume the inputs of a local dataset split. |

This experiment demonstrates recall when one color is present in the prefix. The cumulative sum discards the order of earlier tokens at the final position. Text tokenization, learned positional attention, padding masks, general rank-3 layout operators and pretrained-model adaptation are outside this milestone.

## Native gradient checks, inferred returns and inferred reshape extents

From the extracted project directory, run the trained XOR audit with your existing environment:

```powershell
$env:AXL_PYTHON = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
.\axl.cmd test examples\xor.axl --case trained_gradients --text
.\axl.cmd test examples\layout.axl --case pullback --text
.\axl.cmd inspect examples\layout.axl --entry batch_rows --inputs examples\layout.json --text
```

| Feature | AXL contract |
|---|---|
| `verify grad(p.hidden.w[1,3])` | Inside a test of a scalar or rank-zero entry, verify one zero-based coordinate. For a scalar or rank-zero leaf, use `verify grad(x)`. The check compares the reference tangent, the PyTorch reverse derivative and a central difference on the same inputs and weights. |
| `verify each grad(p.hidden.w)` | Check all coordinates of a numeric leaf in row-major order. The XOR test covers 16 hidden weights, 8 hidden biases, 8 output weights and 1 output bias. Each statement reports its count and maximum errors. A failure identifies the selected coordinate and, for an intermediate mismatch, the operation, intermediate index and source location. |
| Optional return annotation | Omit `-> Type` on a function or model forward method to infer its result from the return expression. Explicit annotations remain checked contracts. Both forms have identical compiled identities when the types agree. `inspect` prints the resolved type. |
| `reshape(x,[B,-1])` | Use a dimension bound in the current function's arguments, including nested parameter records. Up to one axis can be inferred. Known products simplify during compilation. Remaining divisions are checked with concrete inputs. A zero dividend divided by a positive extent gives zero. A zero divisor, multiple inferred axes or indivisible count produces a source-located error. |

Exhaustive gradient checks scale with the number of coordinates selected. For a large leaf, use individual coordinates or the existing directional CLI check. Native checks use the verifier defaults documented below. A zero-size selection fails explicitly. JSON output includes the three derivative values for a single-coordinate check and summary errors for a whole leaf.

## Milestone 4A — verify an AXL execution

`axl verify` compares every numeric instruction result, including nested model calls, on the supplied inputs. Its second interpreter uses Python binary64 arithmetic, row-major storage and explicit loops. The two paths share the parser, checked IR and concrete input values. The reference arithmetic and forward-mode differentiation use neither PyTorch nor NumPy. PyTorch supplies eager execution and reverse-mode autograd. The verifier checks concrete executions. Parser correctness, optimizer state transitions and universal equivalence are outside its scope.

From the extracted project directory, these PowerShell commands use the existing environment. The CMD launcher also works when PowerShell script execution is restricted.

```powershell
$env:AXL_PYTHON = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
.\axl.cmd verify examples\xor.axl --entry XorNet.forward --inputs examples\xor-forward.json --model examples\xor-step400.model.json --text
.\axl.cmd verify examples\xor.axl --entry loss --inputs examples\xor-smooth.json --model examples\xor-step400.model.json --direction examples\xor-direction.json --text
.\axl.cmd verify examples\layout.axl --entry layout --inputs examples\layout.json --text
.\axl.cmd verify examples\layout.axl --entry loss --inputs examples\layout.json --direction examples\layout-direction.json --text
.\axl.cmd test examples\layout.axl --text
& $env:AXL_PYTHON -m unittest discover -s tests -v
```

| Feature | Behavior and evidence |
|---|---|
| Forward verification | Finite f64 scalar and rank-0/1/2 add, multiply, matmul, bias addition, ReLU, total sum, MSE, scalar extraction, reshape and transpose. Bound arguments include frozen leaves and saved weights. Output shape is reported separately so empty dimensions survive JSON rendering. |
| Layout | `reshape(x,[2,3])` preserves row-major element order and count. Extents can be literals, module dimension constants or bound input dimensions, with one optional inferred extent. `transpose(x,[1,0])` explicitly permutes axes. An empty list denotes a rank-zero shape or permutation. |
| Directional derivatives | With `--direction`, a scalar or rank-zero entry must pass three numerical checks: intermediate forward agreement, reference tangent versus projected eager gradient, and central difference versus reference tangent. The direction JSON maps numeric argument or parameter paths to equal-shaped values. Omitted leaves have zero direction. Unit vectors select individual gradient components. |
| Comparison policy | Absolute error bound `atol + rtol * abs(reference)`. Defaults 1e-10 and 1e-9. Central differences use the reference at both perturbed inputs, with `--h 1e-5 --fd-atol 1e-7 --fd-rtol 1e-5`. A zero ReLU input or a sampled activation sign change yields `E-NONSMOOTH`; choose a smooth fixture. |
| Diagnostics | A numeric mismatch exits nonzero and emits JSON with the operation, definition, slot, source line/column, logical index, expected and actual values, comparison type and tolerances. A failed reverse projection triggers intermediate gradient checks to locate the first observed disagreement in that direction. Successful JSON includes source, entry and input identities and, where applicable, direction and model digests. |
| Evidence | The saved 400-step XOR classifies all four truth-table rows. On a separate smooth two-row fixture the loss is 0.43226023086112386. All 33 parameter components are checked individually. The rectangular output is `[[1,4,2],[5,3,6]]`. Weighted loss is 86 with full input gradient `[[1,3,5],[2,4,6]]`. The tests inject a wrong row ordering and a broken backward operation into eager execution. |

### Authoring cost

The AXL layout expression and the equivalent PyTorch expression each take 15 tokens with OpenAI's `o200k_base` encoding. The complete AXL function takes 32 tokens with its return inferred and 42 with the result written explicitly. The Python function assumes its caller supplies a compatible tensor. AXL checks the argument type and exposes the result shape and dtype. Counts preserve the shown whitespace and exclude the final newline.

| Snippet | AXL characters | Python characters | AXL o200k tokens | Python o200k tokens |
|---|---:|---:|---:|---:|
| Return expression alone | 35 | 31 | 15 | 15 |
| Full function, inferred AXL return | 81 | 57 | 32 | 21 |
| Full function, explicit AXL return | 101 | 57 | 42 | 21 |

```python
def layout(x):
    return x.transpose(0, 1).reshape(2, 3)
```

Model functions, weighted losses, expected-gradient assertions and coordinate verification live in AXL. JSON supplies saved weights, external datasets and optional custom directions. New primitives require backend Python, including an independent formula for verification. General loops are outside this profile.

## Inspect, preview, commit and undo an AXL edit

The checked CPU program has two views. The human view is the original AXL text with its local names, comments and formatting. `inspect --canonical` exposes the typed instructions used for execution as a deterministic graph. Each call links to the identity of the called definition. A model's identity includes its forward computation, reachable callees, parameter types and the module namespace. Instruction operands use numbered slots. Renaming a local, changing whitespace or adding a test preserves the computation's identity. Changing a reachable operation, literal, parameter shape or executable assertion changes it.

The inspector returns the current workspace revision and editable handles. The supported operations replace a dimension literal (`dim:Hidden`), replace a checked return expression (`return:Dense.forward`), or append one checked test declaration (`tests:+`). Pass replacement text via `--value` or `--value-file`. A handle is scoped to its source and base revision. The compiler validates the whole candidate and checks that the replacement occupies exactly the selected syntactic range.

The release includes the trained 8-unit XOR artifact. From the project folder, run this walkthrough in PowerShell. Choose a fresh working directory so you can keep the resulting history:

```powershell
$env:AXL_PYTHON = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
$demo = Join-Path $env:TEMP ("axl-edit-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $demo | Out-Null
Copy-Item examples\xor.axl,examples\xor-forward.json,examples\xor-step400.model.json -Destination $demo
$src = Join-Path $demo 'xor.axl'
$base = (.\axl.cmd inspect $src | ConvertFrom-Json).revision
$test = 'test trained for XorNet.forward { model "xor-step400.model.json" inputs "xor-forward.json" assert result ~= [[0],[1],[1],[0]] atol 0.01 }'
$patch = Join-Path $demo 'new-test.txt'
[IO.File]::WriteAllText($patch, $test)
$added = .\axl.cmd edit $src --base $base --target tests:+ --value-file $patch --commit | ConvertFrom-Json
.\axl.cmd test $src --case trained --text
$editArgs = @('edit',$src,'--base',$added.revision,'--target','dim:Hidden','--value','12','--reason','Evaluate a wider hidden layer')
$preview = .\axl.cmd @editArgs | ConvertFrom-Json
$preview.diff
$preview.impact.changed_models.XorNet.parameters | ConvertTo-Json
$committed = .\axl.cmd @editArgs --expect $preview.after --commit | ConvertFrom-Json
.\axl.cmd test $src --case trained --text
.\axl.cmd undo $src --base $committed.revision --text
.\axl.cmd test $src --case trained --text
.\axl.cmd history $src
```

The middle test intentionally fails with `E-MODEL`. Undo restores the prior source bytes and model identity and creates a new audit revision. The final test uses the original weights again. Use `--dry-run` on undo to preview it. Optional `--request-id` replays the receipt for an identical committed request and detects reuse with different content. `--expect` pins the exact previewed candidate bytes.

| Identity or artifact | Compatibility and evidence |
|---|---|
| Canonical CPU definition | Versioned JSON plus SHA-256, domain separated by profile and kind. Preserves operator order, f64 literal semantics, normalized symbolic dimensions, public argument names and types, and dependency identities. This is the local CPU profile. Portable BLAKE3/CBOR CT and Token Stream interchange remain future work. |
| Audit revision | Preserves exact source bytes, parentage, edit target and reason. The receipt includes a unified AXL diff, before/after digests, affected functions, model shapes and native test impact. Static previews do not run tests. Native test reports carry case and entry identities alongside actual source, data, model and environment evidence. |
| Inference model | New `axl-model-2` files record the original source digest for provenance and the checked model/entry identities for reuse. Compatible tests, formatting and local-name changes can reuse saved weights. An altered inference entry or reachable model forward requires different evidence even if every tensor shape agrees. |
| Older saved weights | `axl-model-1` remains readable against the original source. To enable semantic reuse without retraining, run `axl upgrade-model original.axl --model old.json --out upgraded.json` while the exact original source is available. The conversion copies tensor values into a new file. |
| Resume checkpoints | Both training checkpoint formats retain the stricter original whole-source and run-configuration checks. Inference compatibility does not authorize resuming a different training run. |

History lives beside each edited file under `.axl-history`. Keep that directory with the source to retain undo and audit history. For AXL writers, a per-file OS lock serializes checked revision updates. The journal records the candidate before atomic source replacement. On interruption, the next command recognizes which side of the replacement committed. A stale writer cannot publish even if an undo has restored identical source bytes. External editors do not participate in the lock. Finish external saves before committing through AXL, and inspect again after manual edits. History and source are local files under the user's control.

## Write model checks directly in AXL

Place a named test after its subject in the same module. A case binds its baseline inputs and executes the subject. Optional reruns share that model binding. `result` names its return value. `grad(path)` asks for the derivative of that return value with respect to one input or parameter leaf. Multiple derivatives share one autograd call. For example, this case exercises the actual AXL bias operator with distinct upstream gradients:

```axl
test bias_sum for weighted_sum {
    given x = [[0, 0], [0, 0]]
    given bias = [1, 2]
    given upstream = [[1, 2], [3, 4]]
    assert result == 16
    assert grad(bias) == [4, 6], "Sum both rows for each bias component."
    assert grad(x) == [[1, 2], [3, 4]]
}
```

Run these from the project root using the Windows launcher described below:

```powershell
.\axl.cmd test examples\job_tests.axl --text
.\axl.cmd test examples\job_tests.axl --case bias_sum
```

The first command runs three cases and five assertions, including a tolerance check on the included trained model. The second emits JSON for one case. To reproduce the saved weights:

```powershell
.\axl.cmd build examples\job_tests.axl --model-out examples\job-tests.model.json
.\axl.cmd test examples\job_tests.axl --case learned_minutes --text
```

| Construct | Contract |
|---|---|
| `given arg = literal` | Supply finite numeric values, rectangular vectors/matrices, or parameter records with named fields. Alternatively, `inputs "file.json"` reads one existing AXL input fixture relative to the source file. |
| `model "file.json"` | Optionally load a saved inference model before binding the data inputs. Model, entry and environment checks match `predict`. Newly saved models support test-only edits without retraining. |
| `assert a == b` | Exact elementwise numeric equality. Tensor shapes must match. Empty tensors of the same shape compare equal. Scalar and rank-zero tensor types remain distinct. |
| `assert a ~= b atol A rtol R` | Every element must satisfy `abs(a-b) <= A + R*abs(b)`. Specify at least one tolerance. Each omitted tolerance is zero. Tolerances are finite, nonnegative literals. |
| `grad(p.w)` | Test-only reverse derivative of a scalar or rank-zero entry with respect to the specified numeric leaf. Unused leaves have zero derivative. Tests create fresh tensors and perform zero optimizer updates. |
| `let` and assertions | Test bodies can name intermediate expressions with immutable lets. Function and forward bodies also accept numeric assertions before their return, with the same comparison rules. A failed function assertion stops that evaluation and reports its original location. |

`check` validates all case declarations and inline input types without PyTorch. Actual external fixtures and model compatibility are checked at execution. `inspect` lists native cases. `test` returns a versioned JSON report on stdout and exit code 1 when a case fails. A source or CLI error emits a diagnostic on stderr. A test-body value mismatch records the first failing row-major index, expected and actual values, mismatch count, tolerance, original expression, optional intent message and source location. Remaining assertions and cases continue when their inputs can still be evaluated. Reports identify the source, bound input fixture, runtime, and any loaded model by digest or version. This CPU f64 profile covers numeric checks and first derivatives. Property generators and arbitrary boolean predicates remain future work.

## Author a training run in AXL

`examples/jobs.axl` declares the model, loss and training settings together. Its `training jobs` declaration selects the dataset manifest, trainable parameter leaves, learning rate, momentum, batch size, epoch count and shuffle seed. The manifest holds initial parameter values and points to the training and validation splits. Data paths in a recipe resolve relative to the AXL file. Output paths resolve relative to the working directory.

From the project folder on Windows, use the existing environment. For a project-local .venv the launcher discovers Python automatically. For the separate environment used on the development PC, set it once in PowerShell:

```powershell
$env:AXL_PYTHON = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
.\axl.cmd inspect examples\jobs.axl --text
.\axl.cmd build examples\jobs.axl --model-out jobs.model.json
.\axl.cmd inspect examples\jobs.axl --entry JobTime.forward --model jobs.model.json --inputs examples\jobs.new.json --text
.\axl.cmd predict examples\jobs.axl --entry JobTime.forward --model jobs.model.json --inputs examples\jobs.new.json
```

Static inspection reads only the source and reports declared shapes, parameter paths, local names, operations and source lines. Supplying an entry and inputs executes that definition once without gradients and adds concrete shapes, counts, ranges and up to four sample values per tensor in JSON. `--text` renders a compact human-readable view. Inspection is scoped to one call frame during execution. The saved model and inputs are checked by the same binder as prediction.

`build` executes the existing CPU dataset trainer. It accepts `--checkpoint`, `--resume` and `--max-steps`. It writes the inference model to `<recipe>.model.json` by default. Select `--recipe NAME` when a module declares multiple runs. Each declaration follows its loss function. Required fields are `dataset`, `loss`, `trainable`, `lr`, `batch_size` and `epochs`. Defaults are zero momentum, seed zero and shuffling enabled. Dataset paths use double-quoted JSON strings. The static checker validates the declaration and parameter paths. The run checks actual input files and dimensions. The original lower-level CLI remains available.

These are local authoring extensions. The inspector supplies source locations, function-local slots and revision-scoped edit handles. The supported edit operations and compatibility profiles are described above. Arbitrary graph rewrites and interactive breakpoints remain future work.

An installable AXL 0.2 finite-f64 CPU training prototype. The compiler extends the Appendix A recursive-descent grammar and precedence parser; it emits typed instructions for multiple functions, model parameter records and method calls. The eager backend uses PyTorch tensors, PyTorch reverse-mode autograd, and a plain SGD update. `check` and the independent reference tests require only Python 3.12. Read `TEST_RESULTS.json` for the evidence from this build.

## Windows setup

### Direct commands when PowerShell requires signed scripts

In the extracted folder containing `pyproject.toml`, create a project-local Python 3.12 environment. These commands invoke executables directly. If you have the Windows Python launcher:

```powershell
py -3.12 -m venv .venv
```

Alternatively, use the full path to a working 64-bit Python 3.12 executable in place of `py -3.12`. In this project's original Codex workspace the following environment was available:

```powershell
$python = "$env:USERPROFILE\Documents\Codex\2026-11-18\new-chat\work\axl-env\Scripts\python.exe"
& $python -m venv .venv
```

Once environment creation succeeds, run these commands in order. The first check works before downloading any dependencies. Proceed to training and tests after pip completes successfully.

```powershell
& .\.venv\Scripts\python.exe -m axl check examples\linear.axl
& .\.venv\Scripts\python.exe -m pip install 'torch==2.7.1+cpu' --index-url https://download.pytorch.org/whl/cpu
& .\.venv\Scripts\python.exe -m axl train examples\linear.axl --entry loss --inputs examples\linear.json --trainable p.w --lr 0.25 --checkpoint linear-step1.json
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Python finds the local `axl` package when run from this directory. To install the package for use from other directories, run `& .\.venv\Scripts\python.exe -m pip install .` after installing PyTorch.

### PowerShell script entry point

Extract the ZIP. Open PowerShell in the folder containing `setup.ps1`. Install the environment once:

```powershell
.\setup.ps1
```

The installer looks for 64-bit Python 3.12 using the Python launcher, the Codex runtime associated with Node, and standard Windows installation paths. If your `python` command opens the Microsoft Store, use an existing Python executable explicitly or install Python and open a fresh terminal:

```powershell
winget install --id Python.Python.3.12 -e
.\setup.ps1
```

For an existing interpreter use `.\setup.ps1 -PythonExe 'C:\path\to\python.exe'`. For offline setup add `-Wheelhouse C:\path\to\wheels` with the CPython 3.12 Windows x64 CPU torch wheel, all its dependency wheels, and setuptools/wheel build dependencies. Setup uses a project-local .venv. It downloads software dependencies on the online path; none of the examples or tests download weights or datasets.

**Tested environment.** Windows x64, CPython 3.12.14, PyTorch 2.7.1+cpu, with NumPy absent. Packaging used pip 25.0.1, setuptools 84.2.1 and wheel 0.48.0. The backend creates CPU tensors directly from JSON. On errors the CLI writes one JSON diagnostic to stderr.

## Execute the fixtures

Run from the extracted project root. Paths are relative to your current working directory. The setup installs the package; after installation `python -m axl` or the venv's `axl.exe` also works outside this directory. The launcher accepts an existing prepared interpreter through `$env:AXL_PYTHON`.

```powershell
.\axl.ps1 check examples\vector.axl --entry step --inputs examples\vector.json
.\axl.ps1 run examples\vector.axl --entry step --inputs examples\vector.json
.\axl.ps1 train examples\vector.axl --entry loss --inputs examples\vector.json --trainable w --observe-grad x --lr 0.25 --steps 1

.\axl.ps1 check examples\linear.axl
.\axl.ps1 run examples\linear.axl --entry Linear.forward --inputs examples\linear-forward.json
.\axl.ps1 train examples\linear.axl --entry loss --inputs examples\linear.json --trainable p.w --lr 0.25 --checkpoint linear-step1.json
.\axl.ps1 train examples\linear.axl --entry loss --inputs examples\linear.json --trainable p.w --lr 0.25 --resume linear-step1.json
.\axl.ps1 train examples\linear.axl --entry loss --inputs examples\linear.json --trainable p.w --lr 0.25 --steps 2
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The last two training commands must agree on the second step and final weights. JSON input uses nested arrays and numbers; a tensor with an otherwise ambiguous empty shape can be written as `{"shape":[0,2],"data":[]}`. A record argument such as `p` contains a JSON object keyed by field. `--trainable` and `--observe-grad` take space-separated leaf names; observed-only leaves have their gradients reported and stay frozen. `--steps` counts additional steps from the loaded checkpoint. Both examples declare the loss in AXL. Try changing `return p + x` to `return p * x` in a copy and running `step` again.

## Train the two-layer XOR model

In the updated project folder, use the interpreter from your existing environment. If you extracted this release beside the old one, set `$py` to the absolute path to that environment's Python executable. The demo runs the local source from the new folder.

```powershell
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m axl check examples\xor.axl --entry loss --inputs examples\xor.json
& $py examples\xor_demo.py
& $py -m unittest discover -s tests -v
```

`examples/xor.axl` defines the reusable Dense layer, its two instances, ReLU and the MSE objective. The JSON fixture supplies the four observations, two independent initialization seeds, and zero biases. The demo sends 400 full-batch SGD steps at learning rate 0.1 through the public CLI. It passes the resulting weights to a fresh `axl run` process, thresholds the four raw scores at 0.5, and prints scores, labels, and losses. This exercise measures fit to the complete XOR truth table.

To change the architecture, edit `dim Hidden = 8` to `dim Hidden = 12` in the AXL file and repeat the demo. Both weight shapes and both bias shapes are derived from the model declaration. To run training directly and save a checkpoint or inspect the per-step gradients, use:

```powershell
& $py -m axl train examples\xor.axl --entry loss --inputs examples\xor.json --trainable p.hidden.w p.hidden.b p.output.w p.output.b --lr 0.1 --steps 400 --checkpoint xor-step400.json > xor-training.json
```

### Supported authoring extensions

| Surface | Behavior |
|---|---|
| `dim Hidden = 8` | Module-level nonnegative integer extent, available to later declarations. |
| `Dense[2, Hidden].params` | Bind the dimensions of an earlier model in declaration order. Nested parameter records own independent tensor leaves. CLI paths such as `p.hidden.w` select individual leaves. |
| `add_bias(matrix, bias)` | Accepts exactly `[B,O]` and `[O]`, producing `[B,O]`. Backward sums the incoming gradient across the batch for each bias component. Ordinary `+` retains its equal-type rule. |
| `relu(tensor)` | Elementwise maximum with zero, with derivative zero at zero on the eager backend. Preserves the tensor shape. |
| Initialized parameter fixtures | On a concrete tensor field, `{"init":"zeros"}` fills zeros. On a nonempty concrete matrix, `{"init":"xavier_uniform","seed":42}` draws CPU f64 values uniformly within ±sqrt(6/(inputs+outputs)) with a private PyTorch generator. Reproduction is scoped to the pinned backend. Literal tensor inputs and checkpoints remain supported. |

The dimension constants, parameter specialization syntax, and initializer descriptors above are backend extensions to the v0.2 prototype. They use PyTorch's seeded CPU generator. Portable AXL random streams, tied parameter storage, and arbitrary broadcasting remain outside this release.

## Train on a dataset, resume, and predict

Run these commands from the release folder with the same Python executable used for setup. The example uses the existing Linear AXL model and synthetic packaging-job durations. Its two inputs are the number of lots (fractional lots allowed) and the number of changeovers. The fixture generates minutes as twice the first input plus three times the second. Training starts from zero weights. Eleven job IDs are used for training and three different jobs for validation. Two additional jobs have features only.

```powershell
$py = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
$fitArgs = @('fit','examples/linear.axl','--dataset','examples/jobs.dataset.json','--entry','loss','--trainable','p.w','--lr','0.065','--momentum','0.6','--batch-size','4','--epochs','25','--seed','19')
$pause = & $py -m axl @fitArgs --max-steps 2 --checkpoint jobs.ckpt.json | ConvertFrom-Json
$pause.next
$finished = & $py -m axl @fitArgs --resume jobs.ckpt.json --checkpoint jobs.ckpt.json --model-out jobs.model.json | ConvertFrom-Json
$finished.metrics[-1]
& $py -m axl predict examples/linear.axl --entry Linear.forward --model jobs.model.json --inputs examples/jobs.new.json
& $py -m unittest discover -s tests -v
```

To try inference immediately, use the included `examples/jobs-trained.model.json` as the model path. The same source and pinned runtime are required. A fresh input file contains only the data arguments for the selected function. For this forward entry the shape is `{"x":[[1.75,1],[0.75,2]]}`.

| Part | Dataset contract in this release |
|---|---|
| Manifest | `axl-dataset-1` identifies two local JSON split paths relative to the manifest, and initial values for each model record. `jobs.dataset.json` is an editable example. |
| Splits | Each file has `ids` and an `inputs` object. Column names bind to the chosen AXL loss arguments. All columns share one symbolic leading batch axis. IDs must be unique within and across splits. The caller is responsible for distinct real observations behind those IDs. |
| Training | `fit` accepts the loss entry, named trainable leaves, batch size, total target epochs, LR, seed, and optional momentum in [0,1). Each epoch visits every training row exactly once, including the short last batch. Use `--no-shuffle` for file order. |
| Metrics | Step records contain row IDs and loss before and after the update. At each completed epoch, the host evaluates the AXL loss once on each complete split with the current weights and gradients disabled. Training and validation records appear separately. |
| Resume | `--max-steps` counts additional updates in this invocation. With `--checkpoint`, every completed batch atomically commits all parameter values, SGD velocity buffers, absolute step and next cursor. The shuffle RNG is reconstructed from the run seed, zero-based epoch, pinned CPU randperm implementation and row offset. A resume rejects changes to source, manifest, either split, LR, optimizer, batch size, parameter selection, shuffle policy or runtime. Epoch target may be extended. Each result reports metrics generated in that invocation. |
| Model reuse | `--model-out` saves the full parameter tree including frozen leaves. `predict` binds those parameters to the named entry and validates new input shapes. A model can travel with its AXL source and compatible runtime independently of the training data. The checkpoint and inference model have distinct versioned JSON formats and integrity digests. |

The dataset implementation holds both splits in CPU memory and evaluates each split in a single forward call. Use one writer per artifact path. Supported model arguments are named parameter records and rank-1 or rank-2 numeric columns. Streaming loaders, learned preprocessing, stochastic model layers, Adam, test-set access control and GPU execution remain outside this release.

## Acceptance oracles

| Fixture | Forward | Derivatives | First SGD update with learning rate 0.25 |
|---|---|---|---|
| §12.1 | [4,10], sum 14 | dx=[4,5], dw=[1,2] | w=[2.75,3.5], x=[1,2], loss=12.75 |
| §8.5 | [[1],[2]], mean-square loss 2.5 | dw=[[1],[2]] | w=[[0.75],[1.5]], loss=1.40625 |

`tests/test_oracle.py` executes the compiled fixture instructions with independent, standard-library numerical rules and central finite differences. It is a test oracle. Production `run` and `train` require real PyTorch and return a JSON dependency diagnostic if it is unavailable. `tests/test_backend.py` launches separate command-line processes and checks eager outputs, gradients, changed source, frozen state, invalid shapes, and resumed versus uninterrupted training. Missing PyTorch makes this suite fail explicitly.

## Feature matrix

| Feature | Implemented scope | Shipped evidence |
|---|---|---|
| Fine-tuning saved weights | Fresh optimizer and sampler, selected/frozen leaves, parent identity and compatible text contracts | Base logit parity, head/full/replay comparisons on two held-out tasks, fresh-process resume and parent overwrite protection |
| Text authoring | Named evaluations with failure traces, model-native initializers and fingerprinted text specifications | Legacy initializer parity, rebuilt weights, deployment without a training recipe, schema mismatch rejection |
| Autoregressive text generation | AXL generation policies and exact-text assertions, greedy or seeded top-k sampling, bounded full-prefix inference | Same learned parameters as 7A, 16 held-out completions, independent PyTorch step comparisons and fresh-process sampling replay |
| Local-text language modeling | Deterministic UTF-8 byte vocabulary, line documents, AXL context and padding declarations, shifted targets, masked token loss and accuracy | Human and JSON previews, work-order split and trained model, ABC/X alignment, CPU PyTorch parity and fresh-process resume |
| Order-sensitive sequence models | Learned absolute positions, single-head causal attention, rank-3 batched matmul and attention inspection | FIRST/LAST split, retrained controls, independent full-gradient and SGD parity, future-token interventions |
| Human Projection to typed IR | Module header, preceding function calls, immutable lets, literals, named or literal extents, source diagnostics; no eval of user code | Front-end tests, installed CLI and launcher checks |
| §8.5 model | Named dimensions, params record, forward method, named fields, nominal parameter record at call sites | Both fixtures compile; independent execution oracle |
| Numeric types | CPU finite f64 scalars and rank-0 through rank-4 tensors, with i64 rank-1/2 inputs for sequence operators | Static rejection, input binding, independent reference, PyTorch comparisons |
| Typed operators | Same-type add/mul, rank-2 matmul, sum_all to rank zero, explicit tensor_to_scalar preserving the AD graph, mse to rank zero | Registry checks, independent numerical tests and eager suite |
| Two-layer authoring | Reusable specialized Dense records, explicit bias addition, ReLU, seeded CPU initialization | Independent nn.Linear forward and gradient parity, fixed bias derivative, repeatability and source-only width change, 4/4 XOR at both widths |
| Dataset training and reuse | Local typed splits, shuffled minibatches, SGD with optional momentum, held-out evaluation, checkpoint, and inference model | Fresh-process next update and final model parity, distinct held-out inputs, frozen nested parameters, and split isolation |
| Differentiation and update | Scalar/rank-zero loss, eager reverse-mode derivatives, plain SGD on the selected leaves, report-only derivatives on frozen inputs | Eager tests verify both fixture gradients, losses and frozen values |
| Resume | Atomic JSON checkpoint of selected leaves, shapes, absolute step and pinned source, original batch, entry, trainable set, LR and runtime versions | Fresh-process test compares step 2 gradients, losses and final values with uninterrupted training and checks rejection of changed source |
| Distribution | Installable Python package, Windows setup, PowerShell launcher, stdout JSON and stderr diagnostics | Package build/install and launcher check |
| Outside the current CPU profile | General implicit broadcasting, unrestricted rank and dtype support, general parameter sharing, loops, CT/TS interchange, user-callable forward-mode AD, portable random streams, GPU execution, full Qwen compatibility, GGUF and distributed execution | Implemented extensions include local AXL imports, CPU LoRA, and AdamW in training recipes |

## Operator and checkpoint details

The compiler unifies symbolic dimensions across function arguments, rejects mismatched returns, checks each instruction through its typed operator entry, and permits calls to previously declared functions. Model dimensions used in an external loss declaration are bound under the model's dimension names. Static shape checks reject unproved equality between independent symbols. Runtime binding checks concrete extents across every input and parameter field. `sum_all` of an empty tensor is zero; `mse` over zero elements is an error. Extraction changes the AXL type while retaining the rank-zero torch value so gradients remain connected.

The original `train` command uses a fixed batch and plain SGD. Its original fixture checkpoint format restores the trainable values and step and reconstructs frozen inputs from the identical fixture. The dataset `fit` command uses the richer resume format above. Both checkpoint writers require an existing destination directory and publish completed files by atomic replacement.
