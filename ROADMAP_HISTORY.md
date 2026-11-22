# Historical AXL roadmap and acceptance records

Each section records what was known at that milestone. The [current roadmap](AXL_Roadmap.md) summarizes the remaining gaps.

**Release 0.36.0 · November 22, 2026**

The standard-library f64 backend now executes the unchanged Linear source and resumes a fixed-batch SGD checkpoint. Cross-backend verification compares two updates and independent fresh-process reloads. Numeric and text project starters include editable JSONL field mappings and batch previews. Portability beyond this small operator subset, accelerator execution and bounded-memory raw-text ingestion remain open.

## Training portability in 0.35.0

CPU environment probes, static training-target checks and an isolated update use the same recipe as training. A restricted target profile exercises missing-gradient diagnostics. The CPU acceptance project verifies an update, a frozen leaf, and checkpoint continuation. The next backend milestone is to run the unchanged Linear fixture on an independent implementation and compare the update and fresh-process reload with the CPU reference. The next authoring milestone is project initialization and dataset field mapping.

## Auditable deployment decisions in 0.34.0

Local strict and approximate benchmark contracts compare a named CPU deployment to an immediate-check or grouped-check AXL baseline. The decision records source and checkpoint identity, per-criterion evidence, and a replay command for changed behavior. Component precision is usable in generation and raw-ID decoding. The trained validation fixture measures probabilities and completed answers. Running the same quality contract on a trained Qwen checkpoint and representative held-out text remains open.

## Weight traffic in 0.33.2

The benchmark exercises reduced-precision weights during cached decode. It records the number of bytes in the selected matrices and scales, one-time setup, per-token latency, and error on identical prefixes. The FP32 checkpoint supplies prompt prefill. A deployment implementation would need a model-level compact weight store, an explicit numerical policy and evaluation on a trained checkpoint before choosing a production default.

## Feed-forward gate and up projections in 0.33.1

An opt-in benchmark lowers the two projections into a single matrix multiplication and splits the result at the original AXL sites. It compares the same execution schedule with separate matrices, the ordinary graph, and two storage layouts at the official single-layer dimensions. Use the evidence in `TEST_RESULTS.json` before selecting a packed layout for a deployment backend. CPU generation retains the ordinary graph.

AXL's author writes the architecture, parameter initialization, forward computation, loss, training settings, validation rule and inference target in AXL. Local files supply the observations. The installed backend supplies tensor arithmetic, differentiation and serialization. This is the independence goal for this roadmap. A second runtime can eventually implement the same contracts.

## Checked incremental decoding in 0.33.0

Small CPU results share one finite scan during cached generation. Large results use a direct extremum reduction. Each failure retains its source expression, including when downstream code masks the invalid value. The decode benchmark measures validation, convolution, normalization, recurrence and reuse of rotary factors separately. Next, test lowering the feed-forward gate and up projections that read the same input into one matrix multiplication. Pack their weights once, measure any extra memory, and retain source attribution for each output slice. Judge the change on both model widths using logits, cache state, fault location and later-token latency. Pretrained 4B and accelerator throughput still require target-hardware measurements.

## CPU recurrent prefill in 0.32.0

The Qwen decoder now uses blockwise prompt recurrence with a serial oracle, cross-block state tests, a same-weight prefill comparison and an official-head-width operator probe. The next milestone is reducing repeated finite scans and small operator dispatches during incremental decoding. Measure at the same prompt/output lengths, retain strict source-located diagnostics, and compare cached state, logits and greedy choices before adopting a faster execution plan. A wider end-to-end run and pretrained accelerator measurements remain separate evidence requirements.

## Generation optimization and AI authoring in 0.31.0

Last-position scoring, compact grouped KV, validated per-request execution plans, independent model stacks and local AXL framework benchmark declarations are implemented. The reduced-width comparison and isolated memory probes are recorded in TEST_RESULTS.json. The next performance experiment is a model-width sweep and optimized delta-rule prefill on the intended deployment backend. Full-size pretrained parity and target-device measurements remain open.

## Cached decoding in 0.30.0

The Qwen text graph now executes incrementally on CPU. The reference benchmark times both AXL and Transformers with and without a cache and compares logits and greedy decisions at every step. Record the prompt length, continuation length, device, precision, model size and cache mode alongside future performance forecasts. The next speed investigation is per-token graph overhead and compact storage of grouped attention heads. Full-size parity and timing require real checkpoint values and a sufficiently provisioned host.

## Upstream architecture comparison in 0.29.0

The complete 32-layer text graph compiles with the official 4B profile and maps the 426 text names in its pinned index. The same graph at reduced width passes a live-reference-backed CPU comparison against Transformers 5.3.0. See [the fixture and acceptance checks](qwen35-text-README.md). The next gate is full-size fixed-ID logit parity on actual checkpoint values.

## Real-checkpoint readiness in 0.28.0

Binary Safetensors import now has a preflight estimate, a configurable buffer, and measured fresh-process memory checks at two sizes. AXL directly consumes the binary base for inference and LoRA training. A clean process reproduced the next adapter update. The Qwen3.5-4B tokenizer matched the pinned upstream tokenizer on Unicode, code, added tokens and already-formatted chat boundaries.

The next acceptance run needs a pinned local Qwen weight set, its real configuration, and independent reference logits. Check full layer mapping, output vocabulary width and text-only configuration; preflight the files, then compare a fixed prompt before choosing adaptation settings. Training activation budgets, memory-bounded serialization of trained models, and device offload remain open.

## The workflow you can use today

| Task | Text decoder | Numeric regression |
|---|---|---|
| Define the model | Two causal decoder blocks, attention, embeddings and prediction head in `examples/order_model.axl` | A typed linear model and mean squared error in `examples/jobs_adamw.axl` |
| Supply data and initial values | Two UTF-8 text files, built-in byte tokenization, native seeded parameters | Local JSON observations, native zero initialization |
| Train | `examples/train_dispatch.axl`, momentum SGD, 720 updates | `examples/jobs_adamw.axl`, AdamW, 240 updates |
| Decide whether to release | Every validation continuation must match through EOS | Final held-out mean squared error must be at most 1e-6 |
| Run elsewhere | Copy one bundle to another folder and use `axl infer --prompt` | Copy one bundle and use `axl infer --inputs` |
| Backend requirement | Python 3.12.14 and PyTorch 2.7.1+cpu, CPU f64 | Same pinned runtime |

Both examples take the same workflow path. The validation rule differs because generation quality and regression error measure different things. A model author can change an AXL expression or recipe and rerun the workflow without writing Python. Adding a new tensor primitive still requires backend code. The text fixture checks a narrow routing task with a 32-token context and a 259-ID byte vocabulary. Its result does not measure conversational ability.

## Completed foundations

| Milestone | Delivered capability |
|---|---|
| 1–3 | Trainable layered models, local datasets, resumable training, AXL training declarations, inspection and native assertions. |
| 4A–5 | Numerical and derivative verification, causal sequence operations and order-sensitive training fixtures. |
| 6A–7B | Compose decoder blocks, train a small language model on raw local text, generate completions and score held-out continuations. |
| 8A–9B | Adapt local weights, import supported local state dictionaries, check parity, train LoRA factors, merge and evaluate standalone models. These capabilities have fixture-level coverage. |
| 10A · From-scratch workflows | Bind a generation policy to a preceding build and evaluate the actual output. Preserve the candidate digest and validation evidence. |
| 10B · Conditional release | Gate text releases on a named validation evaluation and numeric releases on a declared loss ceiling. Bundle the source closure and weights. Reload the bundle in a fresh process without the training data or project source. |
| 11A · Optimizer choice | Select SGD, momentum SGD or AdamW in an AXL recipe. Save AdamW moments with the training cursor. Match independent PyTorch AdamW updates and resume across a process boundary. |

## Acceptance results in 0.26.0

| Milestone | Implemented and exercised on CPU |
|---|---|
| **11B · Checkpoint selection** | AXL selects by validation loss or a named metric, minimizes or maximizes, handles ties, and stops on patience. The overfitting fixture selects update 2, stops at update 4, and evaluates the selected weights separately on a final test split. The latest training checkpoint and published weights retain different steps. |
| **11C · Training controls** | An AXL recipe declares warmup, linear decay, global gradient clipping, row-weighted accumulation and evaluation intervals. A scalar calculation checks each applied rate and the final two-parameter update. JSON or binary checkpoints resume with pending gradients, sampler position and optimizer state. |
| **12A · Sharded numeric data** | Sequential independent-row training and batched validation run from bounded local shards. The native packer creates the manifest. Tests cover ID isolation, file budgets, shard boundaries and mid-update resume. Binary f64 training checkpoints retain their content digest and atomic replacement. The included benchmark measures peak Windows working-set growth above a warmed backend. Raw-text streaming and arbitrary nonadditive metrics remain open. |
| **12B · Model authoring** | Checked repeat expressions reuse a block and its weights. The second decoder uses two query heads, one key/value head, SiLU and a tied input/output embedding. Its first update matches independent PyTorch for every parameter, including the embedding's half-rate optimizer group. A nonlinear classifier selects its best epoch by AXL-defined accuracy. |

## Acceptance results in 0.27.0

| Milestone | Verified scope | Remaining gate |
|---|---|---|
| 13A | Local pinned tokenizer and config, Unicode and special-ID goldens, coherent two-shard coverage, 56 tensor hashes preserved across export. | Compare the actual target tokenizer against its upstream implementation, including regex splitting, added-token flags and chat boundaries. |
| 13B | The reduced-width 32-layer Qwen3.5 text graph matched upstream layer outputs, logits, greedy choices and three gradients on CPU. The official dimensions compile and all 426 text tensor names match. | Load the full-size shards, validate their headers and compare actual pretrained logits for fixed token IDs. |
| 14A | Select CPU f64/f32, compare two short real training runs, measure peak process memory, time and numeric drift. CPU fallback must be explicit. | Scalable native weight storage, activation and optimizer budgets, actual target-device kernels, offload/checkpointing policy and measured peak device memory. |
| 14B | AXL trains rank-2 query/value adapters from a mapped synthetic checkpoint, merges them, reloads and reproduces logits. | Obtain a user-supplied pinned local target, establish exact tokenizer and base-logit parity, measure feasibility, then show held-out task improvement and independent retention on real data. |
| 15 | Runtime capabilities manifest, portable asset closure, fresh-process inference and release checks from the extracted package. | Full clean-environment cross-version conformance and independent interchange. |

## Full roadmap acceptance criteria

| Milestone | What an AXL author will be able to do | Acceptance test before declaring it complete |
|---|---|---|
| **13A · Portable tokenizer and weights** | Declare a model's actual tokenizer, special tokens, configuration and sharded weight mappings using local assets. | Match tokenizer IDs and decoded bytes on golden inputs including Unicode and boundary cases. Detect missing, extra, transposed and incorrectly tied tensors. A round trip preserves tensor hashes. |
| **13B · Architecture parity** | Define the selected external model's text architecture in AXL and inspect any missing operators before loading a large checkpoint. | On a small configuration of the same architecture, match per-layer outputs, logits, greedy token decisions and selected gradients with an independent reference under documented tolerances. Count supported layers and parameters. |
| **14A · Hardware and precision** | Select a supported device and precision, estimate peak memory and choose an explicit offload or checkpointing policy. | On the actual target machine, record peak host/device memory, throughput, fallback behavior and numerical deviation from CPU. Repeat a short training run. GPU claims require a successful device run. |
| **14B · Real local checkpoint adaptation** | Supply the actual local checkpoint and tokenizer, perform a short LoRA training run and reproduce its outputs after reload. Qwen 3.5 4B is the intended target. | Verify a pinned checkpoint's configuration, weight coverage and reference logits. Demonstrate a genuine update, held-out improvement, retention on a separate task, and reproducible reload. Run only after memory and device feasibility are measured. |
| **15 · Release conformance and interchange** | Install a versioned runtime, resolve supported AXL modules, inspect capabilities, migrate artifacts and exchange bundles between compatible implementations. Add deployment formats and distributed execution according to demand. | Run the full offline conformance suite in a clean environment. Test previous releases, damaged artifacts and restart behavior. Check exported outputs against native AXL inference before claiming support for a format. |

The next dependency is access to the target checkpoint and independent logits for a fixed tokenized prompt. The binary store and tokenizer checks can run independently of that acquisition.

## Scope and evidence

The two shipped workflows establish the end-to-end authoring goal for the supported CPU subset. The release includes the trained bundles, exact commands in the README, and observations in `TEST_RESULTS.json`. Existing local adaptation workflows remain available. Release checksums support integrity verification. Receipts and training checkpoints serve different purposes: a receipt explains a decision, while a checkpoint also carries optimizer and sampler state.

The milestones above expand which models and datasets fit that authoring path. Full external tokenizer compatibility, the actual Qwen checkpoint, GPU training, quantization/GGUF, distributed training and a Python-free runtime have no new execution evidence in this release. New hardware or model support should enter the supported matrix only after its acceptance run succeeds.
