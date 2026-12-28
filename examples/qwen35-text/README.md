# Qwen3.5 text decoder

This page records CPU experiments on specific model shapes, weights and baselines. Use the [current language reference](../../AXL_REFERENCE.md) for release-wide claims and the [roadmap](../../AXL_Roadmap.md) for full-size acceptance criteria.

## Feed-forward weight traffic

The experiment lowers the gate, up and down projections of the 32 feed-forward layers during single-token cached decoding. The source model, initial prompt, attention, recurrence and final vocabulary scores use the CPU FP32 backend. The ordinary arm uses its usual AXL execution path. An output-major FP32 control uses the same specialized schedule as the compact arms. All runs use the local pinned PyTorch 2.7.1 CPU build and one thread.

BF16 stores 16-bit weights and casts the projection input to BF16 and the output back to FP32. Weight-only INT8 uses symmetric signed 8-bit weights, a float scale per output channel and the pinned PyTorch `_weight_int8pack_mm` operator on FP32 inputs. The dynamic arm uses the x86 quantized linear kernel with offline per-channel signed weight packing and a runtime activation range per projection (`reduce_range=True`). The byte counts represent the weight payload including recorded scales, zero points and explicit padding. Actual memory-controller traffic, native packing overhead and process peak RAM were not measured. The benchmark retains the original FP32 weights for prompt prefill and correctness checks.

### Cached generation

The table gives milliseconds per later token on a batch of one. Setup is excluded. Each timed trial processes the prompt followed by 63 single-token steps. All five configurations rotate through ten trials. The recorded Transformers 5.3.0 eager FP32 timing came from a previous run on this host. The tiny checkpoint matches exactly. The wide model uses the same dimensions and a different seeded initialization from that older reference.

| Model | Prompt IDs | Ordinary AXL | Output-major FP32 | BF16 | Weight-only INT8 | Dynamic INT8 | Recorded Transformers FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tiny | 8 | 13.01 | 12.84 | 13.54 | 13.43 | 16.92 | 12.33 |
| Tiny | 64 | 12.44 | 12.98 | 13.64 | 13.44 | 16.41 | 12.90 |
| Wide | 8 | 14.89 | 15.02 | 18.35 | 18.55 | 18.50 | 16.19 |
| Wide | 64 | 14.83 | 14.96 | 17.35 | 17.75 | 18.05 | 16.37 |

### One block at Qwen3.5-4B dimensions

All arms use the same synthetic weights and activation for one 2,560 → 9,216 → 2,560 gated block. The probe constructs one encoded arm at a time and processes source rows in small batches. Ten trials per arm alternate execution order and exclude packing. The relative L2 error is the length of the output difference divided by the length of the FP32 output.

| Format | Weight payload (MiB) | Median ms/token | Relative output error |
|---|---:|---:|---:|
| FP32 ordinary | 270.00 | 18.60 | 0.000% |
| FP32 output-major | 270.00 | 18.25 | 0.000% |
| BF16 | 135.00 | 15.02 | 0.512% |
| Weight-only INT8 | 67.58 | 51.98 | 1.514% |
| Dynamic INT8 | 67.82 | 6.82 | 5.459% |

### Accuracy and forecast

After FP32 prefill, matched-prefix tests feed varying token IDs to each implementation and compare logits at the same 63 positions. Free greedy generation is evaluated separately. These local fixtures test numerical behavior and do not measure general model quality.

| Format | Wide top-1 matches / 63 | Wide free matches / 64 | Wide max logit error | Tiny matches to stored Transformers / 57 |
|---|---:|---:|---:|---:|
| FP32 ordinary | 63 | 64 | 0 | 57 |
| FP32 output-major | 63 | 64 | 1.2219e-06 | 57 |
| BF16 | 61 | 64 | 0.0106862 | 57 |
| Weight-only INT8 | 62 | 64 | 0.0282767 | 57 |
| Dynamic INT8 | 58 | 64 | 0.0797947 | 57 |

At width 128, 512 and 1,024, dynamic INT8 took 0.079, 0.175, 0.601 ms respectively, compared with 0.016, 0.210, 2.128 ms in FP32. The crossover depends on shapes, hardware and kernels.

If the target Transformers run uses FP32, its feed-forward layers behave like the measured FP32 block, and AXL matches its other costs, a 25% or 50% baseline feed-forward latency share gives 1.19× or 1.46× projected decode throughput with dynamic INT8. Using the measured BF16 block as a proxy for a BF16 Transformers baseline gives 1.16× or 1.38×. The latter scenario also assumes the FP32 remainder of AXL costs the same as the corresponding Transformers remainder. Actual full-model latency shares and quantized Transformers performance are unmeasured. The checkpoint configuration lists BF16. Neither projection establishes an AXL language advantage over an equally quantized deployment.

The raw JSON includes encoding time, all trial medians, logical payloads, a CPU allocator trace for one warmed 512 × 1,536 projection and each precision comparison. The trace only covers allocations visible to PyTorch's profiler.

```powershell
$py = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
& $py benchmarks\weight_traffic.py --profile tiny
& $py benchmarks\weight_traffic.py --profile wide
& $py benchmarks\weight_traffic.py --profile operator
& $py benchmarks\weight_traffic.py --profile sweep
& $py benchmarks\weight_traffic.py --profile trace
& $py -m unittest -v tests.test_weight_formats
```

## Feed-forward projection experiment

The benchmark recognizes the typed graph for `(silu(x @ gate) * (x @ up)) @ down` by its operations and operand links. Field and function names are arbitrary. It keeps prompt processing, tracing, training and the public decoder on the ordinary execution path. After the prompt validates the immutable fixture weights, the packed arm joins gate and up across their output columns once per call site. Each new token computes both sets of outputs together. Each slice retains its original AXL source location for finite checks.

Each 32-layer model uses batch one, one CPU thread, FP32, 64 greedy output IDs and six timed runs per arm in all six execution orders. The middle arm uses the same specialized schedule with separate matrices to isolate the benefit of packing. The steady-token measurement covers the final 62 outputs. The total includes prefill and the first decode step that pays for packing. Session construction and output comparisons are outside timed intervals.

| Profile | Prompt IDs | Ordinary ms/token | Scheduled separate ms/token | Packed ms/token | Pack once (ms) | Ordinary / packed total (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Tiny | 8 | 12.58 | 12.48 | 12.75 | 0.15 | 815.0 / 824.5 |
| Tiny | 64 | 12.60 | 12.80 | 13.00 | 0.17 | 828.2 / 866.8 |
| Wide | 8 | 14.90 | 15.14 | 15.16 | 2.50 | 970.5 / 985.8 |
| Wide | 64 | 15.38 | 14.96 | 15.39 | 2.59 | 1023.1 / 1027.4 |

The operation trace counted 265 backend matrix multiplications per ordinary decode step and 233 with packing. The earlier count of 249 covered AXL matmul operators and excluded products inside the attention handlers. The 32 extra weight buffers occupied 96 KiB on the tiny fixture and 12 MiB on the wide fixture. Applying the same per-request FP32 duplication to the 4B text graph would require 180 MiB per layer, or 5.625 GiB for 32 layers. An importer could store only a prepacked representation with views, which would have different memory and setup costs.

The isolated single-token probe used the official 2,560 input features and 9,216 outputs per projection. With input-major storage, the separate/packed medians were 12.44/12.13 ms. An earlier run gave 11.63/12.20 ms. Output-major storage gave 11.33/11.09 ms. Each arm reads the same 180 MiB of weights. The probe reuses one backing buffer and refills it outside the measured interval. It measures a single projection pair and excludes model loading and all other layers.

The logits, greedy IDs and final live cache states are compared against ordinary execution. The focused tests inject overflows into each projection separately, check the source locations, and verify the fallback for a changed graph. The production decoder keeps separate weights. The trials support a neutral full-model CPU forecast for packing. Pretrained and accelerator timing remain open.

```powershell
$py = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
& $py benchmarks\gate_projections.py --profile tiny
& $py benchmarks\gate_projections.py --profile wide
& $py benchmarks\gate_projections.py --profile operator
& $py benchmarks\gate_projections.py --profile operator --layout output-major
& $py -m unittest -v tests.test_gate_projections
```

## Checked decoding in 0.33

During incremental inference, small tensor results share a minimum/maximum reduction. NaN propagates to the extrema, and the two extrema expose either infinity. Each batch contains at most 64 source sites and 8,192 elements. Large tensors get their own scan. On failure the checker inspects the retained tensors in order, so an overflow followed by a finite sigmoid still points to the original overflow. The request cache is invalidated on error. Tracing, training and full-prefix execution keep their existing immediate checks.

Single-token convolution computes only the newest window and preserves its original channel stride for downstream kernels. For short FP32 windows up to four taps and 256 channels it uses wider products and rounds after each tap. The FP32 normalization specialization applies to widths through 128. The one-token delta update preserves the serial reduction order and avoids stacking a one-element sequence. Layers reuse identical rotary sine/cosine tables within one position span. None of these choices adds an authoring keyword.

Run the following from the extracted project. The three benchmark profiles use only local files and CPU PyTorch.

```powershell
$py = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
& $py benchmarks\decode_costs.py --profile tiny
& $py benchmarks\decode_costs.py --profile wide
& $py benchmarks\decode_costs.py --profile operators
& $py -m unittest -v tests.test_decode_checks tests.test_decode tests.test_decoder tests.test_delta_prefill tests.test_generation_plan tests.test_qwen35_text
```

The 32-layer benchmark rotates the order of six configurations over six warmed trials. Each run times the prompt and 63 later greedy steps. Every configuration is checked against strict execution on every vocabulary score and token choice, as well as on the final attention, convolution and recurrent cache values. Setup, verification and instrumentation are outside the latency samples. The stored Transformers reference supplies a separate 65-position check with eight prompt IDs and 57 one-token pushes.

The tiny fixture shares its checkpoint with the earlier Transformers timing. The wider fixture has 7,357,824 parameters, and its synthetic weights are shared across all AXL arms. The archived wider Transformers timing used a different seeded initialization. The operator profile uses the official dimensions with synthetic activations for one step. Raw trials, profiles and focused test output are in `TEST_RESULTS.json` under `release_033`.

### CPU timing and forecast

| Profile | Input IDs | Strict AXL later ms | Grouped checks only ms | AXL 0.33 later ms | AXL 0.33 first ms | AXL 0.33 total s | Archived Transformers later ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tiny | 8 | 20.51 | 15.22 | 12.99 | 20.4 | 0.838 | 12.33 |
| Tiny | 64 | 20.58 | 15.10 | 12.03 | 32.0 | 0.791 | 12.90 |
| Wide | 8 | 23.99 | 18.27 | 14.84 | 29.1 | 0.966 | 16.19 |
| Wide | 64 | 23.75 | 18.27 | 14.83 | 51.0 | 0.991 | 16.37 |

The 64-ID wide case reduced later-token latency by 37.5%. If a portion of full-size AXL decoding benefits at that same rate and everything else stays fixed, shares of 10%, 25% and 50% imply 3.8%, 9.4% and 18.8% lower overall latency compared with earlier AXL. The share on deployment hardware is unknown. These fixtures do not establish a full-size speed ratio against Transformers.

## Prompt recurrence in 0.32

`gated_delta` now solves a unit lower triangular system for up to 32 ordered writes at a time. Each output includes exactly the writes up to its own position. The runtime carries the final key-by-value state into the next block or decode call. Pairwise decay uses products so a zero decay correctly clears earlier history. Pairwise scratch therefore scales with the square of the block length, bounded at 32, while the input and output arrays scale with the whole prompt. The current fast path selects CPU FP32/FP64, at least eight tokens, disabled gradients and gates in [0, 1]. The serial path serves single-token generation, training and other gate ranges.

From the project root, the existing Python environment can run the following offline:

```powershell
$py = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
& $py -m unittest discover -s tests -p test_delta_prefill.py -v
& $py -m unittest discover -s tests -p test_qwen35_text.py -v
& $py benchmarks\delta_prefill.py
& $py benchmarks\delta_prefill.py --kernel-only
```

The first benchmark uses the tiny checkpoint and the inputs, entry point and generation length in `performance.axl`. It alternates the serial and block paths on identical weights, profiles operations in separate forwards, then times uninstrumented 64-token greedy generation. At eight prompt tokens the paired forward medians were 33.1 ms serial and 30.5 ms blocked. At 64 they were 89.6 ms and 45.7 ms. Five timed trials per arm exclude binding, session construction and token selection in this paired comparison.

| Prompt IDs | AXL first token | Prior Transformers first token | AXL later token | Prior Transformers later token | AXL / prior Transformers 64-output total |
|---:|---:|---:|---:|---:|---:|
| 8 | 30.1 ms | 58.7 ms | 20.0 ms | 12.3 ms | 1.29 / 0.83 s |
| 64 | 49.6 ms | 84.3 ms | 20.4 ms | 12.9 ms | 1.34 / 0.90 s |

These cached framework timings each use batch one and a single CPU thread. The two columns come from different runs on the same host. AXL 0.32 uses the new run and Transformers 5.3.0 uses the recorded 0.31 comparison. A second AXL run checked all 128 generated IDs against the serial implementation. All matched and the maximum logit difference was 8.95e-8 or smaller. The second run measured 44.4 ms to the first token on the 64-ID prompt and 20.3 ms per later token. The stored upstream parity test also matched all 65 token choices and every layer within tolerance on a 65-position input. The raw measurements and environment are in `TEST_RESULTS.json`.

The second benchmark isolates one recurrent operator at the official head dimensions with synthetic projected inputs. It excludes the projections, convolution, feed-forward layers, full attention and vocabulary scoring. For 8, 64 and 256 tokens, serial/block medians were 6.31/1.50, 46.29/7.63 and 177.13/26.87 ms. Six measured trials follow one warm-up per arm. All outputs and the full carried state were checked against the serial recurrence. At 64 tokens a 6.07× improvement in an operator contributing 10%, 25% or 50% of the original prompt latency would imply about 1.09×, 1.26× or 1.72× overall prompt speedup, respectively, with other costs held fixed. The fraction for the pretrained model and accelerator performance have yet to be measured.

In the separate tiny-fixture profile of a 64-ID prompt, the 24 recurrent calls used 11.4 ms out of 46.8 ms. The `isfinite` primitive used 11.8 ms across 1,207 calls. During the first subsequent token, the largest instrumented costs included 699 finite checks (5.6 ms), 105 normalizations (4.4 ms) and 24 convolution calls (3.4 ms) out of 26.1 ms. Profiling includes instrumentation overhead. The unassigned time includes interpreter work, reductions and instrumentation. These proportions apply to the small fixture.

`text.axl` declares a 32-layer causal decoder. Each group of four layers contains three gated delta layers and one full attention layer. All 32 blocks have independent parameters. The language model head uses the embedding matrix. The standard configuration has 4,205,751,296 independent text parameters. The tiny profile has width 16, four query heads, one KV head, 43 token IDs and the same layer schedule. Both profiles use CPU FP32 eager execution for this milestone.

The full profile uses the official config and Safetensors index from revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. The license is included [with the tokenizer](../qwen35-tokenizer/LICENSE). [Pinned model files](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a)

## Reproduce on Windows

Run these commands from the extracted project with the existing CPU environment. The test command uses the tiny weights and stored upstream arrays shipped here.

```powershell
$py = "$env:USERPROFILE\Documents\AXL\AXL_PyTorch_Backend\.venv\Scripts\python.exe"
& $py -m axl check examples\qwen35-text\text.axl --brief
& $py -m unittest discover -s tests -p test_qwen35_text.py -v
```

To try your own unpadded IDs, copy the shared graph and tiny profile to a fresh directory. Batch rows must have equal lengths and every ID must be in the range 0 through 42.

```powershell
$demo = New-Item -Type Directory -Path (Join-Path $env:TEMP ("axl-qwen-" + [guid]::NewGuid()))
Copy-Item examples\qwen35-text\text.axl $demo
Copy-Item examples\qwen35-text\tiny\* $demo
'{"tokens":[[7,8,9]]}' | Set-Content -Encoding ascii "$demo\inputs.json"
& $py -m axl import-weights "$demo\text.axl" --out "$demo\tiny.axlw"
& $py -m axl predict "$demo\text.axl" --entry QwenText.forward --model "$demo\tiny.axlw" --inputs "$demo\inputs.json"
```

## Independent comparison

The reference uses `Qwen3_5ForCausalLM` from Transformers 5.3.0 in evaluation mode with eager attention, an empty initial recurrent state and caching disabled. Its parameters come from the same tiny checkpoint AXL imports. The AXL runtime and offline tests run without Transformers. To replay the upstream side with its optional dependencies:

```powershell
& $py -m pip install ".[qwen-reference]"
$env:HF_HUB_OFFLINE = "1"
& $py tests\qwen35_upstream.py
```

The optional `--generate NEW_DIRECTORY` switch rebuilds the synthetic checkpoint and reference arrays with seed 3504. The fixture includes two unrelated synthetic tensors to exercise namespace selection. The model schedule and dimensions are independent of the token IDs.

| Check | Inputs and acceptance |
|---|---|
| Full-size inventory | Compile all 32 AXL blocks, compare their types in order with the official configuration and match each text tensor name in the index. This check reads metadata only. |
| Forward | Single token, two distinct seven-token rows, and a 65-token sequence crossing the reference implementation's 64-token chunk boundary. Compare all hidden states and all vocabulary logits at every position with absolute tolerance `2e-6` and relative tolerance `1e-5`. |
| Greedy decisions | Exact top-token equality at all 80 positions. |
| Autograd | For the two-row probe, differentiate the sum of squared logits. Compare embedding, first delta projection and first full-attention query projection gradients, accounting for matrix orientation. Absolute tolerance `2e-5`, relative tolerance `1e-5`. |
| Import | `namespace "model.language_model."` selects a dotted prefix. AXL validates the entire index and shard headers and requires an exact mapping within the prefix. Unmapped keys inside it fail. Preflight reports the selected and excluded counts. Export emits only mapped tensors. |

Full-size checkpoint values, full-size shape validation against shard headers, padded or multimodal inputs, pretrained behavior and fine-tuning remain outside this proof. The full-size fixture contains just the configuration and index.

## Cached generation

Using the tiny model and `$demo` folder from the example above, generate 64 IDs:

```powershell
& $py -m axl decode "$demo\text.axl" --entry QwenText.forward --model "$demo\tiny.axlw" --inputs "$demo\inputs.json" --max-new-tokens 64
```

`decode` accepts one nonempty row of token IDs, greedily selects from the vocabulary, and stops at the budget or optional `--eos ID`. Its default is `--cache incremental`. Select `--cache full` for the full-prefix comparison. For text models with a tokenizer declaration, add `cache incremental` inside the existing AXL generation policy or use `generate --cache incremental`. Text generation preserves its existing context, EOS, eligible-token and seeded sampling rules.

AXL checks that every sequence operation has a verified incremental rule. Each request owns its rotary position, convolution history, delta matrices and KV buffers. For grouped attention it stores unique KV heads and groups queries for the matrix products. The buffers double in capacity as needed. Unsupported operations report `E-CACHE-GRAPH`. Prompt scoring during generation projects just the last position for a terminal vocabulary matrix multiplication. Ordinary forward passes, training, and callers requesting all rows retain their original output.

### Framework comparison

Use the optional reference dependencies described above and run from the project root:

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
& $py -m axl benchmark examples\qwen35-text\performance.axl
& $py -m axl benchmark examples\qwen35-text\performance_wide.axl
& $py benchmarks\generation_memory.py
```

Edit the AXL declaration to select the local architecture, profile directory, mapped weight declaration, prompt file, tolerances, number of output tokens and repetitions. The current reference adapter supports Transformers Qwen3.5 text on CPU FP32. The prompt file contains one array of token IDs per prompt. The two implementations use identical local weights, inputs and greedy selection. Each trial checks every vocabulary score against uncached Transformers. A failed AXL comparison replays the offending prefix and checks individual decoder layer outputs. Peak RSS is the combined process lifetime high-water mark. The separate allocation probes run each variant in a fresh process.

The wider comparison uses the same graph with width 128 and 7,357,824 parameters. Its `synthetic_seed 3504` initializes a local Transformers model and routes those very same weights through the AXL importer in a temporary directory. Both profiles use the same prompt IDs. The wider profile exercises a larger vocabulary, hidden width, projections and feed-forward blocks.

### Measured CPU results for 0.31

Windows, Python 3.12.14, PyTorch 2.7.1+cpu, Transformers 5.3.0, one thread, batch one, 98,528 synthetic parameters, 32 layers. Values are medians across three trials after warm-up. The first token includes the prompt forward and greedy selection. Later-token latency averages the following 63 forwards and selections per trial. Setup, tokenization and weight loading are outside the timings. Transformers uses eager CPU attention and `logits_to_keep=1`.

| Prompt tokens | Method | First token (ms) | Later token (ms) | 64-token total (s) |
|---:|---|---:|---:|---:|
| 8 | AXL incremental | 33.6 | 20.4 | 1.32 |
| 8 | Transformers cached | 58.7 | 12.3 | 0.83 |
| 8 | AXL full prefix | 36.8 | 77.4 | 4.91 |
| 8 | Transformers full prefix | 59.5 | 72.1 | 4.60 |
| 64 | AXL incremental | 90.8 | 20.2 | 1.36 |
| 64 | Transformers cached | 84.3 | 12.9 | 0.90 |
| 64 | AXL full prefix | 101.1 | 133.1 | 8.49 |
| 64 | Transformers full prefix | 73.0 | 92.5 | 5.90 |

All four paths matched at 128 greedy decisions. Maximum absolute error for cached AXL against uncached Transformers was 7.83e-8. With the pinned Qwen tokenizer, the architecture file shrank from 2,351 to 1,569 authoring tokens. The top-level model declaration shrank from 900 to 118. The expanded function graph has the same identities as the earlier explicit form.

### Full-size forecast

On the 7,357,824-parameter fixture AXL and Transformers also matched at all 128 greedy decisions. The maximum cached AXL logit error was 1.58e-6. At 8 prompt tokens, cached AXL reached the first token in 69.9 ms and averaged 24.9 ms for subsequent tokens. Transformers measured 87.5 ms and 16.2 ms. At 64 prompt tokens the respective first-token times were 166.0 ms and 111.3 ms, followed by 25.0 ms and 16.4 ms per token. Complete cached and uncached measurements are in `TEST_RESULTS.json`.

At the official dimensions and 4,096 positions, the terminal FP32 vocabulary projection goes from 3.79 GiB to 0.95 MiB during generation. A single sequence's allocated FP32 attention buffers go from 1 GiB to 256 MiB at a capacity of 4,096 positions. Delta-rule and convolution state are additional allocations. These are shape-based forecasts. The pretrained weights alone require approximately 15.7 GiB at FP32. Device, kernels, prompt length, precision and batch size determine achieved throughput. No pretrained 4B or accelerator run is part of this result.



### CPU-only LoRA qualification fixture

The `adapt` recipe in `text.axl` uses five attention matrices, rank 4,
alpha 8 and fixed synthetic token IDs. It is intended only for the copied
`tiny` profile, **not** full-size production adaptation. See
[Qwen LoRA storage and fixture](../../design/Qwen_LoRA_Storage.md) for
reproducible CLI commands. Shape-only `inspect` also reports dense effective
weight storage before any model files are acquired. This is not a VRAM fit
estimate, a lower-precision training implementation, or a GPU qualification.
