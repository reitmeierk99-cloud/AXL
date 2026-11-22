# CPU deployment contracts

An AXL author can select a deployment, state the evidence required for acceptance, and replay the first numerical difference from the command line. The local comparisons use the `torch-cpu` backend and ship with offline fixtures. See the [current language reference](AXL_REFERENCE.md) for training and backend scope.

```axl
deployment compact {
    checks grouped
    decode "DecoderBlock.forward" dynamic
}
benchmark routing {
    source "orders.axl" checkpoint "orders.model.json" entry "OrderLM.forward"
    inputs "order_contract_inputs.json"
    heldout "order_contract_heldout.json" text_spec "order_bytes"
    reference axl_grouped candidate compact policy approximate
    tokens 8 repeats 4
    accept { min_top1 0.97 max_mean_kl 0.01 min_task_accuracy 0.95 max_nll_increase 0.02 }
}
```

## Run the examples

From the extracted project root in PowerShell:

```powershell
$py = if ($env:AXL_PYTHON) { $env:AXL_PYTHON } else { ".\.venv\Scripts\python.exe" }
& $py -m axl check examples/order_contract.axl
& $py -m axl benchmark examples/qwen35-text/contracts.axl --case grouped
& $py -m axl benchmark examples/qwen35-text/contracts.axl --case packed
& $py -m axl benchmark examples/qwen35-text/contracts.axl --case int8_fixture
& $py -m axl benchmark examples/order_contract.axl --case routing
& $py -m axl benchmark examples/order_contract.axl --case routing --replay heldout:0
& $py -m axl benchmark examples/qwen35-text/contracts.axl --case grouped --replay diagnostic:0
& $py -m axl generate examples/order_contract.axl --generation compact_route --prompt 'PACK PIN/1/EAST -> '
& $py -m unittest -v tests.test_contracts
```

Verdicts use JSON on stdout. A failed threshold or missing evidence gives exit code 1. Malformed source and requests produce JSON diagnostics on stderr. Replaying a completed numerical comparison returns the observations even when values differ. A replayed execution fault gives exit code 1. Reports include argument arrays so an agent can invoke replay without shell string parsing.

## Deployment scope

Each `decode` rule selects direct matrix multiplications with a fixed right-hand-side weight in the named function. Child functions can have their own rules. A compact plan requires a single-sequence incremental session. The model's declared precision processes prefill, multi-token pushes and untargeted operations. Supported single-token choices are `native`, `bf16`, weight-only `int8`, `dynamic` INT8, and `packed` for a matching gated feed-forward graph. The selected result is returned in the model's native dtype. Encoded weights are constructed lazily per call site and live for that request. The packed form computes both projections together and preserves the original source slots and checks. This release targets the pinned PyTorch CPU kernels.

Use `cache incremental plan compact` in a generation declaration following the deployment, or pass `--plan compact` to `axl decode`. For a plan declared in a different AXL file, also pass `--policy-file FILE`. Model identity and weight compatibility checks still apply. Deployment rules cover inference. Training precision and accelerator lowering are outside this implementation.

## Acceptance and replay

The reference is the same model, weights and existing decode optimizations with either immediate checks (`axl_immediate`) or grouped checks (`axl_grouped`). Existing `transformers_qwen35_text` benchmarks continue to use their original upstream comparison. Local contracts accept a saved checkpoint and entry, or a local import selected by `weights` with an optional dimension `profile`. Paths are relative to the declaring file. Inputs are JSON arrays of nonempty token-ID rows.

Baseline and candidate each receive a warm-up followed by alternating timed trials. Each trial starts with a fresh request. First-token latency includes prefill and greedy selection. Later-token latency includes lazy packing on the first decode and averages the remaining generation steps. Binding, session creation, tracing and quality scoring are outside the timed region. Each threshold must hold on every supplied timing workload.

| Acceptance field | Meaning |
|---|---|
| `min_speedup` | Minimum ratio of reference to candidate median later-token latency |
| `max_later_ms`, `max_prefill_ms`, `max_total_ms` | Maximum candidate median latency for the corresponding interval |
| `max_extra_weight_bytes` | Maximum additional encoded weight payload, including explicit scales and padding. Process memory and kernel workspace are separate costs. |
| `min_top1` | Required fraction of held-out positions with the reference's preferred token |
| `max_mean_kl` | Maximum mean reference-to-candidate KL divergence in nats over the full vocabulary |
| `min_task_accuracy` | Minimum fraction of exact greedy completions, including the tokenizer's EOS |
| `max_nll_increase` | Maximum mean increase in negative log probability of the labeled next token |

**Strict** compares source intermediates, live cache values and greedy choices, using the declared `atol` and `rtol` for tensors. It also injects a NaN at a computed matrix multiplication in fresh sessions and checks the error code and source location against the reference. The diagnostic probe covers one site per run. **Approximate** requires explicit top-1, KL and task thresholds. A local import or missing held-out data yields `needs_evidence`. A quality verdict requires a compatible checkpoint recording a positive training step plus held-out examples using its saved tokenizer contract. The caller supplies dataset provenance. A recorded step alone cannot establish dataset independence or generalization.

Held-out rows take the form `{"prompt":"PACK PIN/1/EAST -> ","completion":"EAST"}`. The shipped routing rows were derived from the existing validation split and checked against the training lines for exact overlap. Quality scoring compares both models' raw vocabulary distributions on identical target histories. Separate greedy continuations measure exact completion within the labeled length. Reports include representative changed choices with both token probabilities and a replay pointer to the row with the largest mean KL.

Use `workload:N` to replay reference greedy inputs, `heldout:N` to replay labeled inputs, and `diagnostic:N` to compare the injected faults. Indices start at zero. Step zero processes the entire prompt. Later steps process one token. The first tolerance violation is identified in execution order with its source location, call path, parameter fields, operator, tensor index and expected/actual values. Cache records distinguish attention keys, attention values, convolution history and recurrent state by their owning operator. Only initialized attention-cache positions participate. Numerical differences within tolerance are accepted. A timing-only failure is reproduced by running the benchmark, since instrumentation changes timings.
