# Can the inventory model learn a definition?

After 24 updates on four definition questions, both sampler seeds reproduced all four answers after reload, including the end-of-sequence token. Neither seed answered either of the two development paraphrases correctly at any tested checkpoint.

The four questions and the byte-for-byte answer come from the previous inventory experiment. The model, native initialization, AdamW settings, batch size of two, assistant-token loss and greedy generation policy match the inventory qualification run. The recipe cycles the four examples for up to 402 epochs to reach 804 updates. One epoch presents every question once. AXL runs on CPU with Python 3.12.14, PyTorch 2.7.1+cpu and float64 weights.

| Training set and optimizer updates | Seed 17, four familiar prompts | Seed 29, four familiar prompts | Two development prompts, each seed |
|---|---:|---:|---:|
| Definitions only, 6 | 4/4 | 3/4 | 0/2 |
| Definitions only, 24 | 4/4 | 4/4 | 0/2 |
| Definitions only, 64 | 4/4 | 4/4 | 0/2 |
| Definitions only, 256 | 4/4 | 4/4 | 0/2 |
| Definitions only, 804 | 4/4 | 4/4 | 0/2 |
| Previous mixed inventory corpus, 804 | 0/4 | 0/4 | 0/2 |
| Previous mixed inventory corpus, 3,216 | 0/4 | 0/4 | 0/2 |

We checked 64, 256 and 804 updates first, then added 6 and 24 to measure early learning. At six definition-only updates, each question had appeared three times. The historical sampler receipts show exactly three visits to each of these four questions at 804 mixed updates as well. The outcomes differ even at equal exposure to the exact questions. The mixed run also changed the variety, spacing and number of other examples between visits. This comparison cannot attribute the difference to one of those factors.

## Where generation first goes wrong

For each saved model, the trace uses the actual AXL training window and loss mask to locate the 26 answer bytes and the end-of-sequence target. It records the model's next-token choice at every scored position in the padded window with the correct text supplied. It also recomputes each prediction on just the correct prefix, then generates the whole answer freely using AXL's normal greedy decoder. Positions below start at one and include the leading space in the expected wire-format answer.

| Question and model | First wrong token | Expected | Seed 17 chose | Seed 29 chose |
|---|---:|---|---|---|
| “What does SKU mean?”, mixed at 804 | 2 | `a` | `k` | `u` |
| “SKU meaning?”, definitions only at 64 | 2 | `a` | `s` | `s` |

The full-window and prefix-only computations chose the same token at all 2,268 scored positions across 14 models. Their largest absolute logit difference was 2.28e-13 or less. On every failed answer, free generation went wrong at the same first position as the correct-prefix prediction. In this experiment the first error was already present in the model's next-token scores. Supplying the correct prefix did not fix it.

The [raw traces](evidence) contain model and source digests, expected and predicted token IDs, expected-token ranks and complete continuations. The mixed-model digests and familiar-prompt generations were checked against the [previous receipts](../qualification/evidence). All evaluations here used training or development questions.

## Reproduce

From the repository root, use the project's CPU PyTorch environment. This run trains seed 17 through 24 updates, reloads the model and traces the six questions. Replace the recipe and update budget to reproduce another row. The trace command also accepts either saved model from the previous mixed inventory study.

```sh
python -m axl build examples/inventory-spec/definitions/project.axl --recipe seed17 --max-steps 24 --model-out definitions-17.model.json --brief
python -m axl generate examples/inventory-spec/definitions/project.axl --model definitions-17.model.json --prompt "What does SKU mean?" --text
python -m verification.definition_trace definitions-17.model.json > definitions-17-trace.json
```

For the next controlled trial, keep the same four definition prompts and their presentation counts, add a fixed set of stock lookups, and compare interleaving the two tasks with presenting them in blocks. Measure both definition retention and valid stock answers at matched update counts. This will test whether the ordering of the same examples affects what the mixed model retains.

The [matched training-order experiment](../ordering) follows up with both task orders and both ordering seeds.
