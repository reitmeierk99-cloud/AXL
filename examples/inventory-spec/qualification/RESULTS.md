# Inventory assistant qualification results

The registered 804-update trial selected zero checkpoints. Both seeds passed the three single-digit development rows, including zero. The fresh acceptance suite remains unused.

| Development behavior at update 804 | Seed 17 | Seed 29 |
|---|---:|---:|
| Single digit, including zero | 3/3 | 3/3 |
| Two-digit quantity | 1/2 | 2/2 |
| Unfamiliar wording | 0/2 | 0/2 |
| Missing SKU | 0/2 | 0/2 |
| Definition without a tool | 0/2 | 0/2 |
| Total | 4/11 | 5/11 |

The 548 training conversations included 64 missing-item examples and 48 definitions. At update 804, both models called the lookup tool with the correct SKU for the two missing-item development questions. Both generated an incorrect answer after receiving the typed error. On the unfamiliar wording, both failed to produce a valid call.

A separate process reloaded each fixed-budget endpoint and replayed 22 exact training interventions. Both models passed all 14 numeric and rephrased numeric cases, zero of four error cases, and zero of four definition cases. The difficulty at this budget occurs even on familiar examples.

The release rules and reproduction commands are in [README.md](README.md). The [decision receipt](evidence/qualification.json) identifies the evaluated source and model endpoints. The [seed 17 reports](evidence/seed-17) and [seed 29 reports](evidence/seed-29) include every development checkpoint, sampling counts and generated transcripts. The original 32 regression cases run on a selected checkpoint. Neither seed reached that stage.

Both seeds ran on CPU with Python 3.12.14, PyTorch 2.7.1+cpu and float64 weights. The acceptance cases were frozen in [460da48](https://github.com/reitmeierk99-cloud/AXL/commit/460da4837abd75dc3a6aee17c12ac21863ca2c4e). The training source and runner are in [b01046c](https://github.com/reitmeierk99-cloud/AXL/commit/b01046c36d73c3e50cf44e11aecb325ff7bef656).

## Fourfold budget diagnostic

With the corpus, sampler seeds, optimizer and model held fixed, the 3,216-update endpoints scored 6/11 and 5/11 on development. Both passed all five numeric cases. Seed 17 recovered one of two missing-item responses. Both still missed both unfamiliar-wording cases and both definitions.

| Fresh-process replay of training examples | Seed 17 at 804 | Seed 17 at 3,216 | Seed 29 at 804 | Seed 29 at 3,216 |
|---|---:|---:|---:|---:|
| Numeric and rephrased numeric questions | 14/14 | 14/14 | 14/14 | 14/14 |
| Missing item | 0/4 | 3/4 | 0/4 | 0/4 |
| Definition | 0/4 | 0/4 | 0/4 | 0/4 |

The [longer-run transcripts](evidence/extended) show malformed answers even to “What does SKU mean?”, a question in the corpus. For the next experiment, train on a small set of definitions until the model can reproduce a known answer after reload. Compare the model's next-token prediction with the expected text supplied one token at a time, then compare that with free generation. This will identify the first divergence before we change the mix of definitions and tool calls.

The [definition-only follow-up](../definitions/README.md) traces the first incorrect token and compares both seeds with their saved mixed-model endpoints.
