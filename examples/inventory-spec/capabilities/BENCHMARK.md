# Inventory training benchmark

This benchmark compares AXL’s CPU PyTorch backend with a direct eager PyTorch implementation. Both train the same 336-wide decoder with AdamW and a masked cross-entropy objective. The practical question is how much code an author writes to express a training recipe, how long an update takes, and whether the trained models handle the same held-out cases.

## Authoring surface

| Implemented task | AXL | Native Python/PyTorch |
|---|---:|---:|
| Forward computation and masked objective | 12 lines / 749 bytes | 14 lines / 785 bytes |
| Training recipe or optimizer and iteration code | 6 lines / 248 bytes | 33 lines / 1,382 bytes |

Counts use nonblank physical lines, including closing delimiters, with standalone docstrings excluded. Bytes include indentation and one LF per counted line. The AXL regions are the forward method and loss function in [model.axl](../tool-training/model.axl) and the baseline training declaration in [project.axl](project.axl). The Python regions are `objective` and the combination of `make_step` and `train_inventory` in [torch_loop.py](../../../benchmarks/paired_inventory/torch_loop.py).

AXL delegates gradient calculation, finite-state checks, batching and sampling to the runtime. The native loop uses PyTorch autograd and AdamW, and explicitly handles the checks, sampling, partial batches and exposure totals. Both sides use shared initialization, corpus preparation and acceptance scoring for this comparison. Per-group exposure, the study definitions, the four-line AXL paired-experiment declaration, and the comparison harness are outside these two source counts. These measurements describe the implementations in this checkout. They do not measure authoring time or model token usage.

## Reusing validated weights during training

The CPU trainer checks each model weight on first read and immediately after an optimizer update. Later reads can reuse a successful check on the same tensor while its mutation version matches. Intermediate operations and gradients retain their finite-value checks. A replacement tensor or a tensor without a mutation counter receives a fresh check.

The timing harness compares the standard trainer with exhaustive weight checking and direct PyTorch. Each mode receives identical initial weights and batches. After warm-up, six timed runs rotate the execution order. Each measurement covers 16 single-thread CPU f64 updates. Time saved is relative to exhaustive AXL on the same machine.

| Host | Dataset | Exhaustive AXL | Optimized AXL | Direct PyTorch | AXL time saved |
|---|---|---:|---:|---:|---:|
| GitHub Linux | Baseline | 1.117 s | 1.036 s | 0.869 s | 7.2% |
| GitHub Linux | Expanded | 1.138 s | 1.038 s | 0.880 s | 8.8% |
| Local Windows | Baseline | 1.182 s | 1.034 s | 0.809 s | 12.5% |
| Local Windows | Expanded | 1.177 s | 1.066 s | 0.891 s | 9.4% |

The harness requires exact equality between both AXL modes for every recorded loss and each final weight tensor. [Hosted timing log](https://github.com/reitmeierk99-cloud/AXL/actions/runs/45129957432/job/137542944471)

A separate Windows replay ran each recipe for 804 updates from identical starting weights under the optimized and exhaustive checks. Every pre-update and post-update loss, every final weight and both final AdamW moment tensors for every weight matched exactly.

## Runtime before weight-check reuse

The [original timing harness](https://github.com/reitmeierk99-cloud/AXL/blob/db4e839270ee9dcf6c8ab69abbeb2f6c1fd2eeab/benchmarks/paired_inventory/measure.py) ran 16 updates on each of the baseline and expanded datasets. Each pair starts with identical f64 weights and minibatches. Both implementations calculate pre-update and post-update losses. The timing excludes initialization, data preparation, checkpoint serialization and evaluation. Python 3.12.14 and PyTorch 2.7.1+cpu run with one CPU thread. One warm-up precedes five timed repetitions with alternating execution order.

| 16 updates | Scored tokens | AXL median | PyTorch median | Extra AXL time | Maximum absolute loss difference | Maximum absolute final weight difference |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 1,024 | 0.893 s | 0.751 s | 19.0% | 9.69e-15 | 1.48e-13 |
| Expanded | 1,042 | 0.919 s | 0.757 s | 21.4% | 2.66e-15 | 1.72e-13 |

The two preceding runs on hosted CPUs also favored direct PyTorch. Across the three runs the observed overhead ranged from 18.1% to 26.0% across both datasets. The full-budget experiment below measures behavior separately. [Original timing job](https://github.com/reitmeierk99-cloud/AXL/actions/runs/45127133856/job/137533952010) · [Earlier run](https://github.com/reitmeierk99-cloud/AXL/actions/runs/45125488328) · [Second run](https://github.com/reitmeierk99-cloud/AXL/actions/runs/45126924215)

## Behavior after 804 updates

The [full-budget reference](../../../benchmarks/paired_inventory/full_budget.py) trains both native models from the same initial weights on the same prepared rows as AXL. It checks the total number of examples and scored tokens against the AXL study and scores the exported native weights with the same held-out evaluator and greedy decoder. Every arm completed 804 updates. The expanded dataset has an odd number of rows, so it produces occasional one-example minibatches.

| Arm | Training examples consumed | Scored tokens | AXL passed | Native passed | Identical pass/fail verdicts | Identical transcripts | Largest absolute weight difference |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 1,608 | 51,468 | 20/32 | 20/32 | 32/32 | 20/32 | 0.0831 |
| Expanded | 1,604 | 52,213 | 24/32 | 20/32 | 28/32 | 20/32 | 0.0976 |

The four verdicts that differed on the expanded corpus were stock quantities 5 and 19 for each of the two held-out SKUs, C3 and D4. AXL passed all four on this runner. The AXL fresh and reloaded checkpoints produced the same case rows and model digests. The archived AXL comparison had four gains and two losses, while this fresh AXL comparison had four gains and zero losses. An earlier hosted run had two gains and zero losses. Exact reproduction of a saved model’s evaluation and variation when retraining are both visible here. These runs do not isolate the cause of the long-run weight differences or establish a model-quality advantage for either implementation. [Full-budget job and downloadable JSON](https://github.com/reitmeierk99-cloud/AXL/actions/runs/45127133856/job/137533951512)

## Reproduction and verification

The [workflow](../../../.github/workflows/axl-offline.yml) builds the pinned Python/PyTorch image and runs training, benchmarking and regression tests in containers with external networking disabled. Run the `benchmark` job to reproduce the short timing comparison and the `experiment` job for fresh training, saved-model replay and full-budget native scoring. The latter publishes `native-comparison.json`, `fresh.json`, `reloaded.json`, `archived.json` and both study receipts in the paired-experiment artifact.

At tested commit [db4e839](https://github.com/reitmeierk99-cloud/AXL/commit/db4e839270ee9dcf6c8ab69abbeb2f6c1fd2eeab), the offline suite passed 281 tests, skipped four optional vendor-reference tests, and recorded zero failures, errors or Python network attempts. [Verification log](https://github.com/reitmeierk99-cloud/AXL/actions/runs/45127133856/job/137533951802)

The [weight-check implementation](https://github.com/reitmeierk99-cloud/AXL/commit/f59d00d3172ae86c15f780ff64e7a3b4b12b7b03) passed 284 offline tests with four optional tests skipped and zero failures. The additional tests cover reuse across steps, invalidation through a tensor view, tensor replacement and inference tensors without mutation counters. [Verification log](https://github.com/reitmeierk99-cloud/AXL/actions/runs/45129957432/job/137542944534)
