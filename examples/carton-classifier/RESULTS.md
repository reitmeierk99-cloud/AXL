# Nonlinear carton classification result

Same-author, synthetic integration study; protocol frozen in the preceding
protocol commit before training; not independent authoring evidence. No tuning on test
results. The AXL CLI planned and executed this recipe with Python 3.12.14,
`-S` (no site-packages), standard-library CPU f64 and native reverse mode.
The planner reported exactly 1,048 parameter bytes (131 f64 scalars),
four trainable tensors, and no fallback.

| Gate | Result |
|---|---:|
| Validation, lots 12–15 | 128/128 |
| Test, new lots 16–19 | 128/128 |
| Class 0 / 1 / 2 | 64/64, 32/32, 32/32 |
| Fixed minimum test gate | 116/128 and 52/64, 26/32, 26/32 — passed |
| Training | 480 updates, final endpoint |
| Resume from step 113 | exact complete model and checkpoint envelopes |
| Fresh-process reload | exact predicted classes and floating-point logits |

This is a simple, separable fictional task: perfect test-set classification
does not establish performance on real inspection data, arbitrary new
distributions, tool-using LLMs, GPU execution or general independent authoring.
The actual parameters, both AdamW moments and checkpoint cursor are identical
after interrupted and uninterrupted runs; model and checkpoint digests and
full predictions are included in [evidence](evidence/assessment.json).
No weights are checked in. The pinned data hashes and all CLI outputs needed
for evaluation are recorded; absolute local output names in three build
receipts are reduced to basenames.

## Reproduce

From repository root, with an exact Python 3.12.14 interpreter, use a fresh
nonexistent output directory (`carton-run` below). On Windows invoke the exact
Python executable in place of `python`. No PyTorch installation is needed.

```sh
python -B -S -m verification.carton_classifier prepare carton-run
python -B -S -m axl plan carton-run/model.axl --recipe inspect --target stdlib-cpu
python -B -S -m axl build carton-run/model.axl --recipe inspect --target stdlib-cpu --model-out carton-run/full.model.json --checkpoint carton-run/full.checkpoint.json --brief
python -B -S -m axl build carton-run/model.axl --recipe inspect --target stdlib-cpu --max-steps 113 --model-out carton-run/paused.model.json --checkpoint carton-run/paused.checkpoint.json --brief
python -B -S -m axl build carton-run/model.axl --recipe inspect --target stdlib-cpu --resume carton-run/paused.checkpoint.json --model-out carton-run/resumed.model.json --checkpoint carton-run/resumed.checkpoint.json --brief
python -B -S -m axl predict carton-run/model.axl --entry classify --model carton-run/full.model.json --target stdlib-cpu --inputs carton-run/test.inputs.json > carton-run/full.test.json
python -B -S -m axl predict carton-run/model.axl --entry classify --model carton-run/resumed.model.json --target stdlib-cpu --inputs carton-run/test.inputs.json > carton-run/resumed.test.json
python -B -S -m verification.carton_classifier score carton-run/full.test.json
python -B -S -m verification.carton_classifier score carton-run/resumed.test.json
```

Use `--entry CartonClassifier.forward` for logits and `dev.inputs.json` for
validation. The original pause used the CLI's default output name
`inspect.model.json`; explicitly specifying the output in reproduction avoids
creating a file in the checkout. The parameters and resume signature are
determined by the source/recipe, not the chosen output filename.

## Regression verification

Fresh exact-environment Python 3.12.14 / PyTorch 2.7.1+cpu repository
suite: 315 tests run in 334.317 seconds; 311 passed, four optional Qwen
reference/tokenizer extras skipped; zero failures or errors. The repository's
Python socket audit recorded zero attempts (not OS-level network isolation).
The classifier experiment itself uses `-S`, so that site's audit hook was
not loaded; no Python socket audit claim is made for that experiment.
