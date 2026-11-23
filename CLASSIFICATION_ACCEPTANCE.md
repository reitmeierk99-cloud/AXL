# AXL 0.40 portable classification

The checked-in examples define the model, loss, accuracy metric, AdamW recipe, prediction entry and held-out assertions in AXL. Both CPU backends use the same source and starting weights. Python 3.12.14 ran the examples on Windows. The PyTorch reference used 2.7.1+cpu. The standard-library build, reload and test also ran with Python site-packages disabled.

The full offline regression run completed 255 tests in 363.817 seconds. 251 passed and four optional Qwen reference/tokenizer tests skipped because their extras were absent. Run `python -m unittest discover -s tests -v` from a Git checkout for the complete suite.

| Evidence | Measured result |
|---|---|
| [Sensor classifier](examples/three-class/model.axl) | Nine training rows, three validation rows and three separate unseen rows. Both backends matched all 36 updates over 12 epochs, including a one-row final minibatch each epoch. The unseen classes were exactly `[2,0,1]`. |
| Accuracy and loss | The sensor classifier's validation loss went from `0.6618950923` after epoch 1 to `0.0048241945` after epoch 12. Final validation accuracy was 3/3. |
| Restart | Each backend saved its own checkpoint after update 1. Fresh processes resumed with T5, T6, T4 and T1. Before/after losses, gradients, both AdamW moments and weights matched uninterrupted runs at absolute tolerance `1e-10` and relative tolerance `1e-9`. Integer predictions matched exactly. |
| Independent calculation | With two rows of three equal scores, cross-entropy is `ln(3)`. Each target class has loss derivative `-1/3` and each other class has derivative `1/6` after averaging the two rows. Both backends matched to 14 decimal places. |
| Boundaries | Tests exercise ties, scores of ±10000, invalid label types and ranges, incompatible label shapes, attempts to differentiate labels, and a deliberately wrong saved-model assertion. Exact equality distinguishes two adjacent i64 values above the contiguous integer range of f64. |
| [Fresh-author thermostat](examples/thermostat/model.axl) | A new agent received a clean local Git worktree, the task and a working interpreter. It chose three thermostat actions and declared expectations before training. Both targets matched all 42 updates, resumed in fresh processes, and predicted `[0,1,2,1,0,2]` for six reserved inputs. A separate stdlib-only resume produced a byte-identical model. |

The independent author used one draft, reported zero failed AXL commands, and made zero edits to the model, source data, optimizer settings or expected classes after training. It used the repository guides, examples and CLI help. Git file listing replaced an unavailable file-search command. The trial exercised a local checkout with an existing interpreter. The thermostat data are synthetic.

## Reproduction

From the checkout root, use a Python 3.12 environment with CPU PyTorch for the comparisons. The standard-library commands below use `-S` to disable site-packages. The sensor example names a single saved model, so run its test immediately after each build.

```powershell
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
$p = "examples/three-class"
& $py -S -m axl build "$p/model.axl" --target stdlib-cpu --model-out "$p/trained.json" --brief
& $py -S -m axl predict "$p/model.axl" --target stdlib-cpu --entry classify --inputs "$p/unseen.json" --model "$p/trained.json"
& $py -S -m axl test "$p/model.axl" --target stdlib-cpu --case held_out
& $py -m axl build "$p/model.axl" --target torch-cpu --model-out "$p/trained.json" --brief
& $py -m axl test "$p/model.axl" --target torch-cpu --case held_out
& $py -m axl verify "$p/model.axl" --recipe sensors --prediction-entry classify --backends torch-cpu stdlib-cpu

$p = "examples/thermostat"
& $py -S -m axl build "$p/model.axl" --target stdlib-cpu --model-out "$p/stdlib-cpu.model.json" --brief
& $py -S -m axl test "$p/model.axl" --target stdlib-cpu --case unseen_actions --model "$p/stdlib-cpu.model.json"
& $py -m axl build "$p/model.axl" --target torch-cpu --model-out "$p/torch-cpu.model.json" --brief
& $py -m axl test "$p/model.axl" --target torch-cpu --case unseen_actions --model "$p/torch-cpu.model.json"
& $py -m axl verify "$p/model.axl" --recipe regulate --case unseen_actions --prediction-entry choose_action --backends torch-cpu stdlib-cpu
& $py -m unittest discover -s tests -p test_portable_classification.py -v
```

The two thermostat builds share one assertion. The verifier checks it against both full builds and both resumed exports.
