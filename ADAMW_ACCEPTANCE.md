# AXL 0.39 portable AdamW and fresh-author acceptance

Python 3.12.14 on Windows ran the CPU f64 tests. The reference backend used PyTorch 2.7.1+cpu. A second Python 3.12.14 environment without PyTorch completed training, model reload and a held-out AXL assertion. All training data are local.

The full unittest suite in a clean local Git worktree ran 251 tests in 347.478 seconds. 247 passed, including the fresh-checkout replay. Four optional Qwen reference/tokenizer tests skipped because their extra packages were absent. Reproduce with `python -m unittest discover -s tests -v`. The checkout preserves raw example bytes so Windows line-ending settings do not change pinned digests.

## Optimizer evidence

| Check | Observed result |
|---|---|
| Unchanged [jobs recipe](examples/jobs_adamw.axl) | Both backends completed 240 updates over 80 epochs. Epochs included a partial last minibatch. |
| First update | Loss `21.75` to `20.334000001546972`. Gradient for `p.w` was `[-10.5, -7.5]`. First moments were approximately `[-1.05, -0.75]` and second moments were `[0.11025, 0.05625]`. |
| Final weights and predictions | Weights were approximately `[1.9999547014, 3.0000228987]`. Validation predictions were `[3.5000115741, 8.4999891741, 9.9999552002]`. |
| Restart | Each backend saved its own checkpoint after update 1. A fresh interpreter resumed with rows T05 through T08. Every subsequent update and the reloaded validation predictions matched uninterrupted execution within `atol=1e-10`, `rtol=1e-9`. |
| Nonzero decay and frozen weights | A separate four-update shuffled fixture used learning rate 0.1, decay 0.15, betas 0.7 and 0.8, and epsilon 0.001. Both backends matched a direct calculation of the MSE derivative, bias-corrected moments and decoupled update to 12 decimal places. The frozen matrix kept its two ones and had no optimizer state. |
| Diagnostics | A perturbed second moment produced `E-VERIFY` with epoch 1, batch 2, update 2, parameter `p.w` and flat element 1. Incorrect moment shapes, lengths and negative second moments produced `E-CHECKPOINT` on resume. |

## Independent author trials

Two fresh Codex sessions worked in separate clean local Git worktrees. Each received a task, checkout path and prepared interpreter. Each used only the files in its own checkout and the local CLI. The worktrees came from local source snapshots. The exercise covered authoring and execution with a working Python environment. A first-time Python installation, remote Git authentication and a particular VS Code extension remain separate tests.

| Trial | 0.38 baseline | 0.39 candidate |
|---|---|---|
| Model and backend | Three-feature regression, PyTorch | Independently written three-channel regression, both CPU backends |
| Fresh held-out row | `[2,3,-1]`, expected `-2` | `[2,-1,0.5]`, expected `4.5` |
| Reloaded prediction | `-2.0000000060227308` after 400 updates | Both returned `4.500426035364512` after 160 updates |
| Declared tolerance | Absolute `1e-5` | Absolute `0.002` |
| Attempts and help | One authored draft. Zero failed AXL commands or undocumented guesses. | Two drafts. One failed assumption that the PyTorch assertion runner could open standard-library weights. One assertion edit. Zero changes to the model, optimizer settings or tolerance. |
| Additional assistance | None. PowerShell replaced an unavailable file-search utility. | None. PowerShell replaced the same unavailable file-search utility. The author compared all 160 updates and both fresh-process resumes at absolute and relative tolerance `1e-10`. |

The candidate author initially worked around the failed assumption by feeding a native prediction into an AXL assertion through JSON. The released runtime adds `test --target stdlib-cpu`. The [shipped fixture](examples/authoring-adamw/model.axl) preserves the independently authored model and recipe and restores the direct saved-model assertion. The [checkout replay](tests/test_fresh_author_checkout.py) exports only committed files with Git, trains in a temporary directory, loads each artifact in a fresh process and runs the original tolerance. Changing the expected value from 4.5 to 40.5 produces `E-ASSERT` at coordinate `[0,0]`. The standard-library lane disables Python site-packages.

## Reproduce from the checkout root

Use Python 3.12. For the dual-backend commands choose the CPU PyTorch environment from the [quickstart](Runtime-Quickstart.md). The following PowerShell commands use the local virtual environment directly.

```powershell
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m axl verify examples/jobs_adamw.axl --recipe estimate --backends torch-cpu stdlib-cpu
$p = "examples/authoring-adamw"
foreach ($target in "torch-cpu","stdlib-cpu") {
    $model = "$p/$target.model.json"
    $case = if ($target -eq "torch-cpu") { "torch_unseen" } else { "stdlib_unseen" }
    & $py -m axl build "$p/model.axl" --recipe calibrate --target $target --model-out $model --brief
    & $py -m axl predict "$p/model.axl" --entry Calibration.forward --target $target --model $model --inputs "$p/unseen.json"
    & $py -m axl test "$p/model.axl" --target $target --case $case
}
& $py -m axl verify "$p/model.axl" --recipe calibrate --backends torch-cpu stdlib-cpu --atol 1e-10 --rtol 1e-10
& $py -m unittest discover -s tests -p test_portable_adamw.py -v
& $py -m unittest discover -s tests -p test_fresh_author_checkout.py -v
```

To reproduce the 0.38 author's model with the current checkout, run:

```powershell
$p = "examples/authoring-baseline"
& $py -m axl build "$p/model.axl" --recipe fit_data --target torch-cpu --model-out "$p/trained.json" --brief
& $py -m axl test "$p/model.axl" --case unseen_combination
```

## Fresh author after the assertion fix

A third independent Codex session used the finished checkout to write [a three-input, two-output model](examples/paired-readings/model.axl) with two new linear rules. The author declared an absolute tolerance of `0.0001` before training. For the reserved row `[2,-3,4]`, the expected outputs were `[10,2.75]`. After 300 AdamW updates, the standard-library backend returned `[10.000000718608915,2.7500017717799192]` and PyTorch returned `[10.000000718608913,2.7500017717799192]`. Both saved-model assertions passed on the first authored draft. There were zero failed AXL commands, source edits or requests for assistance. The standard-library build, reload and assertion ran with Python site-packages disabled. The author identified an outdated sentence about the assertion runner in the guide, which was corrected.

```powershell
$p = "examples/paired-readings"
& $py -S -m axl build "$p/model.axl" --target stdlib-cpu --model-out "$p/stdlib-cpu.model.json" --brief
& $py -S -m axl test "$p/model.axl" --target stdlib-cpu --case native_pair
& $py -m axl build "$p/model.axl" --target torch-cpu --model-out "$p/torch-cpu.model.json" --brief
& $py -m axl test "$p/model.axl" --target torch-cpu --case torch_pair
```

## Repeat the independent trial

Give a fresh coding agent the repository checkout, a working interpreter, and the following task. Use a new sensor rule and a new reserved input on each run.

> Using only this checkout, write a new three-input regression model and numeric fixtures. Declare the model, loss, selected parameters, AdamW recipe and a held-out numerical assertion in AXL. Use a known linear rule and reserve a row outside both training and validation. Choose the tolerance before training. Train the same source on both CPU backends, reload both artifacts and compare their predictions. Check cross-backend training and fresh-process restart. Record the commands, attempts, edits, undocumented guesses and help required.

The trials establish feasibility on these tasks. Authoring speed and token savings would require a larger controlled comparison. Portable training currently covers constant-rate, unsharded numeric f64 recipes and the operators in the [language reference](AXL_REFERENCE.md). Each target owns its checkpoint format. Both targets trained on CPU.
