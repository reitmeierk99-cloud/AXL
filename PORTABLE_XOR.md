# Portable XOR training in AXL 0.41.0

The unchanged `examples/xor_classifier.axl` trains with seeded Xavier matrices, AdamW, a 0.75 learning-rate scale on the output head, and validation accuracy selection with 30 evaluations of patience. Its four validation rows reuse the XOR truth table. This fixture checks arithmetic, control flow and serialization.

From the checkout root in PowerShell, set `$py` to the Python 3.12 interpreter from setup. The run below used 3.12.14 and PyTorch 2.7.1+cpu. The stdlib commands run with site-packages disabled.

```powershell
$py = (Resolve-Path ./.venv/Scripts/python.exe).Path
$x = "examples/xor_classifier.axl"
& $py -BS -m axl plan $x --recipe classify --target stdlib-cpu
& $py -BS -m axl build $x --target stdlib-cpu --model-out xor.model.json --brief
& $py -B -m axl verify $x --recipe classify --backends torch-cpu stdlib-cpu
& $py -B -m axl verify examples/thermostat/model.axl --recipe regulate --prediction-entry choose_action --case unseen_actions --backends torch-cpu stdlib-cpu
& $py -BS -m axl profile $x --target stdlib-cpu --steps 5 --repeats 3
& $py -B -m unittest discover -s tests -p test_portable_xor.py -v
```

The comparison covers the starting trainable weights, effective learning rates, gradients, moments, updated weights, validation selection history, held-out predictions and fresh-process continuation. The base rate was 0.05 and the head rate was 0.0375. Both backends selected epoch 16, stopped at 46, and returned labels `[0,1,1,0]`. The first minibatch loss went from 0.6812865742 to 0.6692866458.

The full offline clean-checkout regression ran 261 tests in 384.840 seconds. 257 passed and 4 optional Qwen tests were skipped. [Machine-readable measurement samples](TEST_RESULTS.json) are recorded under `release_041`.

## CPU measurements

Each cell is a median across three fresh Python processes. Each process built five updates of batch size four. The timer includes data loading, evaluation and model export. Process startup and parsing are outside the timer. Peak memory is the whole-process high-water mark. Each row changes only the three hidden-width dimensions in the XOR source.

| Hidden width | Trainable scalars | Forward ms/update | Reverse ms/update | Speedup | Forward peak MiB | Reverse peak MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 20 | 7.07 | 4.28 | 1.65x | 27.48 | 27.38 |
| 8 | 40 | 12.41 | 4.71 | 2.64x | 26.88 | 27.12 |
| 16 | 80 | 33.50 | 6.66 | 5.03x | 27.50 | 27.55 |
| 32 | 160 | 107.80 | 8.69 | 12.41x | 27.38 | 27.77 |

To reproduce the width sweep with your local CPU, place the variants alongside copies of the dataset files.

```powershell
$bench = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))
Copy-Item examples/xor_class*.json $bench.FullName
$src = Get-Content -Raw examples/xor_classifier.axl
foreach ($width in 4,8,16,32) {
    $variant = Join-Path $bench.FullName "xor-$width.axl"
    $src.Replace('2,8;', "2,$width;").Replace('[8;', "[$width;").Replace('[8,2;', "[$width,2;") | Set-Content $variant
    & $py -BS -m axl profile $variant --target stdlib-cpu --steps 5 --repeats 3
}
```
