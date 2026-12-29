# Native CPU memory qualification (0.45 development)

This is evidence for the existing opt-in factorized adapter and bounded
loss/evaluation routes. It adds no AXL language syntax and does not qualify
CUDA, pretrained checkpoint import, model quality, end-to-end device fit or
an export target.

## Reproduce

From the repository root, under Python 3.12.14 and PyTorch 2.7.1+cpu on Linux:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m verification.native_memory_gate
```

The harness copies the repository's synthetic 32-block width-16 Qwen-shaped
fixture into a temporary directory. It retains every non-embedding tensor's
bytes and replaces the tied token table with a deterministic seed-701
synthetic FP32 table of 248,320 x 16. The matching synthetic config hash is
updated; no vendor source, tokenizer, or downloaded checkpoint is used.
The AXL `import-weights` command makes a real packed `.axlw` input. All four
fresh CLI processes consume exactly the same base and train/validation files
and fixed seed-13 adapter initialization. No shuffle, one epoch, batch size
two, eight training and five validation examples, 64 token positions per
example. The first two validation examples are entirely masked, with invalid
labels on inactive positions. There are 344 active training and 129 active
validation tokens. Full eval split has 512 positions; fit batch has 128.

| Route | Build flags | Peak process RSS (MiB) | Wall time (s) |
| --- | --- | ---: | ---: |
| Dense | none | 1659.55 | 19.05 |
| Factorized | `--factorized-lora` | 1659.44 | 16.62 |
| Tiled loss | factorized + `--bounded-loss-rows 16` | 388.70 | 10.68 |
| Tiled loss + batched evaluation | above + `--bounded-eval-examples 2` | 388.43 | 11.71 |

One Linux CPU run per route, measured in a fresh child process via its own
`resource.getrusage(RUSAGE_SELF).ru_maxrss`. This high-water RSS includes
interpreter and library startup, packed base loading/verification, all four
optimizer updates including post-update loss, both epoch evaluations and
adapter export; it does **not** isolate a particular phase or bound every
allocation. The separate import process peaked at 229.09 MiB. Times describe
these specific executions only, not a speed benchmark. The synthetic base
file is approximately 15.72 MiB, not 15.67 GiB. A 512 x 248,320 FP32 logits
array is 485 MiB even with width 16. Thus this test stresses vocabulary memory,
not the pretrained model's large hidden layers, base residency or long
context.

The combined route reduced observed whole-process peak RSS by 76.59% versus
dense in this workload. Factorization alone is not sufficient to reduce this
vocabulary-dominated workload. Evaluation batching also makes the number of
hidden examples explicit, but the additional peak reduction versus tiled
loss alone is not meaningful at width 16.

All modes completed the same four AdamW updates. Final 1,600 trained factor
values passed atol 2e-6/rtol 2e-5 (max absolute difference 3.65e-7);
epoch losses matched within tolerance (max absolute difference 6.66e-7).
All original input hashes and runtime base content hashes agreed.
Tiled routes observed no projection tile larger than 16 rows, 512 training
evaluation rows and 320 validation evaluation rows; the combined route
observed a maximum of two examples per evaluation call and measured all
eight/five examples, including the inactive validation examples. Separate
held-out scoring is not part of this receipt. Tests verify the same contract
at a smaller vocabulary. Do not assert exact cross-mode factors, speedup
across hardware, GPU allocation or full pretrained model fit based on this
evidence.

Full measured receipt:
[examples/qwen35-text/evidence/native-memory-receipt.json](../examples/qwen35-text/evidence/native-memory-receipt.json).
