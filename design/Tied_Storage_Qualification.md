# Frozen tied BF16 embedding and head qualification (0.45 development)

This CPU-only experiment addresses the largest shared leaf in the pinned
Qwen text graph: the input embedding reused as the output vocabulary head.
It does not modify the native runtime precision, training commands, or
checkpoint format. No vendor weights, GPU, or full pretrained graph are used.

## Why two-axis tiling matters

A frozen BF16 table remains in its storage dtype. Input gathering selects
only token indices (including their order and repetitions) in BF16 before
casting that tile to FP32. Output cross entropy needs every vocabulary row,
not just the token IDs or target labels. The experiment streams both token
rows and vocabulary rows, updating the maximum and normalized exponential
sum across all vocabulary tiles. It computes loss only for active tokens,
but checks forward projection finiteness even on wholly inactive token tiles.
The last partial vocabulary tile is included, even if no input or label
references those rows. In first-order backward it retains the hidden rows,
frozen table and compact normalizers, recomputes each active projection,
and accumulates FP32 hidden gradients without retaining the vocabulary logits.
Only a vocabulary tile is cast at a time. Larger configured tiles may use
more memory; there is no claim of a cap on all operator temporaries.

Pinned Qwen shape arithmetic (not actual shard dtype inventory or allocation):

| Individual buffer | Size |
|---|---:|
| BF16 table, 248,320 × 2,560 | 1,212.5 MiB |
| Complete FP32 cast | 2,425 MiB |
| FP32 cast of 256 vocabulary rows | 2.5 MiB |
| FP32 16 × 256 token/vocabulary logit tile | 16 KiB |

These buffers do not describe total liveness or device fit. The synthetic
test below has the complete vocabulary size but width 64, not 2,560.
It compares the exact same already-rounded BF16 values expanded to FP32
in the reference, not the original pre-rounding data or a quality benchmark.

## Reproduction

On Linux with Python 3.12.14 and Torch 2.7.1+cpu:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m verification.tied_storage_gate
python -B -m unittest tests.test_tied_storage_gate -v
```

A seeded synthetic 248,320 × 64 BF16 table is written to Safetensors and
imported through the real AXL packed-weight interface with a checked tiny
tied embedding/output graph. Separate fresh Python workers load the exact
same packed table. The reference uses the ordinary AXL FP32 loader and
masked cross entropy over dense logits. The candidate uses the BF16 table
directly with tiled gather and streaming CE. Both run two FP32 AdamW updates
of the same small rank-4 residual adapter on 128 positions, 75 active tokens,
with repeated input IDs, inactive invalid labels, and a wholly inactive final
token tile. This is an isolated experiment around the tied leaf, not training
the actual checked Qwen graph. Input, base, and adapter initialization are
the same for both modes.

| Measured scope | Eager FP32 | Tiled BF16 storage |
|---|---:|---:|
| Explicit resident table | 60.625 MiB | 30.3125 MiB |
| Saved full FP32 table-shaped autograd storage | 60.625 MiB | 0 MiB |
| Fresh process peak RSS through two updates | 598.875 MiB | 235.535 MiB |

Measured RSS fell 60.67% on this synthetic CPU workload. This is one run per
mode including startup, mapped data, and all work to the end of two updates;
not the isolated device allocator peak or a speed measurement. Preparation,
export and subsequent resume verification are separate from the training
high-water mark. Saved-tensor hooks cannot see every transient allocation.
Actual maximum explicit gathered cast: 1,024 FP32 elements (4 KiB).
Actual maximum explicit table cast: 65,536 elements (256 KiB) in each of
forward and backward. Max forward logit tile: 16,384 elements (64 KiB);
max backward logit tile: 11,264 elements (44 KiB). Counts through two updates:
3,888 forward tiles and 3,402 backward tiles (16 token positions and
1,024 vocabulary rows per configured tile maximum).

Reference losses: 12.421216011047363 then 12.420012474060059.
Bounded losses: 12.421216011047363 then 12.420011520385742.
Each update compared 18,433 gathered embedding, loss, input and factor
gradient, factor and moment values. Max absolute difference was
9.537e-7; all values within atol 2e-6 / rtol 2e-5.
Same-mode in-process JSON factor/optimizer restore reproduces the next
step exactly. This is not the native training checkpoint format. Frozen
weights and input file digests remained unchanged. AXL's real packed
export reproduced the synthetic BF16 Safetensors shard byte-for-byte.

The independent five-row test uses duplicate IDs [0,0,1], labels
[1,2,-100], mask [1,1,0] and 2×2 tiles with an untargeted vocabulary
tail. The reference mean is 3.8498797576, not the 1.4965672692 obtained
if the tail is omitted. An inactive finite input whose projection overflows
in that tail is rejected. Other tests cover invalid dtype, trainable
table, invalid index/mask/size, all-masked loss, nonfinite weight, and a
large common finite logit offset, retaining log(3) without cancellation.
No second-order differentiation is supported.

Receipt: [tied-storage-receipt.json](../examples/qwen35-text/evidence/tied-storage-receipt.json).
Before installing a mixed-storage mode in AXL, prove the typed consumers
of every retained storage leaf; verify sensitive operations, other frozen
projections, actual native checkpoint signatures, and full-prefix parity.
Actual vendor shard dtypes, pretrained model equivalence and CUDA/device
fit remain unverified.
