# Candidate 0.45: internal native mixed-storage tied loss (CPU only)

This extends the checked [mixed prefix](Native_Mixed_Prefix.md), not the
public training interface. There is no new language syntax, CLI flag,
checkpoint format, or CUDA capability. The caller must still supply a
verified packed model. The source must already contain BF16 for the chosen
frozen leaves; no automatic rounding or BF16 arithmetic occurs.

## Explicit internal contract

Construct `NativeMixedPlan(program, loss, adapter, projections,
projection_tile=N, gather_rows=M, loss_rows=R, vocab_tile=V,
eval_examples=E)`. Both loss tile dimensions must be positive; omitting
them preserves the prefix-only contract and signature. The loss plan proves
a direct tied input-embedding/output-head field and sole masked CE consumer.
A positive optional evaluation example cap requires the existing checked
example-independence proof. The internal signature records mode
`mixed-loss-v1`, frozen projection paths, projection/gather tile sizes,
loss rows and vocabulary tile, and the evaluation cap (if any). It is not
persisted in native checkpoints yet.

`evaluate` binds the exact original checked loss and base, executes the
existing native checked prefix with FP32 arithmetic, then evaluates the
frozen BF16 tied head in two-dimensional tiles. All vocabulary rows are
included, not just the targeted rows. The stable running max and denominator
are retained per token position for backward, without saving the logits or
a full FP32 head. The first-order gradient of hidden is recomputed as
tiles; no head gradients. Every forward projection is finite-checked,
including inactive rows; only active labels are range-checked. Aliased
base/factor and label/mask storage is rejected, as are mismatched axes.
All-inactive training rejects. No-grad `tied_eval_sum` returns a scalar
numerator and active count, including (0, 0) for a wholly inactive batch
after checking its projections. Evaluation avoids storing backward
normalizers.

`measure` requires no-grad. When an example cap is proven, each batch
returns its numerator/count and the complete split pools those values; it
does **not** average batch means. The complete split must have at least one
active label. The combined sum is checked against the FP32 arithmetic range,
not BF16 storage range. No independent selection/holdout/checkpoint
implementation is implied by this test.

## Evidence

Reproduce:
```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m verification.native_mixed_loss_gate --out receipt.json
python -B -m unittest discover -s tests -p test_native_mixed_loss.py -v
```

The [receipt](../examples/qwen35-text/evidence/native-mixed-loss-receipt.json)
uses the actual native dispatch on all 32 blocks of a reduced-width
synthetic Qwen-shaped text model with five rank-4 LoRA targets, not
pretrained Qwen weights. Eager and mixed reference use identical stored
rounded values. Two AdamW updates on 12 token positions (9 active) execute
200 retained projections each, 198 backward sites; exact losses
3.774958610534668 and 3.7558512687683105 match the eager reference.
Hidden, gradients, factors and moments agree within atol 2e-6 / rtol 2e-5.
Manual second-step replay is exact; frozen base and packed files unchanged.
Observed head casts are at most 112 elements and head tiles 28 each
forward/backward. Unique bound frozen tensor bytes are 212,512 mixed
versus 394,112 eager; not peak process or GPU memory.

Three evaluation batches each contain one example, with active counts
3, 1, 0; all 18 token positions are projected. Reference loss
3.740973472595215 vs mixed 3.7409735321998596; completely inactive split
rejects. Independent scalar fixture verifies pooled candidate A
0.4617938332 wins against B 0.6931471806 irrespective of grouping/order;
an unweighted average selects the wrong candidate B. A separate actual
checked AXL graph reproduces the same ranking across caps 1/2/3 and
permutations, and checks finite FP32 pooling above BF16 max and rejection
above FP32 max. Tests also verify invalid active labels, all-empty
training, inactive overflow/nonfinite weights, native loss gradient and
proof mismatch; historical tied-head tests cover tail vocabulary and
large common logit offsets.

## Remaining gates

Integrate the public opt-in recipe with verified source/base identity,
checkpoint/resume signature and validation-selected artifact identity;
verify actual same-mode native resume and reject different signature or
stale artifacts, then native holdout, merge and export. Source tensors,
actual pretrained full-model parity, device-specific CUDA support, and
peak physical device memory/fit are still unverified. Neither this receipt
nor historical synthetic measurements establish 4B GPU fit.
