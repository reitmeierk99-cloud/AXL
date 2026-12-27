# Balanced 6×6 SKU transfer study (frozen protocol)

This is a research trial of compositional exact tool arguments. It is not a
release qualification. Do not open the earlier sealed 32-case acceptance
set. The previous 192-update study tested three distinct new SKU pairs and
two quantities per pair: 1/3 and 3/3 pairs, with one shared initialization.

## Prespecified factors and split

Use letters K–P and digits 1–6 to make 36 two-character identifiers. The
tokenizer is UTF-8 bytes, so the letters and digits are separately encoded;
the runner verifies actual AXL CLI token IDs in prompt and argument
contexts. Freeze rotation 0: `(digit_index - letter_index) mod 6` assigns
offsets 0–2 to train, 3 to development, 4–5 to held-out. There are 18, 6,
and 12 pairs respectively. Each letter and digit occurs 3, 1, and 2
times in the respective splits.

Use the previous 336-wide model, 2-example minibatches, AdamW learning
rate 0.001, assistant-token mask and alternating definition/lookup
minibatches. Cross two different Xavier seed offsets (0, 1000) with three
different ordering seeds (17, 29, 43): six independently trained endpoints.
The explicit initializer offset changes all eight seeded initializers.
Train 216 optimizer updates, keeping each of four known definitions at 54
exposures and each of 36 lookup/quantity combinations at six exposures.
Budget is chosen to balance rows exactly. It differs from the previous 192
updates and has lower per-pair lookup exposure. Do not interpret differences
as a controlled causal comparison with that earlier trial.

The two known quantities are 0 and 8. The training wording is always
"Stock ...?". "Count ...?" is never used for fitting. Every endpoint is
evaluated with 24 development rows (six pairs × two quantities × two
wordings), and 128 transfer/retention rows (four familiar definitions, 72
familiar-pair and 48 held-out-pair interventions across two wordings, four
unseen-digit diagnostic rows). No development or holdout tuning, checkpoint
selection or early stopping. Evaluate all six endpoints; report worst as
well as best.

Score exact tool selection, argument, conditional answer given the supplied
expected result, actual tool reply and end-to-end pass separately. An unknown
SKU is an explicitly declared typed error; the independent literal fixture
control must reject a deliberately wrong SKU even when the teacher-forced
answer is correct. The distinct-pair denominator requires both quantity rows
to pass for the given wording. Report pair-level and row-level counts, not
pooled quantity variants as independent examples. The unseen symbol diagnostic
is not part of the pair transfer score.

## Reproduction

From the repository root with Python 3.12.14 and PyTorch 2.7.1+cpu:
`python -m verification.inventory_balanced_grid results/balanced-grid`.
The runner creates a new output directory per crossed factor combination,
trains using native AXL source, then reloads the saved model in separate
CLI evaluation processes. It stores source, corpus, model and test evidence
digests. Do not commit raw model weights. Retain result traces for every
run, including failures. Protocol does not assert that a larger update
budget will improve accuracy; such a follow-up must use a separately
frozen assessment.
