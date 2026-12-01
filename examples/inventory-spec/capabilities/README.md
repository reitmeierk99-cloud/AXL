# Author training examples and acceptance requirements in AXL

[project.axl](project.axl) contains both training corpora, the validation corpus, the development and final tests, and the two checkpoint studies. It imports the existing inventory model. Both recipes consume generated structured turns directly. No data-preparation script or intermediate JSONL file is required.

## Reproduce from a checkout

Run the paired experiment with Python 3.12.14 and PyTorch 2.7.1+cpu from the repository root. Choose a new output directory.

```powershell
$p = 'examples/inventory-spec/capabilities/project.axl'
python -m axl experiment $p --case inventory_ab --out inventory-run
```

The command trains both arms through update 804. `inventory-run/comparison.json` lists the gained, lost and unchanged rows. Each arm’s `study.json` records its checkpoint scores and the number of examples and scored tokens it actually consumed from each group. The [training benchmark](BENCHMARK.md) compares the AXL implementation with direct PyTorch on these same recipes.

To inspect data or run the two studies individually, use the commands below. On Windows, `& .\.venv\Scripts\python.exe` also works in place of `python`. Choose two new output directory names.

```powershell
$p = 'examples/inventory-spec/capabilities/project.axl'
python -BS -m axl check $p --brief
python -BS -m axl preview $p --recipe baseline --limit 1 --text
python -BS -m axl preview $p --recipe candidate --limit 3 --text
python -m axl study $p --case baseline_study --keep-last --out baseline-run
python -m axl study $p --case candidate_study --keep-last --out candidate-run
```

A study exits with status 1 when no development checkpoint qualifies or the selected weights fail final acceptance. Its receipt still records the measured checkpoint scores. The optional `--keep-last` retains the endpoint for a fixed-budget experiment. Read the filename from each receipt because a qualifying last checkpoint can also be the selected checkpoint.

```powershell
foreach ($run in 'baseline-run','candidate-run') {
    $report = Get-Content "$run/study.json" -Raw | ConvertFrom-Json
    python -m axl test $p --case acceptance --model (Join-Path $run $report.last_model)
}
```

Run those two endpoint tests after both studies finish. They measure each model at exactly 804 updates. Study selection uses only the development table. The separate endpoint test never selects weights for release.

## Inherit, profile and repeat an experiment

The inventory candidate changes one field. The study reuses the baseline checkpoint schedule, pass thresholds, and split reservations. The compiler checks those reservations against the expanded corpus.

```axl
training candidate extends baseline {
    corpus expanded
}
study candidate_study for candidate uses baseline_study
```

From the repository root in PowerShell, run:

```powershell
$p = 'examples/inventory-spec/capabilities/project.axl'
python -m axl plan $p --recipe candidate
python -m axl profile $p --recipe candidate --breakdown --steps 16
python -m axl profile $p --study candidate_study --breakdown
python -m axl experiment $p --case inventory_ab --seeds 17 29 --out inventory-seeds
```

The plan reports the parent, resolved field differences and training schedule. The phase profile measures one CPU run at the precision declared in the source. It reports exclusive wall-clock seconds for predictions and loss, backpropagation, optimizer updates, finite-value validation, evaluation, model export and remaining work. Weight scans and reused checks are counted separately. A short recipe profile can finish before its first evaluation. A study profile exercises all scheduled checkpoint evaluations. Temporary model files are cleaned up after measurement.

To make seeds part of the source, add `seeds [17,29]` after `test acceptance updates 804` inside the experiment. The CLI seed list overrides the declaration for a fresh run. Each seed controls the minibatch order for both recipes. Explicit weight-initializer seeds continue to control the initial weights.

The sweep writes a subdirectory per seed and a top-level `comparison.json` after every pair has completed. Each pair records its effective sampler seed, CPU, operating system, AXL/Python/PyTorch versions and thread counts. The summary links every comparison and identifies rows gained or lost at every seed. `mean_net_gain` is the mean of cases gained minus cases lost per pair. Existing saved model and report pairs can still be compared individually.

## Authoring

Declare the tool before its corpus. A group expands its argument tuples, outcomes and prompt variants as a Cartesian product in a stable order. A direct group generates user/answer pairs without a call. An error group feeds a declared tool error into the assistant's context. Multi-argument tools use positional tuples checked against the tool signature. `range(lo,hi)` is inclusive, ascending and limited to 100,000 i64 values. The implementation materializes the expanded corpora in memory.

```axl
conversations stock_rows for lookup_stock {
    group counting tags [quantity] wording count args [("A1"),("B2")]
        results range(10,12)
        prompt ["Count {arg.sku}?","How many {arg.sku}?"] expect " answer {result}"
}
```

These lines produce twelve conversations. Use the corpus name in a training recipe, for example `corpus stock_rows validation validation_rows` with `objective tool_turns(lookup_stock)`. The JSON preview shows the exact user message, typed call and result, answer, loss mask, expanded group counts and total. Existing quoted file paths still work. Axis reservations currently require generated train and validation tables.

In a study, `require group multi end_to_end >= 1 cases 2` selects rows tagged `multi`. Each scheduled checkpoint must satisfy both the required success rate and the minimum eligible row count to pass that requirement. The same rule applies when evaluating selected weights on the final table. The supported metrics are `arguments`, `answer` given a correct tool result, and `end_to_end`. Only rows expecting a call count toward an arguments minimum. A row can carry multiple tags. Duplicate interventions cannot inflate the denominator. Receipts record correct/total counts, the required rate and minimum, and a verdict for each condition. In an evaluation report, `passed` records exact success on every row and `qualifies` records the declared thresholds.

Write `reserve final arg.sku ["C3","D4"]`, `reserve final result [19,42]` or `reserve final wording [availability]` after the final table name. The compiler checks these values occur in final cases and are absent from train, validation and development. Development reservations exclude training and final cases and allow development validation data. Wording families are author-defined. AXL enforces one family per identical template across the four partitions. Choosing which paraphrases belong in a family still requires author judgment.

## Two-seed inventory run

The current inventory example was exercised locally on Windows with single-thread CPU f64 training, Python 3.12.14, PyTorch 2.7.1+cpu and 804 optimizer updates per arm. The two sampler seeds use the same explicit parameter initializers.

| Sampler seed | Baseline passed | Candidate passed | Gained | Lost |
|---|---:|---:|---:|---:|
| 17 | 20/32 | 22/32 | 4 | 2 |
| 29 | 20/32 | 24/32 | 4 | 0 |

The candidate gained all four held-out two-digit cases at both seeds. These test quantities 19 and 42 on C3 and D4. It lost the zero-quantity case on each SKU at seed 17. No case regressed at both seeds. Mean net gain was three cases per pair. Neither arm met all development requirements at either seed, so these scores describe the fixed-budget endpoints.

A separate profile of the full candidate study at its declared seed 17 took 89.84 s. Times are exclusive, so finite-value checks inside an evaluation count toward validation. The profile recorded 8,050 weight scans and 17,678 reused checks.

| Measured phase | Seconds |
|---|---:|
| forward | 14.32 |
| backward | 12.78 |
| optimizer | 5.95 |
| validation | 36.01 |
| evaluation | 15.01 |
| checkpoint_io | 5.32 |
| other | 0.44 |

## Original archived results

Neither study selected a model. At update 804 the baseline met one of five development requirements (single-digit stock), and the candidate met two (single-digit and two-digit stock). Both studies skipped final acceptance. We then evaluated the predeclared fixed-budget endpoints on the same 32 cases.

| End-to-end capability | Baseline at 804 | Expanded data at 804 |
|---|---:|---:|
| Single-digit stock on C3 and D4 | 20/20 | 18/20 |
| Unseen quantities 19 and 42 | 0/4 | 4/4 |
| Unseen availability question family | 0/4 | 0/4 |
| Missing SKU | 0/2 | 0/2 |
| Direct definition questions | 0/2 | 0/2 |
| Overall | 20/32 | 22/32 |

Both candidate regressions occurred at quantity zero. The model requested the correct SKU, received zero and produced ` answer t` on both C3 and D4. For the tested missing SKUs the candidate also requested the correct identifier, then failed to give the expected unknown-item answer. Increasing data coverage changed specific behaviors in this single-seed run. The counts and sample sizes are available in the [baseline study](evidence/baseline/study.json), [candidate study](evidence/candidate/study.json), [baseline endpoint](evidence/baseline/endpoint.json) and [candidate endpoint](evidence/candidate/endpoint.json). Model files can be regenerated with the commands above.

## Experiment design

The generated baseline reproduces the earlier 132 training conversations and six validation conversations in their original order. The candidate includes those 132 examples plus 219 examples for additional quantities, question variants, missing SKUs and direct answers. Both studies use the same 336-wide CPU f64 model, initialization, AdamW configuration, batch size 2, seed 17, assistant-only objective, 32-token generation limit, and checkpoints at updates 6, 67, 268 and 804. Equal optimizer updates give the larger corpus fewer complete passes.

The acceptance table contains the original 20 single-digit regression cases plus four unseen two-digit cases, four unseen-wording cases, two missing SKUs and two direct questions. The two-digit cases also use held-out SKUs. The development table has two end-to-end cases per capability. All five capabilities require a perfect observed rate and at least two eligible cases. These small deterministic groups demonstrate the mechanism and retain the distinction between a tested behavior and broader generalization.
