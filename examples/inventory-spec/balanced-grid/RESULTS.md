# Balanced crossed-symbol results: composition learned, robustness remains open

All six preregistered, fixed-budget (216 updates) runs trained and reloaded
in fresh CLI processes. Every source, corpus and saved-weight hash was
checked against its receipt. Actual AXL tokenizer IDs confirm the SKU
letter and digit are separate UTF-8 byte tokens in prompts and arguments.
Python 3.12.14, PyTorch 2.7.1+cpu, CPU f64. No early stopping, heldout
tuning or release promotion.

## Whole-task pass by distinct pair

Each pair passes for a wording only when both quantity interventions
pass end-to-end. Definitions are direct-answer rows, not pairs.

| Xavier seed offset | Order seed | Familiar pairs, familiar wording (/18) | Familiar pairs, new wording (/18) | Held-out pairs, familiar wording (/12) | Held-out pairs, new wording (/12) | New digit (/2) | Definitions (/4) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 17 | 18 | 3 | 8 | 2 | 0 | 4 |
| 0 | 29 | 7 | 5 | 0 | 0 | 0 | 4 |
| 0 | 43 | 18 | 18 | 11 | 12 | 0 | 4 |
| 1000 | 17 | 18 | 0 | 12 | 0 | 0 | 4 |
| 1000 | 29 | 18 | 18 | 12 | 12 | 0 | 4 |
| 1000 | 43 | 18 | 18 | 12 | 12 | 0 | 4 |

Two of six endpoints passed **every** known-symbol familiar/held-out pair
under both wordings. Three endpoints passed all twelve held-out pairs with
familiar wording and three with new wording; the worst endpoint passed zero
of twelve in both. All six retained the four definitions. None passed the
separate new-digit diagnostic. Row-level counts, exact arguments, tool
choice, and reply scores are preserved in the summary and raw traces.

## What actually failed

The teacher-forced answer given the supplied expected result was correct
for all 128 transfer/retention rows in all six runs. This is **not** an
actual tool response or overall success score. In this fixture the actual
tool reply agreed with the required result only when the tool and SKU
were correct. With familiar wording, several models chose the tool but
sent the wrong SKU. For new wording, some runs also failed to select
the tool. The literal reference control confirms a syntactically valid
but wrong SKU produces a typed not-found result and fails end-to-end, even
when the teacher-forced answer is correct.

This demonstrates learned composition of previously exposed symbols on a
small task, not production reliability, and not generalization to wholly
unseen symbols. The fixed grid, budget, vocabulary and data schedule differ
from the previous study. Six crossed seed combinations are a robustness
probe, not six independent datasets. A real release needs a new sealed
assessment, multiple wording families in development, and qualification
across independent authoring tasks. Do not select or promote a model
using these exposed holdout results. Leave the earlier sealed 32-case
acceptance set untouched.

## Evidence

[Machine-readable six-run summary](evidence/summary.json) includes every
seed's coverage, actual CLI token IDs, artifact digests, and the SHA-256
of each uncompressed receipt/trace. [Raw trace archive](evidence/raw-traces.zip)
contains the exact 18 original JSON receipt and test files. The archive was
extracted in memory and every member matched the source bytes. No raw
weights are committed. Use the [frozen protocol](README.md) to reproduce.

Protocol tests: Python 3.12.14/PyTorch 2.7.1+cpu full regression, 307 tests
run, 303 passed, four optional skips, zero failures/errors, zero Python
socket attempts (not OS-level isolation).
