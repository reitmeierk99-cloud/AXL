# Does training order affect inventory skill retention?

This experiment keeps the four familiar SKU definition questions from the [definition-only trial](../definitions) and adds four stock lookup interventions. The same A1 or B2 question can return either 0 or 8. A lookup passes only if the model generates the exact tool call and SKU, receives the fixture value, and returns the matching answer. A definition passes only with an exact direct answer ending in EOS.

| Schedule | One cycle of 96 two-example optimizer updates |
|---|---|
| Alternate DL | One definition minibatch, one lookup minibatch, repeated 48 times |
| Block DL | 48 definition minibatches, then 48 lookup minibatches |
| Alternate LD | One lookup minibatch, one definition minibatch, repeated 48 times |
| Block LD | 48 lookup minibatches, then 48 definition minibatches |

Within each ordering seed (17 and 29), every schedule uses identical task-specific minibatches in identical within-task order. Reversing the first and last tasks controls for the possibility that a model remembers whichever task it saw most recently. All runs start with the same declared native model weights and use the same AdamW, learning rate, batch size and greedy decoding configuration. The seeds affect row permutations within tasks. AXL uses its sequential sampler over the resulting file.

The 48-update observation measures acquisition during the first cycle. Exposure across schedules is unequal at that midpoint. The primary comparison is at 96 updates, when each of the eight examples has appeared 24 times. The 192-update comparison repeats the same cycle, giving 48 appearances per example. Each checkpoint is built from the same deterministic prefix and reloaded in a separate process for evaluation. No development or acceptance case participates in training.

In addition to the eight familiar cases, the evaluation includes two unfamiliar definition questions, two lookups for a new SKU and two lookups with unfamiliar wording. These six separate cases measure transfer. The benchmark's frozen release suite is outside this experiment.

## Reproduction

From the repository root in the CPU PyTorch environment, choose a new output directory. This command generates all eight schedules, trains them with the normal AXL CLI, and retains every saved model, transcript and schedule receipt.

```sh
python -m verification.inventory_order results/order-trial
```

For a single arm, add `--seed 17 --arm block-DL`. The eight-row `train.jsonl` beside the project is the source data. The runner expands it into a 192-row file for each arm. Building the small source project directly uses only the base rows.

See the [completed results and SKU replay](RESULTS.md) for the paired comparisons and transcripts.
