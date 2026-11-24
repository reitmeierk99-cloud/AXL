# Alternating updates retained both inventory tasks

All four alternating runs passed the eight familiar cases after 96 updates and again after 192. All four blocked runs lost the first task. The ordering seed, the identity of the last task and repeating the cycle did not reverse this result. The experiment used four definition questions, two stock codes and two possible quantities.

## Matched comparison at 96 updates

Every example appeared 24 times. For a lookup to pass, the tool choice, SKU argument and returned quantity all had to be correct. Every result comes from an independently reloaded model.

| Schedule | Seed 17 definitions | Seed 17 lookups | Seed 29 definitions | Seed 29 lookups |
|---|---:|---:|---:|---:|
| Alternating, definitions first | 4/4 | 4/4 | 4/4 | 4/4 |
| Alternating, lookups first | 4/4 | 4/4 | 4/4 | 4/4 |
| Blocked, definitions then lookups | 0/4 | 2/4 | 0/4 | 1/4 |
| Blocked, lookups then definitions | 4/4 | 0/4 | 4/4 | 0/4 |

At the 48-update midpoint, both seeds in each blocked arm passed all four examples of the first task. After the second block, they passed zero of those four. All cells in the table above had the same scores after a second cycle at 192 updates, when every example had appeared 48 times.

## Transfer to new questions

At 192 updates, all four alternating models handled “Count A1?” with fixture values 0 and 8. On the two new definition questions, three models passed one and the other passed zero. All four called the lookup tool with B2 when asked for B4. The blocked models passed none of the six transfer cases at 192 updates.

Because the training SKUs contained only digits 1 and 2, the B4 result alone could not distinguish an unfamiliar digit from an unfamiliar pairing. We added a post-experiment replay for the four alternating endpoints at 192 updates. It kept the stock wording and fixture values fixed. Each model passed all four controls with A1 and B2, missed all four cases with recombined A2 and B1, and missed all four cases with A4 and B4. All four models sent A1 to the tool for A2, and B2 for B1. This follow-up used the existing saved weights.

For the next trial, retain alternating updates and cross the letters and digits in the training SKUs. Give each letter multiple possible digits and each digit multiple possible letters. Hold out selected letter–digit pairs while exposing both characters during training. Measure exact tool arguments separately from the returned quantity and check that all four familiar definitions survive.

The [protocol and reproduction command](README.md) cover all eight runs. The per-seed directories contain the task order, example counts, model identities and full CLI responses for each checkpoint. The ordering seeds vary the minibatches; model initialization is fixed. All runs used Python 3.12.14, PyTorch 2.7.1+cpu and float64. [Seed 17 evidence](evidence/seed-17) · [Seed 29 evidence](evidence/seed-29)

To replay the SKU follow-up on a saved endpoint, run the following from the repository root. A nonzero test exit indicates one or more row failures.

```sh
python -m axl test examples/inventory-spec/ordering/sku-combinations.axl --case combinations --model results/order-trial/seed-17/alternate-DL/step-192.model.json
```
