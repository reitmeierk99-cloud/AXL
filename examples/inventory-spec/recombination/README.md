# Crossed-SKU transfer trial (fixed protocol)

The earlier [ordering experiment](../ordering/RESULTS.md) retained familiar
definitions and lookup behaviors but failed all recombined SKU pairs. Here,
each of A, B, C and 1, 2, 3 appears with two other characters in training.
Train on A2, A3, B1, B3, C1, C2; reserve A1, B2, C3 as never-trained pair
interventions with fixture outputs 0 and 8. Include A4/B4 as a separate
unseen-digit diagnostic, not part of the pair-transfer score.

Use the same 336-wide decoder, initial weights, assistant-token objective,
AdamW and learning rate as the earlier ordering trial. Both seeds 17/29
alternate two-definition and two-lookup minibatches for exactly 192 updates.
Each definition appears 48 times; each SKU/value pair appears 16 times.
This matches the earlier total updates, not the per-pair lookup exposure.
There is no checkpoint selection or tuning on the held-out cases.

Run `python -m verification.inventory_recombination results/recombination`.
Evaluate four familiar definitions, twelve familiar lookup interventions,
six withheld pair interventions, four unseen-digit interventions. Report
correct tool choice, exact SKU arguments, answer given result and whole-task
pass separately. All 26 cases are scored in a fresh process. The earlier
32-case sealed release gate is not opened. A research trial can fail;
do not promote the model on this experiment alone.
