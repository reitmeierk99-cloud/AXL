# Inventory assistant qualification

The first trial changes the conversation corpus. It keeps the existing 336-wide inventory model, AdamW settings, greedy decoding and 804-update budget. The two sampler seeds are 17 and 29. They use the same initialized weights.

Select each seed's earliest checkpoint at 6, 67, 268 or 804 updates that passes every development row across the five behaviors. Include zero on development. Check each selected checkpoint against the previously examined 32 regression cases. Only when both seeds clear both gates, lock their model identities and reload each in a separate process for the sealed test.

The 32 cases in `sealed.axl` are frozen before training. Reserve A5, C5, X5, Y5, quantities 26 and 53, the on-hand wording family and the two direct questions from corpus, validation and development. The same on-hand question runs with inventory values 8 and 3 for each SKU. Each transcript must contain the correct call and exact argument, fixture result and final answer. The two definition questions require a direct answer. All 32 rows must pass for both seeds. If either checkpoint fails after the suite is opened, use a newly frozen suite for a future release decision.

## Reproduce the qualification attempt

From the repository root in the Python 3.12 environment with CPU PyTorch installed, run the command below. Choose a new output directory each time.

```sh
python -m verification.inventory_qualification results/inventory-qualification
```

The command returns zero only when both seeds qualify. See `qualification.json` for the decision, each seed's `study.json` and development reports for checkpoint selection, and `seen.json` for a separate 22-row diagnostic drawn entirely from training. Each transcript records the generated tool call and answer. For a qualifying pair the output also includes the locked identities, selected model files and both sealed reload reports. Keep these output files together to replay a decision.

A separate budget diagnostic uses the same recipes and tests only the fixed endpoint at 3,216 updates. It does not select a release checkpoint. For each seed (17 and 29), run the following with the corresponding recipe and filenames.

```sh
python -m axl build examples/inventory-spec/qualification/project.axl --recipe seed17 --max-steps 3216 --model-out seed-17.model.json --brief
python -m axl test examples/inventory-spec/qualification/project.axl --case development --model seed-17.model.json
python -m axl test examples/inventory-spec/qualification/seen.axl --case seen --model seed-17.model.json
```
