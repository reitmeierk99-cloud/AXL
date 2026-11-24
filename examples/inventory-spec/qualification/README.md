# Inventory assistant qualification

The first trial changes the conversation corpus. It keeps the existing 336-wide inventory model, AdamW settings, greedy decoding and 804-update budget. The two sampler seeds are 17 and 29. They use the same initialized weights.

Select each seed's earliest checkpoint at 6, 67, 268 or 804 updates that passes every development row across the five behaviors. Include zero on development. Check each selected checkpoint against the previously examined 32 regression cases. Only when both seeds clear both gates, lock their model identities and reload each in a separate process for the sealed test.

The 32 cases in `sealed.axl` are frozen before training. Reserve A5, C5, X5, Y5, quantities 26 and 53, the on-hand wording family and the two direct questions from corpus, validation and development. The same on-hand question runs with inventory values 8 and 3 for each SKU. Each transcript must contain the correct call and exact argument, fixture result and final answer. The two definition questions require a direct answer. All 32 rows must pass for both seeds. If either checkpoint fails after the suite is opened, use a newly frozen suite for a future release decision.
