# Nonlinear carton classification: fixed integration study

This is a synthetic, same-author integration test, **not** a blinded or fresh
independent AI author trial or a real manufacturing model. It is a different
numeric task from the existing linear thermostat example and inventory language
model. No company, employee, photograph or customer data is used.

The model source uses exactly 131 trainable f64 scalars (4×16+16+16×3+3),
a single 16-wide ReLU hidden layer, native Xavier/zero initialization,
cross-entropy and AdamW. All architecture, loss and training are AXL; the
Python helper constructs fixtures, hashes inputs and scores class outputs;
it performs no model computation, gradient or weight update.

Frozen before training: 20 fictional lots, four sign quadrants, eight reps
per quadrant, 640 distinct rows. Input magnitudes are varying positive values;
two distractor readings repeat across quadrants per replicate. Classes 0,1,2,0
correspond to quadrants 0,1,2,3. Lots 0–11 train (384), 12–15 validation (128),
16–19 test (128), independently shuffled with fixed seed 502+i, where i is
split index. Lot and replicate exist only in the fixture generator, not
model inputs or IDs. The final test inputs are passed to predict without labels.
Accuracy threshold is 116/128 (90.625%) and class thresholds 52/64, 26/32, 26/32.
The final endpoint, not best dev selection, is scored; no test-informed tuning.

Pinned candidate parent 5cbb4d8b0ab165ef8337fbecda68f2181776c7a8.
Use Python 3.12.14, standard-library-only CPU target, reverse mode.
Fixed 20 epochs, batch 16, 480 updates, seed 31, LR .03, AdamW decay .01;
native weight seeds 41 and 42. Compare uninterrupted build with interruption
at step 113, checkpoint resume to 480, model parameters and test predictions
in separate processes; any difference must be reported, not rounded away.
Do not change protocol if the result fails. Check generated data hashes,
actual plan, CLI receipts and model digests. No trained weights committed.
