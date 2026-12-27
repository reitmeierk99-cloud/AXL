# Crossed-SKU transfer: partial, seed-sensitive improvement

Both preregistered 192-update runs completed and reloaded in fresh processes.
Python 3.12.14, PyTorch 2.7.1+cpu, CPU f64. The two ordering seeds use the
same initial model, optimizer, 384 training rows and result values. No
selection or tuning was performed on the held-out pairs.

| Behavior | Seed 17 | Seed 29 |
|---|---:|---:|
| Known definitions (direct answer) | 4/4 | 4/4 |
| Familiar SKU interventions | 10/12 | 12/12 |
| Held-out recombined pairs | 2/6 | 6/6 |
| Unseen digit 4 | 0/4 | 0/4 |
| Exact tool arguments (all lookups) | 12/22 | 18/22 |
| Answer given actual fixture result (all cases) | 26/26 | 26/26 |
| Whole-task success | 16/26 | 22/26 |

Tool choice was correct for all 26 rows for both seeds, including the four
direct responses. For seed 17, both A1 values passed; B2 became B3 and C3
became C2. Seed 29 composed all three withheld letter-digit pairs correctly
for both quantities. Neither endpoint formed A4/B4. Matching the returned
quantity does not rescue an incorrectly requested SKU.

This is evidence of transfer on a narrow set, not reliable generalized
tool use. The earlier two-SKU experiment scored 0/4 on recombination; the
new two-seed total is 8/12 on a different set of reserved pairs. Training
exposure per lookup is also different, and the number of tested pairs is
small. Do not interpret this comparison as an isolated causal estimate.

The next study should increase coverage of distinct pairs while retaining
a sealed set of entire new combinations and, separately, new wording.
Commit a fixed protocol before training, measure exact argument accuracy
and whole-task accuracy separately, and repeat across more seeds. Do not
open the earlier sealed 32-case release acceptance table until the
development thresholds pass. No production release claimed.

Evidence: [seed 17 receipt](evidence/seed-17/run.json),
[full seed 17 transcript](evidence/seed-17/test-192.json),
[seed 29 receipt](evidence/seed-29/run.json),
[full seed 29 transcript](evidence/seed-29/test-192.json).
See [protocol](README.md) for the reproducible command. The model weights
are reproducible local artifacts, not included in Git.
