# 0.42 integration candidate

The runtime is still 0.41.0 until the release gate is satisfied. This candidate starts with the published main branch and the independent model-spec-inventory work. No local Windows changes are assumed to have been recovered.

## Source of truth

- Main `dbdebf9fe2d89e6e7965715d48413be5a02f7eda` updated AGENTS.md, workspace configuration, changelog, reference and an estimate artifact, but no compiler, runtime or test code.
- The inventory branch `d2ebbc9` contains typed model specifications, local typed tool execution, conversation tables, checkpoint studies, paired experiments, exposure counts and a network-isolated verification harness. Its experiments are evidence of specific fixtures, not generalization.
- The November 25–26 operator, portable momentum, portable byte corpus and LLM benchmark work is described by the main-branch changelog but is missing from both published code trees. Historical evidence remains intact. No new implementation is attributed to those entries until the actual source/test files are recovered or independently implemented and tested.
- [CAPABILITIES.md](CAPABILITIES.md) is generated from the actual CLI and checked by the test suite. A particular recipe must also pass target planning, execution, and its behavioral tests.

## Outstanding gates

1. Compare the original Windows working copy and backups to both published branches before replacing or duplicating its code. Incorporate verified missing source and tests in a separate, reviewed commit.
2. Run the merged fixture regression and maintain machine-readable test counts, skips, and limitations. Use the network-isolated Docker command in [verification/README.md](verification/README.md) when available.
3. Establish independently authored model behavior and the crossed-SKU transfer experiment before marking the inventory assistant qualified.
4. Preserve unsupported GPU, full-model parity and distributed execution as explicit blockers.

Do not promote the 0.42 integration candidate to main or bump the runtime version until the source provenance and regression gates are addressed.
