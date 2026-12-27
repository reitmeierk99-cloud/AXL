# AXL

AXL is an AI-primary, human-auditable language for defining, building, training and inspecting models. Model and training logic live in `.axl` source. The implementation baseline is **0.41.0**. This 0.42 integration candidate combines the published inventory work with the main-branch documentation history. It is not a released 0.42 runtime. Programs use the source-language tag `@v0_2`.

## Start here

**Writing AXL in a fresh checkout?** Start with [Write your first AXL program](AUTHORING.md). It includes the complete syntax, input data, expected values, and a code edit you can check. The [runtime source](axl), [examples](examples), and [tests](tests) are included in this repository.

For a tool-using model, the [inventory example and replay guide](examples/inventory-spec/TOOL_TESTS.md) show how to bind local stock values, inspect a model-generated call and score a table of expected answers in AXL.

The [tool-conversation training project](examples/inventory-spec/tool-training/README.md) shows how to score assistant tokens, schedule development tests and keep the earliest qualifying checkpoint for a separate final test.

To generate training data from AXL source and require separate pass rates for each behavior, use the [capability-based inventory project](examples/inventory-spec/capabilities/README.md).

## Run one model

From the root, using Python 3.12 on Windows:

```powershell
py -3.12 -m axl check examples/first_model.axl
py -3.12 -m axl run examples/first_model.axl --entry score --inputs examples/vector.json --target stdlib-cpu
```

The result is `11.0`. On Linux or macOS use `python3.12` in place of `py -3.12`. For a model you can train, start with the complete [numeric training project](examples/starter-numeric) or [text generation project](examples/starter-text).

## Train and test an independently authored model

The [three-channel regression project](examples/authoring-adamw) includes its AXL model, AdamW recipe, input data and held-out assertions. Python 3.12 alone runs its standard-library path.

```powershell
py -3.12 -m axl build examples/authoring-adamw/model.axl --target stdlib-cpu --model-out examples/authoring-adamw/stdlib-cpu.model.json --brief
py -3.12 -m axl test examples/authoring-adamw/model.axl --target stdlib-cpu --case stdlib_unseen
```

The [0.39 acceptance report](ADAMW_ACCEPTANCE.md) includes commands for both backends, measured results and the fresh-author trial.

## Train a classifier

The [three-class example](examples/three-class/model.axl) trains with AdamW and checks held-out class IDs in AXL. The [authoring guide](AUTHORING.md#train-a-classifier) includes the commands for each CPU target. The [0.40 acceptance report](CLASSIFICATION_ACCEPTANCE.md) records the measured results and independent authoring trial.

The [portable XOR walkthrough](PORTABLE_XOR.md) shows how to train the same classifier on both CPU backends, check exported models with one AXL test, and measure reverse-mode speed and memory.

## Project guides

- [Runtime quickstart](Runtime-Quickstart.md) covers installation, the first program, numeric training and disk-backed text training.
- [Generated runtime capability snapshot](CAPABILITIES.md) is checked against the actual CLI. [Integration status](RELEASE_STATUS.md) distinguishes available code from historical reports.
- [Implemented language reference](AXL_REFERENCE.md) describes working syntax, backend coverage and the runtime paths of fixtures and tests.
- [Contributor and AI handoff](AGENTS.md) explains how to resume work. The [roadmap](AXL_Roadmap.md) lists open engineering work and its acceptance criteria.
- [Deployment contracts](CONTRACTS.md) and [measured release results](TEST_RESULTS.json) describe what was verified.

## Experiments and history

- [Qwen text decoder experiments](qwen35-text-README.md) and [tokenizer fixture](qwen35-tokenizer-README.md)
- [Original linear prediction demo](Original-Linear-Demo-README.md)
- [Milestone notes](MILESTONE_NOTES.md) and [roadmap history](ROADMAP_HISTORY.md)

## Language design archive

The following documents preserve the language's design history. Check the implemented reference above for current runtime behavior.

- [Original AXL specification](AXL_Specification.md)
- [Proposed language improvements](AXL_Proposed_Improvements.md)
- [Proposals for building AI models](AXL_AI_Model_Design_Proposals.md)
- [Consolidated v0.2 language specification](AXL_Language_Specification_v0.2.md)
- [Original backend prompt and requirements](AXL_Backend_Prompt_and_Remaining_Requirements.md)
