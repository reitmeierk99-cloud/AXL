# AXL

AXL is an AI-primary, human-auditable language for defining models, training them, and checking what changed. Authors write model and training logic in `.axl`. The runtime checks shapes, selects an execution backend, and returns structured results that a person or an AI can inspect.

**Start with the [AXL language reference](AXL_REFERENCE.md).** It describes the implemented language in release **0.39.0**, identifies which backend runs each feature, and links examples to their tests. AXL source files use the language tag `@v0_2`.

## Run one model

From the extracted project root, use 64-bit Python 3.12. On Windows with the Python launcher, these commands exercise the standard-library backend using only Python. An existing Python 3.12 executable can replace `py -3.12` throughout.

```powershell
py -3.12 -m axl doctor --target stdlib-cpu --text
py -3.12 -m axl train examples/linear.axl --entry loss --inputs examples/linear.json --target stdlib-cpu --trainable p.w --lr 0.25
```

The first update lowers the loss from `2.5` to `1.40625` and sets `p.w` to `[[0.75], [1.5]]`.

## Train a new project

The numeric starter can train on either CPU backend. Text and advanced training controls use PyTorch CPU. With an existing AXL environment set `$env:AXL_PYTHON` to its Python executable and use `.\axl.cmd`. For a new environment, the steps below work from PowerShell even when local PowerShell scripts require a signature. If the launcher is unavailable, install 64-bit Python 3.12 or invoke an existing 3.12 executable by its full path.

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install "torch==2.7.1+cpu" --index-url https://download.pytorch.org/whl/cpu
```

The launcher finds the project-local environment by default. Choose a new or empty folder for the starter.

```powershell
.\axl.cmd init my-model --template numeric
.\axl.cmd check my-model/model.axl
.\axl.cmd preview my-model/model.axl --batch 1
.\axl.cmd probe my-model/model.axl
.\axl.cmd build my-model/model.axl --model-out my-model/trained.json
.\axl.cmd predict my-model/model.axl --entry Linear.forward --model my-model/trained.json --inputs my-model/inputs.json
```

For text, use `--template text`. Inspect the first batch’s tokens, shifted targets, and mask, then build with the same output filename. The starter provides a `complete` generation entry. [Text starter and acceptance tests](tests/test_portability.py)

## Train on text with bounded memory

The same text starter can train with disk-backed windows. Use the same mode when resuming a checkpoint. The starter's generation declaration expects `trained.json`.

```powershell
.\axl.cmd init text-demo --template text
.\axl.cmd preview text-demo/model.axl --stream-text --batch 1
.\axl.cmd build text-demo/model.axl --stream-text --max-steps 1 --checkpoint text-demo/state.axlc --model-out text-demo/trained.json
.\axl.cmd build text-demo/model.axl --stream-text --resume text-demo/state.axlc --model-out text-demo/trained.json
```

[Storage bounds, scoring and checkpoint compatibility](AXL_REFERENCE.md#bounded-memory-text-training)

## Verify a portable training recipe

From the project root with Python 3.12, create the numeric starter as shown above, then run these commands. The first two work in a PyTorch-free environment. Cross-backend verification uses the prepared PyTorch environment.

```powershell
py -3.12 -m axl build my-model/model.axl --target stdlib-cpu --model-out my-model/portable.json
py -3.12 -m axl predict my-model/model.axl --entry Linear.forward --model my-model/portable.json --inputs my-model/inputs.json --target stdlib-cpu
.\axl.cmd verify my-model/model.axl --recipe fit_data --backends torch-cpu stdlib-cpu
```

The verifier compares every update, resumes each backend in a fresh process, and compares final predictions for the declared validation rows. For multiple eligible forward functions, select one with `--prediction-entry`. See the [sampler and checkpoint contract](AXL_REFERENCE.md#portable-numeric-recipes).

## Where to look next

| Question | Starting point |
|---|---|
| What syntax, operations, and backends can I use? | [Current language reference](AXL_REFERENCE.md) |
| How do I measure decode speed or set a quality threshold? | [Deployment contracts and replay](CONTRACTS.md) |
| What actually ran, on what model and hardware? | [Recorded results by release](TEST_RESULTS.json) |
| What remains open? | [Current roadmap](AXL_Roadmap.md) |
| What did the original specification propose? | [AXL 0.2 design blueprint](design/AXL_Language_Specification_v0.2.md) |
| Why was a feature introduced, or how was an older experiment reproduced? | [Milestone walkthroughs](MILESTONE_NOTES.md) and [historical acceptance criteria](ROADMAP_HISTORY.md) |
