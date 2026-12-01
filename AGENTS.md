# Picking up AXL

For a first coding task, begin with [AUTHORING.md](AUTHORING.md). Run [first_model.axl](examples/first_model.axl) with [vector.json](examples/vector.json). Choose the [numeric](examples/starter-numeric) or [text](examples/starter-text) project to adapt. Both directories include their data. From the repository root, Python 3.12 can execute the numeric example with `python -m axl` and `--target stdlib-cpu` before installing PyTorch.

Start with [README.md](README.md) for setup and the shortest working sequence. Use [AXL_REFERENCE.md](AXL_REFERENCE.md) for implemented syntax, backend coverage, and the example/test pair closest to your task. The project implements release 0.41.0 of the runtime and uses `@v0_2` in source.

For a model edit, begin with the nearest working `.axl` example. Run `check`, inspect a real batch with `preview`, and use `probe` to see which weights changed. For a backend edit, exercise the corresponding fixture and compare results with `verify` on the supported subset.

When handing off a result, identify the source or recipe, backend, and observed output. [TEST_RESULTS.json](TEST_RESULTS.json) contains earlier measurements. [AXL_Roadmap.md](AXL_Roadmap.md) lists open work. The reference, tests, and CLI help are the shortest route back into a task.

# General Rules

All updates to the AXL language must be included into some form of syntax/audit log to ensure future AI models can read and write the language

You are not to include any coding/tests which can not be verified as true into the AXL-main folder, unless explicitly noted as "unverified".

The end goal for this project is to both build and train models of any size utilizing AXL code.

When available, look to separate AXL from the Python backbone, so AXL can run independent of another language.

AXL should be the fastest, easiest, and most robust language for an AI model to build and train other AI models with when completed.

For any questions involving updating of the AXL language involving structure, syntax, or anything else, determine the path which would be the easiest, most efficient, and more robust for you to code in. As long as a human can audit the code, that is fine. This language is intended to benefit the AI using it.
