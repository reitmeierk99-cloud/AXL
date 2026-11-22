# Picking up AXL

For a first coding task, begin with [AUTHORING.md](AUTHORING.md). Run [first_model.axl](examples/first_model.axl) with [vector.json](examples/vector.json). Choose the [numeric](examples/starter-numeric) or [text](examples/starter-text) project to adapt. Both directories include their data. From the repository root, Python 3.12 can execute the numeric example with `python -m axl` and `--target stdlib-cpu` before installing PyTorch.

Start with [README.md](README.md) for setup and the shortest working sequence. Use [AXL_REFERENCE.md](AXL_REFERENCE.md) for implemented syntax, backend coverage, and the example/test pair closest to your task. The project implements release 0.38.0 of the runtime and uses `@v0_2` in source.

For a model edit, begin with the nearest working `.axl` example. Run `check`, inspect a real batch with `preview`, and use `probe` to see which weights changed. For a backend edit, exercise the corresponding fixture and compare results with `verify` on the supported subset.

When handing off a result, identify the source or recipe, backend, and observed output. [TEST_RESULTS.json](TEST_RESULTS.json) contains earlier measurements. [AXL_Roadmap.md](AXL_Roadmap.md) lists open work. The reference, tests, and CLI help are the shortest route back into a task.
