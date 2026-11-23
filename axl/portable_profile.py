"""Measure portable builds in fresh site-packages-free processes."""
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from .ir import Fault
from .training_controls import choose_recipe


def worker(source, recipe, mode, steps):
    from .cli import options
    from .compiler import Reader
    from .portable_recipe import build
    from .profiling import peak_resident_bytes

    reader = Reader(source.read_text(encoding="utf-8-sig"), source)
    program = reader.compile()
    with TemporaryDirectory() as tmp:
        args = ["build", str(source), "--recipe", recipe, "--target", "stdlib-cpu",
                "--model-out", str(Path(tmp)/"model.json"), "--gradient-mode", mode]
        if steps:
            args.extend(["--max-steps", str(steps)])
        opt = options(args)
        start = perf_counter()
        run = build(opt, reader, program)
        elapsed = perf_counter() - start
    return dict(seconds=elapsed, updates=run["step"], selected_step=run["model_step"],
                ms_per_update=1000 * elapsed / run["step"], peak_process_bytes=peak_resident_bytes())


def profile(opt, reader):
    name, recipe = choose_recipe(opt.recipe, reader)
    from .portable_recipe import check_recipe
    check_recipe(reader, recipe)
    if (opt.steps is not None and opt.steps < 1) or (opt.repeats is not None and opt.repeats < 1):
        raise Fault("E-USAGE", "Use positive steps and repeats.")
    runs = {}
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH","")])
    for mode in ("forward","reverse"):
        samples = []
        for _ in range(opt.repeats or 3):
            proc = subprocess.run([sys.executable,"-BS","-m","axl.portable_profile",str(opt.source.resolve()),
                                   name,mode,str(opt.steps or 0)],capture_output=True,text=True,env=env)
            if proc.returncode:
                raise Fault("E-PROFILE","Portable build failed.",mode=mode,detail=proc.stderr.strip())
            samples.append(json.loads(proc.stdout))
        runs[mode] = dict(samples=samples,median_ms_per_update=median(s["ms_per_update"] for s in samples),
                          median_peak_process_bytes=median(s["peak_process_bytes"] for s in samples))
    schedules = {(s["updates"],s["selected_step"]) for r in runs.values() for s in r["samples"]}
    if len(schedules) != 1:
        raise Fault("E-PROFILE","Gradient modes used different update or selection schedules.")
    return dict(recipe=name,target="stdlib-cpu",dtype="f64",runs=runs, updates=schedules.pop()[0],
                speedup=runs["forward"]["median_ms_per_update"]/runs["reverse"]["median_ms_per_update"],
                timing="build including data, validation and export; excludes compilation and process startup",
                memory="whole-process peak resident bytes")


if __name__ == "__main__":
    print(json.dumps(worker(Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]))))
