"""Measure a complete Windows CPU training epoch against a dataset workspace budget."""
import ctypes
from ctypes import wintypes
import gc
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from axl.cli import command,options


class Counters(ctypes.Structure):
    _fields_ = [("cb",wintypes.DWORD),("faults",wintypes.DWORD)]+[
        (name,ctypes.c_size_t) for name in ("peak","working","peak_paged","paged","peak_nonpaged",
                                            "nonpaged","pagefile","peak_pagefile")]


def memory():
    data = Counters()
    data.cb = ctypes.sizeof(data)
    get = ctypes.WinDLL("psapi",use_last_error=True).GetProcessMemoryInfo
    get.argtypes = [wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
    if not get(wintypes.HANDLE(-1),ctypes.byref(data),data.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return data


def main():
    if len(sys.argv)==2:
        folder = Path(sys.argv[1])
        def build(source):
            return command(options(["build",str(source),"--model-out",str(folder/"w.json")]))
        build(ROOT/"examples"/"jobs_adamw.axl")
        gc.collect()
        before = memory()
        run = build(folder/"train.axl")
        after = memory()
        budget = 24*1024**2
        report = dict(**run["shards"],rows=run["training_rows"],validation_rows=run["validation_rows"],
                      steps=run["step"],working_set_before_bytes=before.working,prior_peak_bytes=before.peak,
                      peak_after_bytes=after.peak,peak_above_warm_working_set_bytes=max(0,after.peak-before.working),
                      budget_above_warm_working_set_bytes=budget,validation_loss=run["metrics"][-1]["validation_loss"])
        print(json.dumps(report))
        return int(not (report["input_bytes"]>budget>=report["peak_above_warm_working_set_bytes"] and run["complete"]))
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        rng = random.Random(26)
        manifest = dict(format="axl-shards-1",reduction="row_mean",train=[],validation=[],max_shard_bytes=0)
        for shard in range(145):
            xs = [[rng.random(),rng.random()] for _ in range(4096)]
            raw = dict(ids=[f"{shard}/{i}" for i in range(len(xs))],inputs=dict(x=xs,target=[[2*x+3*y] for x,y in xs]))
            name = f"{shard}.json"
            size = (folder/name).write_text(json.dumps(raw,separators=(",",":")),encoding="ascii")
            manifest["validation" if shard==144 else "train"].append(name)
            manifest["max_shard_bytes"] = max(manifest["max_shard_bytes"],size)
        del xs,raw
        (folder/"packed.json").write_text(json.dumps(manifest))
        src = folder/"train.axl"
        src.write_text((ROOT/"examples"/"jobs_adamw.axl").read_text().replace("jobs_native.dataset.json","packed.json")
                       .replace("epochs 80","epochs 1").replace("batch_size 4","batch_size 1024"))
        return subprocess.run([sys.executable,__file__,str(folder)]).returncode


if __name__=="__main__":
    sys.exit(main())
