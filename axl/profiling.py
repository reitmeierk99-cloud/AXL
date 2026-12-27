"""Benchmark complete AXL training recipes in isolated CPU processes."""
import ctypes
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from .ir import Fault


def peak_resident_bytes():
    if sys.platform=="win32":
        from ctypes import wintypes
        class Memory(ctypes.Structure):
            _fields_ = [("cb",wintypes.DWORD),("faults",wintypes.DWORD)]+[
                (field,ctypes.c_size_t) for field in ("peak","current","pp","p","np","n","pf","peak_pf")]
        counters = Memory()
        counters.cb = ctypes.sizeof(counters)
        query = ctypes.WinDLL("psapi",use_last_error=True).GetProcessMemoryInfo
        query.argtypes = [wintypes.HANDLE,ctypes.POINTER(Memory),wintypes.DWORD]
        if not query(wintypes.HANDLE(-1),ctypes.byref(counters),counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.peak
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform=="darwin" else value*1024


def worker(source,name,dtype,model):
    from .cli import environment,options
    from .compiler import Reader
    from .recipe import build
    from .runtime import execution_precision
    reader = Reader(source.read_text(encoding="utf-8-sig"),source)
    program = reader.compile()
    opt = options(["build",str(source),"--recipe",name,"--model-out",str(model)])
    with execution_precision(dtype):
        torch,env = environment()
        before = perf_counter()
        report = build(opt,reader,program,torch,env)
        elapsed = perf_counter()-before
    return dict(environment=env,seconds=elapsed,updates=report["step"],updates_per_second=report["step"]/elapsed,
                peak_process_bytes=peak_resident_bytes(),validation_loss=report["metrics"][-1]["validation_loss"],
                saved_step=report["model_step"],validation_digest=report["validation_digest"])


def breakdown(opt, reader, program):
    from types import SimpleNamespace
    from .checkpoint_study import run_study
    from .cli import environment, options
    from .phase_profile import TrainingProfile
    from .recipe import build
    from .training_controls import choose_recipe
    torch, env = environment()
    meter = TrainingProfile()
    with TemporaryDirectory() as temp:
        if opt.study:
            args = SimpleNamespace(case=opt.study, source=opt.source, out=Path(temp)/"study", keep_last=False)
            with meter.recording():
                receipt = run_study(args, reader, program, torch, env)
            steps = receipt["trained_updates"]
            name = receipt["plan"]["recipe"]
        else:
            name, recipe = choose_recipe(opt.recipe, reader)
            output = "--adapter-out" if recipe.adapter else "--model-out"
            args = options(["build", str(opt.source), "--recipe", name, output, str(Path(temp)/"trained.json")])
            args.max_steps = opt.steps
            with meter.recording():
                receipt = build(args, reader, program, torch, env)
            steps = receipt["step"]
    return dict(format="axl-phase-profile-1", recipe=name, study=opt.study, updates=steps,
                environment=env, seconds=sum(meter.seconds.values()), phase_seconds=meter.seconds,
                weight_scans=meter.weight_scans, weight_reuses=meter.weight_reuses)


def parameters(tree,path=()):
    if set(tree)=={"shape","data"}:
        yield path,tree
    else:
        for key in sorted(tree):
            yield from parameters(tree[key],(*path,key))


def compare(opt,reader):
    from .dataset import load
    name = opt.recipe or (next(iter(reader.recipes)) if len(reader.recipes)==1 else None)
    recipe = reader.recipes.get(name)
    if not recipe or recipe.from_model or recipe.adapter:
        raise Fault("E-PROFILE","Select a full-weight recipe initialized locally or from mapped external weights.")
    runs,models = {},{}
    with TemporaryDirectory() as temp:
        for dtype in ("f64","f32"):
            path = Path(temp)/(dtype+".json")
            proc = subprocess.run([sys.executable,"-m","axl.profiling",str(opt.source.resolve()),name,dtype,str(path)],
                                  capture_output=True,text=True)
            if proc.returncode:
                raise Fault("E-PROFILE","Precision run failed.",precision=dtype,detail=proc.stderr.strip())
            runs[dtype] = json.loads(proc.stdout)
            models[dtype] = load(path,"axl-model-2")["parameters"]
        maximum,count = 0.,0
        for (ka,a),(kb,b) in zip(parameters(models["f64"]),parameters(models["f32"]),strict=True):
            if ka!=kb or a["shape"]!=b["shape"]:
                raise Fault("E-PROFILE","Parameter layouts differ.",parameter=list(ka))
            for x,y in zip(a["data"],b["data"],strict=True):
                maximum = max(maximum,abs(x-y))
                count += 1
    a,b = runs.values()
    return dict(recipe=name,requested_device=reader.requested_device,device="cpu",runs=runs,parameters=count,
                max_parameter_difference=maximum,validation_loss_difference=abs(a["validation_loss"]-b["validation_loss"]),
                same_schedule=(a["updates"],a["saved_step"],a["validation_digest"])==
                              (b["updates"],b["saved_step"],b["validation_digest"]))


if __name__=="__main__":
    try:
        print(json.dumps(worker(Path(sys.argv[1]),sys.argv[2],sys.argv[3],Path(sys.argv[4])),allow_nan=False))
    except Fault as exc:
        print(json.dumps(exc.data),file=sys.stderr)
        sys.exit(1)
