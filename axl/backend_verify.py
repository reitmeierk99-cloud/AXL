"""Compare SGD runs through both public backend entry points, including a fresh-process restart."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .cli import command, options
from .ir import Fault
from .verification import require_close, verify, verify_bound


def compare(expected, actual, opt, phase, path=(), *, class_ids=False):
    site = dict(phase_name=phase, path=list(path))
    if isinstance(expected, dict) and isinstance(actual, dict) and expected.keys()==actual.keys():
        for k in expected:
            compare(expected[k],actual[k],opt,phase,path+(k,),class_ids=class_ids)
    elif isinstance(expected,list) and isinstance(actual,list) and len(expected)==len(actual):
        for i,(a,b) in enumerate(zip(expected,actual)):
            compare(a,b,opt,phase,path+(i,),class_ids=class_ids)
    elif class_ids:
        if type(expected) is not int or type(actual) is not int or expected != actual:
            raise Fault("E-VERIFY","Expected identical integer class IDs.","verify",
                        expected=expected,actual=actual,**site)
    elif type(expected) in (int,float) and type(actual) in (int,float):
        require_close(expected,actual,opt.atol,opt.rtol,site,[],phase)
    elif type(expected) is type(actual) and isinstance(expected, (str, bool, type(None))) and expected == actual:
        return
    else:
        raise Fault("E-VERIFY","Different report structures.","verify",**site)


def fresh(argv):
    # Make source checkouts usable when verification is invoked from a generated project.
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1]),env.get("PYTHONPATH","")])
    flags = ["-BS"] if "--target" in argv and argv[argv.index("--target")+1] == "stdlib-cpu" else ["-B"]
    proc = subprocess.run([sys.executable,*flags,"-m","axl",*argv],capture_output=True,text=True,env=env)
    if proc.returncode:
        if argv[0]=="test" and proc.stdout.strip():
            report = json.loads(proc.stdout)
            if report.get("passed") is False:
                return report
        raise Fault("E-VERIFY-RESUME","Fresh process command failed.","verify",command=argv[0],
                    detail=(proc.stderr or proc.stdout).strip())
    return json.loads(proc.stdout)


def verification(opt, reader, program):
    from .cli import environment
    if opt.direction or opt.model or not opt.trainable or not math.isfinite(opt.lr) or opt.lr<=0:
        raise Fault("E-USAGE","Cross-backend verification needs concrete inputs, --trainable and positive --lr.")
    if set(opt.backends)!={"stdlib-cpu","torch-cpu"}:
        raise Fault("E-USAGE","Choose torch-cpu and stdlib-cpu once each.")
    if opt.entry not in program:
        raise Fault("E-ENTRY","Unknown entry.",actual=opt.entry)
    from .portable import supported
    if reader.precision!="f64":
        raise Fault("E-CAPABILITY","Cross-backend SGD currently requires f64.")
    supported(reader,program[opt.entry],set())
    torch,env = environment()
    trace = verify(opt,reader,program,torch,env)
    base = ["train",str(opt.source.resolve()),"--entry",opt.entry,"--inputs",str(opt.inputs.resolve()),
            "--trainable",*opt.trainable,"--lr",str(opt.lr)]
    reports = {}
    with TemporaryDirectory() as tmp:
        for backend in opt.backends:
            argv = [*base,"--target",backend]
            checkpoint = str(Path(tmp)/(backend+".json"))
            first = command(options([*argv,"--checkpoint",checkpoint]))
            resumed = fresh([*argv,"--resume",checkpoint])
            continuous = command(options([*argv,"--steps","2"]))
            compare(continuous["steps"], first["steps"]+resumed["steps"],opt,backend+" restart steps")
            compare(continuous["values"],resumed["values"],opt,backend+" restart values")
            reports[backend] = dict(first_step=first["steps"][0],first_values=first["values"],
                                    next_step=resumed["steps"][0],next_values=resumed["values"])
    try:
        compare(*reports.values(),opt,"backend parity")
    except Fault as mismatch:
        # Replay a disagreeing gradient along its exact coordinate at the reference weights.
        path = mismatch.data.get("path",[])
        mismatch.data["entry"] = opt.entry
        mismatch.data["source_digest"] = reader.source_digest()
        if len(path)>=3 and path[0] in ("first_step","next_step") and path[1]=="gradients":
            from .authoring import initialized_inputs
            from .runtime import bind
            fn = program[opt.entry]
            inputs = json.loads(opt.inputs.read_text(encoding="utf-8-sig"))
            args,leaves = bind(fn,initialized_inputs(reader,fn,inputs),torch)
            if path[0]=="next_step":
                for name,value in reports["torch-cpu"]["first_values"].items():
                    leaves[name].copy_(torch.tensor(value,dtype=leaves[name].dtype).reshape(leaves[name].shape))
            key = path[2]
            leaves[key].requires_grad_(True)
            seed = torch.zeros_like(leaves[key])
            seed[tuple(path[3:])] = 1
            try:
                verify_bound(reader,program,fn,args,leaves,{key:seed},torch,opt)
            except Fault as replay:
                mismatch.data["replay"] = replay.data
        raise
    return dict(passed=True,entry=opt.entry,source_digest=reader.source_digest(),backends=reports,
                forward_intermediates=trace["checked_intermediates"],fresh_process_resume=True,
                atol=opt.atol,rtol=opt.rtol)

