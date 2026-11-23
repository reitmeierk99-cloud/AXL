"""Small standard-library f64 backend using the existing dual-number interpreter."""
import json
import math
from dataclasses import replace

from .authoring import initialized_inputs
from .cli import checkpoint_write, digest
from .ir import Fault, IndexTensor, Record
from .portable_init import initial_values
from .portable_reverse import backward
from .recipe import selection
from .reference import Array, Dual, evaluate
from .runtime import bind, input_shape, select

NAME = "stdlib-cpu"
OPS = {"matmul","add","mul","sum_all","mse","tensor_to_scalar","relu","add_bias",
       "argmax_class","accuracy","cross_entropy"}


def doctor():
    from pathlib import Path
    import platform
    from tempfile import TemporaryDirectory
    from .cli import command, options
    with TemporaryDirectory() as folder:
        src,inputs = Path(folder)/"smoke.axl",Path(folder)/"inputs.json"
        src.write_text("module local.smoke @v0_2\nfn loss(w:f64,x:f64) -> f64 { return (w*w)*x }\n")
        inputs.write_text('{"w":1,"x":2}')
        report = command(options(["train",str(src),"--entry","loss","--inputs",str(inputs),
                                  "--trainable","w","--lr","0.25","--target",NAME]))
    gradient = report["steps"][0]["gradients"]["w"]
    weight = report["values"]["w"]
    trial = dict(device="cpu",gradient=gradient,updated_weight=weight,passed=gradient==4 and weight==0)
    return dict(backend=NAME,device="cpu",python=platform.python_version(),advertised=["f64"],
                probes={"f64":trial},passed=trial["passed"])


def supported(reader, fn, visited):
    if fn.name in visited:
        return
    visited.add(fn.name)
    for ins in fn.code:
        if ins.op in reader.functions:
            supported(reader, reader.functions[ins.op], visited)
        elif ins.op not in OPS and not ins.op.startswith(("constant:","field:")):
            raise Fault("E-CAPABILITY", f"{NAME} lacks {ins.op}.", location=reader.location(ins.offset,function=fn.name))


def flatten(value, cast=float):
    if isinstance(value,list):
        return [v for row in value for v in flatten(row,cast)]
    return [cast(value)]


def nested(shape, values):
    if not shape:
        return next(values)
    return [nested(shape[1:],values) for _ in range(shape[0])]


def run(opt,reader,program):
    raw = json.loads(opt.inputs.read_text(encoding="utf-8-sig"))
    return run_inputs(opt,reader,program,raw)


def run_inputs(opt,reader,program,raw,*,adamw=None,completed_steps=0,return_array=False, scales=None):
    if reader.precision!="f64":
        raise Fault("E-CAPABILITY",f"{NAME} supports f64.")
    if opt.entry not in program:
        raise Fault("E-ENTRY","Unknown entry.",actual=opt.entry)
    fn = program[opt.entry]
    supported(reader,fn,set())
    args,_ = bind(fn,initialized_inputs(reader,fn,raw))
    leaves = {}
    integer_leaves = set()
    def convert(name, typ, value):
        if isinstance(typ,Record):
            return {k:convert(name+"."+k,t,value[k]) for k,t in typ.fields}
        if isinstance(value,dict) and "init" in value:
            dims = tuple(typ)
            values = initial_values(dims, value)
        else:
            dims = input_shape(value)
            values = flatten(value["data"] if isinstance(value,dict) else value,
                             int if isinstance(typ,IndexTensor) else float)
        if isinstance(typ,IndexTensor):
            integer_leaves.add(name)
        leaves[name] = Array(dims,tuple(Dual(v) for v in values))
        return name
    layout = [convert(n,t,v) for (n,t),v in zip(fn.params.items(),args)]
    def forward(tape=None):
        def resolve(key):
            return {k:resolve(v) for k,v in key.items()} if isinstance(key,dict) else leaves[key]
        trace = []
        result = evaluate(program,fn,[resolve(k) for k in layout],reader,trace=trace,branches=[],tape=tape)
        for name,_,ins,a in trace:
            if not all(math.isfinite(d.value) and math.isfinite(d.tangent) for d in a.data):
                raise Fault("E-NUMERIC","Nonfinite intermediate.",location=reader.location(ins.offset,function=name))
        return result
    def as_list(a):
        return nested(a.shape,iter(d.value for d in a.data))
    env = dict(backend=NAME,device="cpu",dtype="f64")
    if opt.action=="run":
        result = forward()
        return result if return_array else dict(entry=fn.name,result=as_list(result),environment=env)
    if fn.result not in (None,()) or opt.steps<1 or not math.isfinite(opt.lr) or opt.lr<=0:
        raise Fault("E-USAGE","Train a scalar loss using positive steps and learning rate.")
    if opt.model_out:
        raise Fault("E-CAPABILITY","Use --checkpoint for this backend.")
    trainable = selection(fn,opt.trainable,opt.exclude,allow_inputs=True)["trainable"]
    select(opt.observe_grad,leaves)
    for name in opt.observe_grad:
        if name in integer_leaves:
            raise Fault("E-GRAD-DTYPE",f"Integer leaf {name} has no gradient.")
    names = list(dict.fromkeys(trainable+opt.observe_grad))
    signature = dict(format="axl-stdlib-sgd-1",source=reader.source_digest(),inputs=digest(raw),
                     entry=fn.name,trainable=sorted(trainable),lr=opt.lr)
    step = completed_steps
    if opt.checkpoint and opt.checkpoint.resolve() in {opt.source.resolve(),opt.inputs.resolve(),*reader.dependencies,*reader.assets}:
        raise Fault("E-CHECKPOINT","Checkpoint path overlaps an input.")
    if opt.resume:
        state = json.loads(opt.resume.read_text(encoding="utf-8-sig"))
        if (not isinstance(state,dict) or state.get("signature")!=signature or type(state.get("step")) is not int
                or state["step"]<0 or not isinstance(state.get("weights"),dict) or set(state["weights"])!=set(trainable)):
            raise Fault("E-CHECKPOINT","Checkpoint signature differs.")
        step = state["step"]
        for name,values in state["weights"].items():
            if not isinstance(values,list) or input_shape(values)!=(len(leaves[name].data),):
                raise Fault("E-CHECKPOINT","Invalid weight payload.",actual=name)
            leaves[name] = replace(leaves[name],data=tuple(Dual(float(v)) for v in values))
    initial = {n:as_list(leaves[n]) for n in trainable} if getattr(opt,'audit_initial',False) else None
    history = []
    for step in range(step+1,step+opt.steps+1):
        if getattr(opt, "gradient_mode", "reverse") == "forward":
            before = forward().data[0].value
            gradients = {}
            for name in names:
                original = leaves[name]
                values = []
                for i,point in enumerate(original.data):
                    seed = original.data[:i]+(Dual(point.value,1.),)+original.data[i+1:]
                    leaves[name] = replace(original,data=seed)
                    values.append(forward().data[0].tangent)
                leaves[name] = original
                gradients[name] = values
        else:
            tape = []
            loss = forward(tape)
            before = loss.data[0].value
            gradients = backward(tape, loss, leaves, names, reader)
        for name in trainable:
            a = leaves[name]
            rate = opt.lr * (scales or {}).get(name, 1.)
            if adamw is None:
                updated = tuple(Dual(x.value-rate*g) for x,g in zip(a.data,gradients[name]))
            else:
                values = adamw.update(name,(x.value for x in a.data),gradients[name],step,rate)
                updated = tuple(Dual(x) for x in values)
            if any(not math.isfinite(v.value) for v in updated):
                raise Fault("E-NUMERIC","Nonfinite parameter update.",actual=name)
            leaves[name] = replace(a,data=updated)
        history.append(dict(step=step,loss=before,after=forward().data[0].value,
                            gradients={n:nested(leaves[n].shape,iter(v)) for n,v in gradients.items()}))
    if opt.checkpoint:
        checkpoint_write(opt.checkpoint,dict(signature=signature,step=step,
                            weights={k:[v.value for v in leaves[k].data] for k in trainable}))
    return dict(entry=fn.name,environment=env,steps=history,**({'initial_weights':initial} if initial is not None else {}),values={n:as_list(a) for n,a in leaves.items()})

