"""CPU eager execution. The front end imports independently of PyTorch."""
from contextlib import contextmanager
from contextvars import ContextVar
import math
import warnings
from .phase_profile import active, finite as finite_tensor, phase
from .ir import Fault, OPS, Record, IndexTensor, parameter_axes

precision = ContextVar("axl_precision", default="f64")
_placement = ContextVar("axl_placement", default="cpu")


def execution_device():
    """Actual execution placement, independent of source intent and precision."""
    return _placement.get()


@contextmanager
def execution_placement(device):
    """Only the verified CPU device is currently available for model execution."""
    if device != "cpu":
        raise Fault("E-BACKEND", "Execution device is not supported.", "load",
                    requested_device=device, supported_devices=["cpu"])
    token = _placement.set(device)
    try:
        yield
    finally:
        _placement.reset(token)


def gather_rows(value, indices, torch):
    """The sampler owns CPU i64 indices. Check the explicit gather boundary."""
    if indices.dtype != torch.int64 or str(indices.device) != "cpu" or indices.ndim != 1:
        raise Fault("E-DTYPE", "Expected a one-dimensional CPU i64 sample order.", "bind")
    if str(value.device) != execution_device():
        raise Fault("E-DTYPE", "Batch tensor differs from execution device.", "bind",
                    expected_device=execution_device(), actual_device=str(value.device))
    return value.index_select(0, indices)



@contextmanager
def execution_precision(name):
    token = precision.set(name)
    try:
        yield
    finally:
        precision.reset(token)


def float_dtype(torch):
    return torch.float32 if precision.get()=="f32" else torch.float64


def load_torch():
    try:
        # The CPU backend uses native tensors and never calls the NumPy bridge.
        # Keep its optional-dependency notice out of the CLI's JSON diagnostics.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"^Failed to initialize NumPy: No module named 'numpy' \(",
                category=UserWarning,
                module=r"^torch\._subclasses\.functional_tensor$",
            )
            import torch
    except (ImportError, OSError) as exc:
        raise Fault("E-BACKEND", f"PyTorch could not be loaded: {exc}. Run setup.ps1.", "load") from exc
    return torch


def check_numbers(value):
    if isinstance(value,list):
        for item in value:
            check_numbers(item)
    elif type(value) not in (int,float) or not math.isfinite(float(value)):
        raise Fault("E-INPUT", "Expected a finite JSON number or numeric array.", "bind")


def input_shape(value):
    from .weight_store import PackedTensor
    if isinstance(value,PackedTensor):
        return tuple(value['shape'])
    if isinstance(value,dict):
        if set(value)!={"shape","data"} or not isinstance(value["shape"],list):
            raise Fault("E-INPUT", "Explicit tensor needs shape and flat data.", "bind")
        shape = value["shape"]
        data = value["data"]
        if len(shape)>4 or any(type(v) is not int or v<0 for v in shape):
            raise Fault("E-INPUT", "Invalid explicit shape.", "bind")
        if not isinstance(data,list) or any(isinstance(x,list) for x in data) or math.prod(shape)!=len(data):
            raise Fault("E-INPUT", "Data length must match explicit shape.", "bind")
        check_numbers(data)
        return tuple(shape)
    if not isinstance(value, list):
        check_numbers(value)
        return ()
    if not value:
        return (0,)
    if any(isinstance(item, dict) for item in value):
        raise Fault("E-INPUT", "Tensor descriptors must be at a leaf argument.", "bind")
    child = input_shape(value[0])
    if any(input_shape(item) != child for item in value[1:]):
        raise Fault("E-INPUT", "Expected a rectangular numeric array.", "bind")
    return (len(value), *child)


def tensor(value, torch, shape=None, dtype=None):
    from .weight_store import PackedTensor
    if isinstance(value,PackedTensor):
        return value.eager(torch,dtype or float_dtype(torch))
    if shape is None:
        shape = input_shape(value)
    data = value["data"] if isinstance(value, dict) else value
    return torch.tensor(data, dtype=dtype or float_dtype(torch), device=execution_device()).reshape(shape)


def check_indices(value):
    if isinstance(value,list):
        for child in value:
            check_indices(child)
    elif type(value) is not int or not -(2**63) <= value < 2**63:
        raise Fault("E-DTYPE","An i64 tensor requires signed 64-bit JSON integers.","bind")


def initialize(path, typ, raw, torch):
    if typ is None or any(not isinstance(d,int) for d in typ):
        raise Fault("E-INIT", f"{path} requires a tensor with concrete declared extents.", "bind")
    if raw in ({"init":"zeros"},{"init":"ones"}):
        if torch is None:
            return raw
        return torch.full(typ,float(raw["init"]=="ones"),dtype=float_dtype(torch),device=execution_device())
    if set(raw) != {"init", "seed"} or raw["init"] != "xavier_uniform":
        raise Fault("E-INIT", f"Unsupported initializer or fields for {path}.", "bind")
    seed = raw["seed"]
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise Fault("E-INIT", f"{path} needs an unsigned 64-bit integer seed.", "bind")
    if len(typ) != 2 or min(typ) == 0:
        raise Fault("E-INIT", f"Xavier initialization needs a nonempty matrix at {path}.", "bind")
    if torch is None:
        return raw
    generator = torch.Generator(device="cpu").manual_seed(seed)
    limit = math.sqrt(6 / sum(typ))
    return torch.empty(typ, dtype=torch.float64, device="cpu").uniform_(-limit, limit, generator=generator).to(dtype=float_dtype(torch),device=execution_device())


def bind(fn, inputs, torch=None, *, parameter_dtypes=None):
    dims, leaves, arguments = {}, {}, []
    def read(path, typ, raw, parameter=False):
        if isinstance(typ, Record):
            if not isinstance(raw,dict) or raw.keys()!=dict(typ.fields).keys():
                raise Fault("E-FIELDS", f"Wrong fields for {path}.", "bind")
            return {name:read(path+"."+name,t,raw[name],True) for name,t in typ.fields}
        if parameter and isinstance(raw,dict) and "init" in raw:
            value = initialize(path, typ, raw, torch)
            leaves[path] = value
            return value
        integer = isinstance(typ,IndexTensor)
        if integer:
            check_indices(raw.get("data") if isinstance(raw,dict) else raw)
        prebound = parameter and torch is not None and isinstance(raw,torch.Tensor)
        if prebound and (raw.dtype!=(parameter_dtypes or {}).get(path,float_dtype(torch)) or str(raw.device)!=execution_device()):
            raise Fault("E-DTYPE","Incompatible bound model parameter.")
        shape = tuple(raw.shape) if prebound else input_shape(raw)
        need = typ or ()
        if len(shape)!=len(need):
            raise Fault("E-SHAPE", f"Wrong rank for {path}.","bind",expected=len(need),actual=len(shape))
        for symbol,actual in zip(need, shape):
            expect = dims.setdefault(symbol,actual) if isinstance(symbol,str) else symbol
            if expect!=actual:
                raise Fault("E-SHAPE",f"Inconsistent dimension in {path}.","bind",expected=expect,actual=actual)
        value = raw if torch is None or prebound else tensor(raw,torch,shape,torch.int64 if integer else float_dtype(torch))
        leaves[path] = value
        return value
    if not isinstance(inputs,dict) or fn.params.keys()!=inputs.keys():
        raise Fault("E-INPUT", "Input keys differ from entry-point parameters.", "bind",
                    expected=list(fn.params),actual=list(inputs) if isinstance(inputs,dict) else type(inputs).__name__)
    try:
        for name, typ in fn.params.items():
            arguments.append(read(name, typ, inputs[name]))
    finally:
        # Break the recursive closure's reference to leaves, including mapped weights.
        del read
    return arguments, leaves


class FiniteChecks:
    """Batch small immutable CPU results for one incremental forward, in execution order."""
    max_elements = 8192
    max_sites = 64

    def __init__(self, torch, reader):
        self.torch = torch
        self.reader = reader
        self.pending = []
        self.elements = 0

    def finite(self, value):
        # aminmax propagates NaNs and both infinities can be found at the extrema.
        lo,hi = self.torch.aminmax(value)
        return math.isfinite(lo.item()) and math.isfinite(hi.item())

    def fault(self, name, ins):
        return Fault("E-NUMERIC","Nonfinite floating-point result.","execute",
                     location=dict(self.reader.location(ins.offset,function=name),definition=name))

    def add(self, value, name, ins):
        size = value.numel()
        if not size:
            return
        if size >= self.max_elements:
            if not self.finite(value):
                self.flush()
                raise self.fault(name,ins)
            return
        if self.elements+size > self.max_elements or len(self.pending)>=self.max_sites:
            self.flush()
        self.pending.append((value,name,ins))
        self.elements += size

    def flush(self):
        if not self.pending:
            return
        sites,self.pending = self.pending,[]
        self.elements = 0
        values = sites[0][0] if len(sites)==1 else self.torch.cat([v.reshape(-1) for v,_,_ in sites])
        if not self.finite(values):
            for value,name,ins in sites:
                if not self.finite(value):
                    raise self.fault(name,ins)


class WeightChecks:
    """Successful checks of trainer-owned tensors, scoped to a single training run."""

    def __init__(self, weights):
        # Tensor keys keep their objects alive. Ephemeral adapter results and inference
        # tensors (which have no mutation counter) take the ordinary checked path.
        self.profile = active.get()
        self.versions = {weight: None for weight in weights if not weight.is_inference()}

    def is_finite(self, weight, torch, *, force=False):
        if weight not in self.versions:
            if self.profile is not None:
                self.profile.weight_scans += 1
            return finite_tensor(weight, torch)
        version = weight._version
        if not force and self.versions[weight] == version:
            if self.profile is not None:
                self.profile.weight_reuses += 1
            return True
        if self.profile is not None:
            self.profile.weight_scans += 1
        if not finite_tensor(weight, torch):
            self.versions[weight] = None
            return False
        self.versions[weight] = version
        return True


def execute(program, fn, args, torch, reader, *, observe=None, test_gradients=None, checks=None, trace=None,
            verify_check=None, dimensions=None, rerun=None, failure_context=None, scores=None, capture=None,
            cache=None, call_path=(), last_only=False, finite_checks=None, weight_checks=None, factorized=None):
    if factorized is not None:
        if cache is not None or last_only:
            raise Fault("E-FACTOR-GATE", "Factorized execution does not support cache or last-position lowering.", "execute")
        if not call_path:
            factorized.validate_root(program,fn,args)
    slots = list(args)
    if capture and len(capture[0])==1 and capture[0][0]<len(args):
        capture[1](args[capture[0][0]])
    constants = cache.constants.setdefault(call_path,{}) if cache is not None else {}
    fixed = cache.fixed[fn.name] if cache is not None else ()
    compact = cache.compact[fn.name] if cache is not None else ()
    lowering = cache.lowering if cache is not None else None
    selected = lowering.sites.get(fn.name) if lowering and cache.single_decode else None
    temps = {} if selected else None
    for ins in fn.code:
        slot = len(slots)
        if slot in constants:
            if trace is not None and not isinstance(constants[slot],dict):
                trace(fn,slot,ins,constants[slot])
            slots.append(constants[slot])
            continue
        values = [slots[i] for i in ins.operands]
        if (last_only and slot == fn.output == len(fn.params)+len(fn.code)-1 and
                ins.op == "matmul" and values[0].ndim == 3):
            values[0] = values[0][:,-1:]
        try:
            if factorized is not None and call_path+(slot,) in factorized.plan.sites:
                result = factorized.project(call_path+(slot,),ins,values)
            elif selected and slot in selected[1]:
                result = lowering.project(torch,fn,slot,values,call_path,constants,temps,selected[0])
            elif slot in compact:
                result = values[0]
            elif cache is not None and ins.op in cache.handlers:
                result = cache.apply(call_path+(len(slots),),ins,values)
            elif ins.op in OPS:
                operator = OPS[ins.op]
                if operator.layout:
                    layout = ins.detail
                    if ins.op == "reshape" and any(isinstance(n,str) for n in layout):
                        if dimensions is None:
                            dimensions = parameter_axes(fn.params.values(), args)
                        layout = tuple(dimensions.get(n,n) for n in layout)
                    result = operator.eager(*values, layout)
                elif operator.score and scores is not None:
                    result = operator.eager(*values,scores=scores)
                else:
                    result = operator.eager(*values)
            elif ins.op == "test:rerun":
                result = rerun(ins)
            elif ins.op.startswith("field:"):
                result = values[0][ins.op[6:]]
            elif ins.op.startswith("constant:"):
                result = torch.tensor(float(ins.op[9:]),dtype=float_dtype(torch),device=execution_device())
            elif ins.op == "literal:tensor":
                result = tensor(ins.detail, torch, dtype=torch.int64 if isinstance(ins.result,IndexTensor) else None)
            elif ins.op == "test:grad":
                result = test_gradients[ins.detail]
            elif ins.op == "test:verify":
                checks.append(verify_check(ins))
                result = values[0]
            elif ins.op == "check:assert":
                from .testing import compare
                check = compare(*values, ins, reader, fn.name, torch)
                if not check["passed"] and failure_context is not None:
                    check.update(failure_context(ins,slots,check))
                if checks is not None:
                    checks.append(check)
                elif not check["passed"]:
                    code = check.pop("code")
                    raise Fault(code, "AXL assertion failed.", "assert", **check)
                result = values[0]
            else:
                child = None
                if capture and len(capture[0])>1 and capture[0][0]==len(slots):
                    child = (capture[0][1:],capture[1])
                result = execute(program,program[ins.op],values,torch,reader,trace=trace,scores=scores,capture=child,
                                 cache=cache,call_path=call_path+(len(slots),) if cache is not None or factorized is not None else (),
                                 finite_checks=finite_checks,weight_checks=weight_checks,factorized=factorized)
            if cache is not None and cache.audit is not None and not isinstance(result,dict) and slot not in fixed:
                cache.audit(call_path,fn,slot,ins,result)
            if trace is not None and not isinstance(result, dict):
                visible = OPS[ins.op].eager(result,ins.detail) if slot in compact else result
                trace(fn, len(slots), ins, visible)
            # Record projections hold existing, validated leaves. Check tensor results here.
            # These operations only rearrange previously checked finite values.
            reuses_checked = cache is not None and (ins.op in program or ins.op in
                ("split_heads","merge_heads","expand_kv_heads","slice_last","transpose"))
            if not reuses_checked and not isinstance(ins.result, Record):
                if finite_checks is not None:
                    finite_checks.add(result,fn.name,ins)
                else:
                    if weight_checks is not None and ins.op.startswith("field:"):
                        finite = weight_checks.is_finite(result, torch)
                    else:
                        finite = finite_tensor(result, torch)
                    if not finite:
                        raise Fault("E-NUMERIC", "Nonfinite floating-point result.","execute")
            if slot in fixed:
                constants[slot] = result
        except Fault as exc:
            if "location" not in exc.data:
                exc.data["location"] = dict(reader.location(ins.offset,function=fn.name), definition=fn.name)
            raise
        if observe is not None:
            observe(len(slots), result)
        if capture and capture[0]==(len(slots),):
            capture[1](result)
        slots.append(result)
    if factorized is not None and not call_path:
        factorized.finish()
    return slots[fn.output]


def select(names,leaves):
    if len(set(names))!=len(names) or set(names)-leaves.keys():
        raise Fault("E-PARAM", "Unknown or duplicate leaf selection.", "bind",
                    expected=list(leaves),actual=names)


def gradients(loss,leaves,selected,torch):
    if loss.requires_grad:
        grads = torch.autograd.grad(loss, [leaves[n] for n in selected], allow_unused=True)
    else:
        grads = (None,)*len(selected)
    result = {n:(g if g is not None else torch.zeros_like(leaves[n])) for n,g in zip(selected,grads)}
    if any(not finite_tensor(g, torch) for g in result.values()):
        raise Fault("E-NUMERIC", "Nonfinite gradient.", "train")
    return result


def train(program, fn, args, leaves, trainable, observe, steps, lr, start, torch, reader,
          *, momentum=0.0, velocity=None, effective_args=None,adamw=None,report_gradients=True,prepare_update=None,lr_scales=None,
          weight_checks=None, observe_loss=None, projection_plan=None, loss_plan=None):
    if fn.result not in (None,()):
        raise Fault("E-LOSS", "Loss must return a scalar or a rank-zero tensor.","train")
    select(trainable,leaves)
    select(observe,leaves)
    selected = list(dict.fromkeys(trainable+observe))
    for name in selected:
        if not leaves[name].is_floating_point():
            raise Fault("E-GRAD-DTYPE",f"Integer leaf {name} has no gradient.","train")
        leaves[name].requires_grad_(True)
    history = []
    def forward(stage):
        inputs = effective_args(fn,args) if effective_args else args
        with phase("forward"):
            if loss_plan:
                return loss_plan.evaluate(program,fn,inputs,leaves,torch,reader,weight_checks=weight_checks,stage=stage)
            factorized = projection_plan.bind(inputs,leaves,torch) if projection_plan is not None else None
            return execute(program,fn,inputs,torch,reader,weight_checks=weight_checks,factorized=factorized)
    for n in range(start+1,start+steps+1):
        loss = forward("training")
        before = loss.item()
        with phase("backward"):
            grads = gradients(loss,leaves,selected,torch)
        with torch.no_grad(), phase("optimizer"):
            update = prepare_update(grads) if prepare_update else grads
            for name in trainable if update else ():
                direction = update[name]
                rate = lr*lr_scales.get(name,1.) if lr_scales else lr
                if adamw is None:
                    if momentum:
                        velocity[name].mul_(momentum).add_(direction)
                        direction = velocity[name]
                    leaves[name].add_(direction,alpha=-rate)
                else:
                    adamw.update(name,leaves[name],direction,n,rate)
                weight = leaves[name]
                finite = (weight_checks.is_finite(weight, torch, force=True) if weight_checks is not None
                          else finite_tensor(weight, torch))
                if not finite:
                    raise Fault("E-NUMERIC", f"Nonfinite optimizer update for {name}.", "train")
        with torch.no_grad():
            after = forward("post_update")
        if observe_loss:
            observe_loss(loss, after)
        record = dict(step=n,loss=before,after=after.item())
        if report_gradients:
            record["gradients"] = {k:g.tolist() for k,g in grads.items()}
        history.append(record)
    return history
