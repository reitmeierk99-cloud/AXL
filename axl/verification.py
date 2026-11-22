"""Compare a concrete eager execution against the independent reference interpreter."""
from fractions import Fraction
from dataclasses import dataclass
import math

from .dataset import bind_model_inputs, read_json
from .identity import Graph
from .ir import Fault
from .reference import Array, Dual, coordinates, evaluate
from .runtime import bind, execute, tensor


@dataclass(frozen=True)
class Tolerances:
    atol: float = 1e-10
    rtol: float = 1e-9
    fd_atol: float = 1e-7
    fd_rtol: float = 1e-5
    h: float = 1e-5


def require_close(expected, actual, atol, rtol, site, index, check):
    if math.isfinite(expected) and math.isfinite(actual):
        delta, bound = abs(actual-expected), atol + rtol*abs(expected)
        if math.isfinite(delta) or math.isfinite(bound):
            if delta <= bound:
                return
        elif abs(Fraction(actual)-Fraction(expected)) <= Fraction(atol)+Fraction(rtol)*abs(Fraction(expected)):
            return
    def printable(value):
        return value if math.isfinite(value) else str(value)
    raise Fault("E-VERIFY", f"{check} comparison failed.", "verify", check=check, **site, index=index,
                expected=printable(expected), actual=printable(actual), atol=atol, rtol=rtol)


def directions(raw, leaves, torch):
    if not isinstance(raw, dict) or set(raw)-leaves.keys():
        raise Fault("E-DIRECTION", "Supply an object keyed by numeric input or parameter paths.", "verify",
                    expected=list(leaves))
    result = {}
    for name, item in raw.items():
        if not leaves[name].is_floating_point():
            raise Fault("E-GRAD-DTYPE",f"Integer leaf {name} has no gradient.","verify")
        value = tensor(item, torch)
        if value.shape != leaves[name].shape:
            raise Fault("E-DIRECTION", f"Direction shape differs for {name}.", "verify",
                        expected=list(leaves[name].shape), actual=list(value.shape))
        result[name] = value
    if not any(v.any().item() for v in result.values()):
        raise Fault("E-DIRECTION", "Specify at least one nonzero direction component.", "verify")
    return result


def verify(opt, reader, program, torch, env):
    from .cli import digest
    for n in ("atol", "rtol", "fd_atol", "fd_rtol", "h"):
        v = getattr(opt, n)
        if not math.isfinite(v) or v < 0 or (n == "h" and v == 0):
            raise Fault("E-TOLERANCE", f"Invalid {n}.", "verify")
    fn = program[opt.entry]
    if opt.direction and fn.result not in (None, ()):
        raise Fault("E-DIRECTION", "Use a scalar loss or rank-zero entry with --direction.", "verify")
    step = None
    inputs = read_json(opt.inputs)
    evidence = dict(inputs_digest=digest(inputs))
    if opt.model:
        args, leaves, step = bind_model_inputs(opt.model, inputs, reader, fn, torch, env, evidence=evidence)
    else:
        from .authoring import initialized_inputs
        args, leaves = bind(fn, initialized_inputs(reader,fn,inputs), torch)
    direction = {}
    if opt.direction:
        raw = read_json(opt.direction)
        direction = directions(raw, leaves, torch)
        evidence["direction_digest"] = digest(raw)
    result = verify_bound(reader, program, fn, args, leaves, direction, torch, opt)
    return dict(format="axl-verify-1", entry=fn.name, entry_id=Graph(reader).entries[fn.name],
                source_digest=reader.source_digest(), model_step=step, environment=env, **evidence, **result)


def verify_bound(reader, program, fn, args, leaves, direction, torch, opt):
    for key in direction:
        leaves[key].requires_grad_(True)

    def reference_inputs(name, value, shift):
        if isinstance(value, dict):
            return {k: reference_inputs(name+"."+k, v, shift) for k,v in value.items()}
        flat = value.detach().reshape(-1).tolist()
        if not value.is_floating_point():
            return Array(tuple(value.shape),tuple(Dual(v) for v in flat))
        tangents = direction[name].reshape(-1).tolist() if name in direction else [0.0]*len(flat)
        return Array(tuple(value.shape), tuple(Dual(v+shift*d,d) for v,d in zip(flat,tangents)))

    def reference_run(shift, trace, branches):
        inputs = [reference_inputs(k,v,shift) for k,v in zip(fn.params,args)]
        return evaluate(program, fn, inputs, reader, trace=trace, branches=branches)

    reference_trace, branches = [], []
    expected = reference_run(0., reference_trace, branches)
    observed = []
    def site(name, slot, op, offset):
        return dict(definition=name, slot=slot, op=op, location=dict(reader.location(offset,function=name), definition=name))

    def compare(value, ref, where):
        if tuple(value.shape) != ref.shape:
            raise Fault("E-VERIFY", "Intermediate shapes differ.", "verify", **where, check="shape",
                        expected=list(ref.shape), actual=list(value.shape), index=None)
        for i,(a,b) in enumerate(zip(value.detach().reshape(-1).tolist(), ref.data, strict=True)):
            atol,rtol = (opt.atol,opt.rtol) if value.is_floating_point() else (0,0)
            require_close(b.value, a, atol, rtol, where, coordinates(i, ref.shape), "forward")

    def collect(frame, slot, ins, value):
        name, index, instruction, ref = reference_trace[len(observed)]
        where = site(frame.name, slot, ins.op, ins.offset)
        if (name, index, instruction) != (frame.name, slot, ins):
            raise Fault("E-VERIFY", "Interpreters visited different instructions.", "verify", **where)
        compare(value, ref, where)
        observed.append((where, value, ref))

    scores = []
    out = execute(program, fn, args, torch, reader, trace=collect,scores=scores)
    owner = reader.owners.get(fn.name,reader)
    return_site = site(fn.name, fn.output, "return", owner.targets["return:"+fn.name][0])
    compare(out, expected, return_site)
    report = dict(status="passed", checked_intermediates=len(observed), result=out.detach().tolist(),
                  shape=list(out.shape), tolerances=dict(atol=opt.atol, rtol=opt.rtol))
    if scores:
        report["scores"] = scores
    if not direction:
        return report

    def projection(scalar):
        if not scalar.requires_grad:
            return 0.
        grads = torch.autograd.grad(scalar, [leaves[k] for k in direction], allow_unused=True, retain_graph=True)
        return sum((g*vector).sum().item() for g,vector in zip(grads,direction.values()) if g is not None)

    forward = expected.data[0].tangent
    reverse = projection(out)
    try:
        require_close(forward, reverse, opt.atol, opt.rtol, return_site, [], "directional_derivative")
    except Fault:
        # Only pay for component-by-component reverse sweeps when the loss disagrees.
        for where, value, ref in observed:
            for i,scalar in enumerate(value.reshape(-1).unbind()):
                require_close(ref.data[i].tangent, projection(scalar), opt.atol, opt.rtol, where,
                              coordinates(i, ref.shape), "directional_derivative")
        raise
    minus_branches, plus_branches = [], []
    minus = reference_run(-opt.h, None, minus_branches).data[0].value
    plus = reference_run(opt.h, None, plus_branches).data[0].value
    if branches != minus_branches or branches != plus_branches or any(0 in b for b in branches):
            raise Fault("E-NONSMOOTH", "Central difference touches or crosses an operator decision boundary. Change the fixture or h.",
                    "verify", entry=fn.name, h=opt.h)
    central = (plus-minus)/(2*opt.h)
    require_close(forward, central, opt.fd_atol, opt.fd_rtol, return_site, [], "finite_difference")
    report["derivative"] = dict(direction_paths=list(direction), reference_forward=forward, eager_reverse=reverse,
                                central_difference=central, h=opt.h, fd_atol=opt.fd_atol, fd_rtol=opt.fd_rtol)
    return report


def render(report):
    lines = [f"PASS {report['entry']} on CPU f64 ({report['checked_intermediates']} intermediate values checked)",
             f"Result: {report['result']}"]
    if "derivative" in report:
        d = report["derivative"]
        lines.append(f"Directional derivative: reference {d['reference_forward']:.12g}, "
                     f"PyTorch {d['eager_reverse']:.12g}, central difference {d['central_difference']:.12g}")
    return "\n".join(lines)
