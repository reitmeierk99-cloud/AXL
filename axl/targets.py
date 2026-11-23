"""Training requirements derived from the checked loss graph, independent of dataset files."""
import json
import math
import platform
from pathlib import Path

from .ir import Fault, IndexTensor, OPS, Record
from .recipe import parameter_types, selection
from .training_controls import choose_recipe

CPU = "torch-cpu"


def doctor():
    from .runtime import load_torch
    report = dict(backend=CPU, device="cpu", python=platform.python_version(),
                  advertised=["f32", "f64"], probes={}, passed=False)
    try:
        torch = load_torch()
    except (Fault, ImportError, OSError, RuntimeError) as exc:
        return dict(report, error=str(exc), remedy="Install the project CPU runtime using the setup instructions.")
    report["torch"] = str(torch.__version__)
    for precision, dtype in (("f32", torch.float32), ("f64", torch.float64)):
        try:
            w = torch.tensor([[0.]], dtype=dtype, device="cpu", requires_grad=True)
            x = torch.tensor([[2.]], dtype=dtype, device="cpu")
            loss = ((x @ w - 1) ** 2).mean()
            grad, = torch.autograd.grad(loss, [w])
            with torch.no_grad():
                w.add_(grad, alpha=-0.25)
            report["probes"][precision] = dict(device=str(w.device), gradient=grad.item(),
                                                updated_weight=w.item(), passed=w.item()==1 and grad.item()==-4)
        except (RuntimeError, ValueError, OSError) as exc:
            report["probes"][precision] = dict(passed=False, error=str(exc))
    report["passed"] = all(row["passed"] for row in report["probes"].values())
    return report


def read_target(value):
    if value is None or value == CPU:
        return CPU, set()
    path = Path(value)
    if path.suffix.lower() != ".json":
        return value, set()
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if (not isinstance(raw, dict) or set(raw) - {"backend","without"} or
            not isinstance(raw.get("backend"), str) or not isinstance(raw.get("without", []), list)):
        raise Fault("E-TARGET","Expected a target with backend and optional without array.")
    valid = {f"{phase}:{op}" for phase in ("forward","backward") for op in OPS}
    valid.update({"optimizer:adamw","optimizer:sgd","optimizer:momentum","precision:f32","precision:f64"})
    excluded = raw.get("without", [])
    if any(not isinstance(x,str) or x not in valid for x in excluded):
        raise Fault("E-TARGET","Unknown capability restriction.",actual=excluded)
    return raw["backend"], set(excluded)


def requirements(reader, fn, active, adapter):
    # Values carry the most recent differentiable node, or a nested parameter record.
    # Only ancestors of the loss participate in backward. Eager forward evaluates every slot.
    nodes = []
    forward = {}
    def operation(op, inputs, location):
        forward.setdefault(op, location)
        parents = tuple(i for i in inputs if i is not None)
        if not parents:
            return None
        nodes.append((op, parents, location))
        return len(nodes)-1

    def argument(path, typ):
        if isinstance(typ, Record):
            return {k:argument(path+"."+k,t) for k,t in typ.fields}
        if adapter and path in adapter.shapes:
            location = dict(adapter.location or {}, adapter_target=path)
            trainable_factor = any(path+"."+suffix in active for suffix in ("A","B"))
            delta = operation("matmul", [-1 if trainable_factor else None], location)
            return operation("add", [operation("mul",[delta],location)], location)
        return -1 if path in active else None

    def walk(func, args):
        slots = list(args)
        for ins in func.code:
            op = ins.op
            values = [slots[i] for i in ins.operands]
            if op.startswith("field:"):
                result = values[0][op[6:]]
            elif op in reader.functions:
                result = walk(reader.functions[op], values)
            elif op in OPS:
                loc = dict(reader.location(ins.offset,function=func.name),definition=func.name)
                operands = [] if (OPS[op].score or isinstance(ins.result,IndexTensor)) else [
                    v for i,v in enumerate(values) if i not in OPS[op].index_operands]
                result = operation(op, operands, loc)
            elif op == "check:assert":
                result = values[0]
            else:
                result = None
            slots.append(result)
        return slots[func.output]

    output = walk(fn, [argument(name,typ) for name,typ in fn.params.items()])
    backward = {}
    live = {output}
    for i in reversed(range(len(nodes))):
        if i in live:
            op, parents, loc = nodes[i]
            backward.setdefault(op, loc)
            live.update(parents)
    return forward, backward


def target_plan(opt, reader):
    name, recipe = choose_recipe(opt.recipe, reader)
    backend, excluded = read_target(opt.target)
    fn = reader.functions[recipe.loss]
    adapter = reader.adapters.get(recipe.adapter)
    base = parameter_types(fn)
    names = list(recipe.trainable) if adapter else selection(fn,recipe.trainable,recipe.exclude)["trainable"]
    forward, backward = requirements(reader, fn, set(names), adapter)
    offsets = reader.recipe_offsets[name]
    def location(field):
        return dict(reader.location(offsets.get(field, offsets["declaration"])), definition=name)
    if backend == "stdlib-cpu":
        from .portable import OPS as portable_ops
        visited = set()
        def inspect(func):
            if func.name in visited:
                return
            visited.add(func.name)
            for ins in func.code:
                if ins.op in reader.functions:
                    inspect(reader.functions[ins.op])
                elif not ins.op.startswith(("field:","constant:")) and ins.op not in portable_ops:
                    forward.setdefault(ins.op,dict(reader.location(ins.offset,function=func.name),definition=func.name))
        for entry in (recipe.loss,recipe.metric):
            if entry:
                inspect(reader.functions[entry])
    if recipe.metric:
        metric_ops, _ = requirements(reader, reader.functions[recipe.metric], set(), None)
        for op, loc in metric_ops.items():
            forward.setdefault(op, loc)
    optimizer = "momentum" if recipe.optimizer=="sgd" and recipe.momentum else recipe.optimizer
    required = {"precision:"+reader.precision:reader.location(reader.precision_offset)}
    for phase, ops in (("forward",forward),("backward",backward)):
        required.update({phase+":"+op:loc for op,loc in ops.items()})
    required["optimizer:"+optimizer] = location("momentum" if optimizer=="momentum" else "optimizer")
    unknown = backend not in (CPU,"stdlib-cpu")
    blockers = []
    if unknown:
        blockers.append(dict(code="E-BACKEND",backend=backend,available=[CPU,"stdlib-cpu"]))
    else:
        from .portable import OPS as portable_ops
        for capability, loc in required.items():
            phase, feature = capability.split(":", 1)
            unsupported = backend == "stdlib-cpu" and (
                (phase in ("forward","backward") and feature not in portable_ops) or
                (phase == "precision" and feature != "f64") or
                (phase == "optimizer" and feature not in ("sgd","adamw")))
            if unsupported or capability in excluded:
                blockers.append(dict(code="E-CAPABILITY",capability=capability,location=loc,
                                     alternative="Select the unrestricted torch-cpu target."))
        if backend == "stdlib-cpu":
            for field, enabled in (("corpus",not recipe.dataset),("adapter",recipe.adapter),
                    ("from_weights",recipe.from_weights),("from_model",recipe.from_model),
                    ("accumulate",recipe.accumulate!=1),("clip_norm",recipe.clip_norm is not None),
                    ("warmup",recipe.warmup),("decay_to",recipe.decay_to is not None)):
                if enabled:
                    blockers.append(dict(code="E-CAPABILITY",capability="recipe:"+field,location=location(field)))
    problem = blockers[0] if blockers else None
    shapes = dict(base)
    if adapter:
        shapes.update(adapter.factor_shapes())
    concrete = all(all(isinstance(d,int) for d in (t or ())) for t in shapes.values())
    weight_bytes = None
    if concrete:
        float_bytes = 8 if reader.precision=="f64" else 4
        weight_bytes = sum(math.prod(t or ()) * (8 if isinstance(t,IndexTensor) else float_bytes)
                           for t in shapes.values())
    return dict(recipe=name,backend=backend,precision=reader.precision, passed=problem is None,
                status="blocked" if problem else "planned",blocker=problem,blockers=blockers,requirements=list(required),
                trainable=names,frozen=sorted(shapes.keys()-set(names)),
                fallback="cpu" if reader.requested_device!="cpu" and not unknown else None,
                source_device=reader.requested_device,estimated_parameter_bytes=weight_bytes,
                peak_training_bytes=None)

