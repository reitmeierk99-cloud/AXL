"""Restricted, opt-in eager LoRA projection lowering. No CUDA or cache path."""
from .ir import Fault


def projection_sites(program, entry, targets):
    """Return exact call-site paths for declared weight leaves used only as RHS.

    Track relative record leaf paths across projections and calls, including
    compiler-expanded stacks. Reject return/transpose/other uses, not merely
    the first observed matmul. This is a static declaration check, not a
    runtime alias or cache proof.
    """
    from axl.recipe import parameter_types
    declared = parameter_types(program[entry])
    sites = {}
    seen = set()

    def reject(reason, **details):
        raise Fault("E-FACTOR-GATE", reason, "check", **details)

    for name, shape in targets.items():
        if name not in declared or tuple(declared[name]) != tuple(shape) or len(shape) != 2:
            reject("Target is not a declared matrix leaf.", target=name)

    def visit(name, incoming, path, ancestors):
        if name in ancestors:
            reject("Recursive call is not supported.", function=name)
        fn = program[name]
        slots = list(incoming)
        for ins in fn.code:
            slot = len(slots)
            values = [slots[i] for i in ins.operands]
            result = {}
            if ins.op.startswith("field:"):
                field = ins.op[6:]
                result = {relative[1:]: target for relative, target in values[0].items()
                          if relative and relative[0] == field}
                if () in values[0]:
                    reject("Matrix used as a record.", function=name, slot=slot)
            elif ins.op in program:
                if any(values):
                    visit(ins.op, values, path+(slot,), (*ancestors,name))
            elif any(values):
                if (ins.op != "matmul" or len(values) != 2 or values[0]
                        or set(values[1]) != {()}):
                    reject("Target has a non-projection use.", function=name,
                           slot=slot, operation=ins.op)
                target = values[1][()]
                sites[path+(slot,)] = target
                seen.add(target)
            slots.append(result)
        if slots[fn.output]:
            reject("Target escapes from function.", function=name)

    root = []
    for name in program[entry].params:
        root.append({tuple(target.split(".")[1:]):target for target in targets
                     if target.split(".")[0] == name})
    visit(entry,root,(),())
    if seen != set(targets):
        reject("Some target leaves have no proven projection use.", missing=sorted(set(targets)-seen))
    return sites


def factorized_project(x,w,a,b,scale):
    return (x @ w) + scale * ((x @ a) @ b)


MODE = "factorized-v1"


def reject(message, **details):
    raise Fault("E-FACTOR-GATE", message, "execute", **details)


class FactorizedPlan:
    """Proof for one compiled entry. Bind fresh runtime values before each call."""
    def __init__(self, program, fn, adapter):
        self.program, self.fn, self.adapter = program, fn, adapter
        if program.get(fn.name) is not fn:
            reject("Projection entry does not belong to the checked graph.")
        self.sites = projection_sites(program, fn.name, adapter.shapes)

    def bind(self, args, factors, torch):
        from .runtime import execution_device, float_dtype
        dtype, device = float_dtype(torch), execution_device()
        leaves = {}
        def flatten(path, value):
            if isinstance(value, dict):
                for key, child in value.items():
                    flatten(path+"."+key, child)
            else:
                leaves[path] = value
        for name, value in zip(self.fn.params, args, strict=True):
            flatten(name, value)
        shapes = self.adapter.factor_shapes()
        if set(factors) != set(shapes):
            reject("Factor paths differ from the proven adapter.")
        weights = {}
        storage = {}
        # The packed importer uses independent, non-overlapping leaves. Reject
        # shared storage with a selected weight/factor rather than assume aliases.
        for name, value in leaves.items():
            if isinstance(value, torch.Tensor) and value.numel():
                key = value.untyped_storage().data_ptr()
                storage.setdefault(key, []).append(name)
        for name, shape in self.adapter.shapes.items():
            value = leaves.get(name)
            if (not isinstance(value,torch.Tensor) or tuple(value.shape)!=shape
                    or value.dtype!=dtype or str(value.device)!=device or value.requires_grad
                    or len(storage.get(value.untyped_storage().data_ptr(), ()))!=1):
                reject("Incompatible or aliased frozen projection weight.", target=name)
            weights[name] = value
        for name, shape in shapes.items():
            value = factors[name]
            if (not isinstance(value,torch.Tensor) or tuple(value.shape)!=shape
                    or value.dtype!=dtype or str(value.device)!=device
                    or not torch.isfinite(value).all().item()):
                reject("Incompatible or nonfinite projection factor.", factor=name)
            key = value.untyped_storage().data_ptr()
            if key in storage:
                reject("Projection factor aliases another bound tensor.", factor=name)
            storage[key] = [name]
        return BoundProjections(self, args, weights, dict(factors))


class BoundProjections:
    def __init__(self, plan, args, weights, factors):
        self.plan, self.args = plan, tuple(args)
        self.weights, self.factors = weights, factors
        self.visited = set()

    def validate_root(self, program, fn, args):
        if (program is not self.plan.program or fn is not self.plan.fn
                or len(args)!=len(self.args)
                or any(a is not b for a,b in zip(args,self.args))):
            reject("Projection proof does not match this bound entry.")
        self.visited.clear()

    def finish(self):
        if self.visited != set(self.plan.sites):
            reject("Execution did not visit every proven projection site.")

    def project(self, path, ins, values):
        target = self.plan.sites[path]
        if path in self.visited:
            reject("Projection site visited more than once.",target=target)
        self.visited.add(path)
        if (ins.op!="matmul" or len(values)!=2 or values[1] is not self.weights[target]):
            reject("Projection operand differs from the proven weight.", target=target)
        x,w = values
        a,b = self.factors[target+".A"],self.factors[target+".B"]
        return factorized_project(x,w,a,b,self.plan.adapter.alpha/self.plan.adapter.rank)
