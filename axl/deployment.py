"""Request-local CPU lowering of explicitly selected AXL projections."""
from .ir import Fault
from .testing import string
from .weight_formats import Matrix


def parse_deployment(reader):
    name = reader.name()
    spec = {"checks":"grouped","decode":{}}
    reader.take("{")
    seen = False
    while not reader.accept("}"):
        key = reader.name()
        if key=="checks" and not seen:
            spec[key] = reader.name()
            seen = True
            if spec[key] not in ("grouped","immediate"):
                raise Fault("E-DEPLOY","Choose grouped or immediate checks.")
        elif key=="decode":
            component = string(reader)
            mode = reader.name()
            if component in spec[key] or mode not in ("bf16","int8","dynamic","packed","native"):
                raise Fault("E-DEPLOY","Duplicate component or unknown decode kernel.",component=component)
            spec[key][component] = mode
        else:
            raise Fault("E-DEPLOY","Unknown or repeated deployment setting.",setting=key)
    if name in reader.deployments:
        raise Fault("E-DEPLOY","Duplicate deployment.",name=name)
    reader.deployments[name] = spec


class Lowering:
    def __init__(self,spec,program,cache):
        self.spec = spec
        self.sites = {}
        self.packed = {}
        self.bank = {}
        self.nbytes = 0
        cache.grouped_checks = spec["checks"]=="grouped"
        for name,mode in spec["decode"].items():
            if name not in cache.fixed:
                raise Fault("E-DEPLOY","Component is unreachable from entry.",component=name)
            fn = program[name]
            sites = {i for i,ins in enumerate(fn.code,len(fn.params)) if ins.op=="matmul"
                     and ins.operands[1] in cache.fixed[name]}
            if not sites:
                raise Fault("E-DEPLOY","Component has no fixed matrix projection.",component=name)
            if mode=="packed":
                from .gate_plan import GatePlan
                plan = GatePlan.match(fn)
                if plan is None:
                    raise Fault("E-DEPLOY","Packed mode requires the typed gate/up feed-forward pattern.",component=name)
                self.packed[name] = plan
            if mode=="dynamic":
                import torch
                if torch.backends.quantized.engine=="none":
                    raise Fault("E-DEPLOY","No dynamic INT8 engine on this CPU build.")
            if mode!="native":
                self.sites[name] = (mode,sites)

    def project(self,torch,fn,slot,values,path,constants,temps,mode):
        x,w = values
        key = (*path,slot)
        if mode=="packed":
            plan = self.packed[fn.name]
            if slot==plan.up_slot+1:
                return temps.pop(slot)
            if slot!=plan.gate_slot+1:
                return x@w
            if key not in self.bank:
                weight = torch.cat((w,constants[plan.up_slot]),dim=1)
                self.bank[key] = weight
                self.nbytes += weight.nbytes
            y = x@self.bank[key]
            a,b = y.split((w.shape[1],y.shape[-1]-w.shape[1]),-1)
            temps[plan.up_slot+1] = b
            return a
        if key not in self.bank:
            if not torch.isfinite(w.float()).all():
                raise Fault("E-DEPLOY","Weight exceeds compact kernel conversion range.")
            m = Matrix(torch,*w.shape,mode)
            m.put(0,w.T.float())
            m.finish()
            self.bank[key] = m
            self.nbytes += m.nbytes
        narrow = x.float()
        if x.dtype==torch.float64 and not torch.isfinite(narrow).all():
            raise Fault("E-DEPLOY","Activation exceeds compact kernel conversion range.")
        return self.bank[key](narrow).to(x.dtype)
