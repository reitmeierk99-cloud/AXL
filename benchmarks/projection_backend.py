"""Experimental CPU decode lowering scoped to the calling benchmark."""
from contextlib import contextmanager
from time import perf_counter
from unittest.mock import patch

from axl.decode import DecodeSession
from axl import runtime
from axl.gate_plan import GatePlan as Pattern


class GatePlan(Pattern):
    def run(self, fn, x, constants, checks, packed=None):
        gate,up,down = (constants[s] for s in (self.gate_slot,self.up_slot,self.down_slot))
        if packed is None:
            a = x @ gate
        else:
            a,b = (x @ packed).split((gate.shape[1],up.shape[1]),dim=-1)
        checks.add(a,fn.name,fn.code[1])
        activated = a*a.sigmoid()
        checks.add(activated,fn.name,fn.code[2])
        if packed is None:
            b = x @ up
        checks.add(b,fn.name,fn.code[4])
        product = activated*b
        checks.add(product,fn.name,fn.code[5])
        out = product @ down
        checks.add(out,fn.name,fn.code[7])
        return out


def projection_session(program,fn,args,torch,reader,mode):
    session = DecodeSession(program,fn,args,torch,reader,"incremental")
    cache = session.cache
    cache.gate_plans = {}
    cache.packed_gates = {}
    cache.pack_seconds = 0.
    cache.pack_projections = mode=="packed"
    if mode in ("separate","packed"):
        cache.gate_plans = {name:p for name,f in program.items()
                            if (p:=GatePlan.match(f)) and name in cache.fixed
                            and {p.gate_slot,p.up_slot,p.down_slot}<=cache.fixed[name]}
    elif mode!="ordinary":
        raise ValueError(mode)
    return session


@contextmanager
def experiment():
    ordinary = runtime.execute
    def execute(program,fn,args,torch,reader,**kw):
        cache = kw.get("cache")
        checks = kw.get("finite_checks")
        if (checks is not None and cache is not None and cache.position and kw.get("trace") is None
                and not kw.get("last_only") and (plan:=getattr(cache,"gate_plans",{}).get(fn.name))
                and args[plan.source_slot].shape[:2]==(1,1)):
            path = kw["call_path"]
            constants = cache.constants[path]
            packed = None
            if cache.pack_projections:
                packed = cache.packed_gates.get(path)
                if packed is None:
                    start = perf_counter()
                    packed = torch.cat((constants[plan.gate_slot],constants[plan.up_slot]),dim=1)
                    cache.pack_seconds += perf_counter()-start
                    cache.packed_gates[path] = packed
            return plan.run(fn,args[plan.source_slot],constants,checks,packed)
        return ordinary(program,fn,args,torch,reader,**kw)
    with patch.object(runtime,"execute",execute):
        yield
