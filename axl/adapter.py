"""CPU f64 low-rank updates to concrete model matrices."""
from dataclasses import dataclass
import math

from .cli import digest
from .ir import Fault
from .recipe import parameter_types


@dataclass(frozen=True)
class Adapter:
    entry: str
    rank: int
    alpha: float
    shapes: dict
    location: dict | None = None

    def contract(self):
        return dict(entry=self.entry, rank=self.rank, alpha=self.alpha,
                    targets={p:list(shape) for p,shape in self.shapes.items()})

    def factor_shapes(self):
        return {path+"."+key: shape for path,(rows,cols) in self.shapes.items()
                for key,shape in (("A",(rows,self.rank)), ("B",(self.rank,cols)))}

    def describe(self):
        factors = self.factor_shapes()
        return dict(self.contract(), factors=factors, scale=self.alpha/self.rank,
                    trainable_count=sum(math.prod(s) for s in factors.values()))

    def storage(self, precision, types):
        """Count explicit matrix storage, not allocator or training peak memory."""
        width = {"f32": 4, "f64": 8}[precision]
        targets = {
            path: dict(shape=list(shape), factor_bytes=width*self.rank*sum(shape),
                       dense_effective_bytes=width*math.prod(shape))
            for path, shape in self.shapes.items()
        }
        return dict(
            precision=precision, bytes_per_element=width,
            base_weight_bytes=width*sum(math.prod(shape) for shape in types.values()),
            factor_weight_bytes=sum(row["factor_bytes"] for row in targets.values()),
            dense_effective_weight_bytes=sum(row["dense_effective_bytes"] for row in targets.values()),
            largest_dense_delta_bytes=max(row["dense_effective_bytes"] for row in targets.values()),
            targets=targets, peak_memory_verified=False, device_fit_verified=False)

    def initialize(self, seed, torch):
        from .runtime import float_dtype
        rng = torch.Generator(device="cpu").manual_seed(seed)
        factors = {}
        for path,shape in self.factor_shapes().items():
            value = torch.zeros(shape,dtype=torch.float64,device="cpu")
            if path.endswith(".A"):
                bound = 1 / math.sqrt(shape[0])
                value.uniform_(-bound,bound,generator=rng)
            factors[path] = value.to(float_dtype(torch))
        return factors

    def apply(self, fn, args, factors):
        # Copy only the record branches bearing an update. Base tensors remain immutable.
        values = dict(zip(fn.params,args,strict=True))
        for path in self.shapes:
            node = values
            *prefix, leaf = path.split(".")
            for field in prefix:
                node[field] = dict(node[field])
                node = node[field]
            delta = factors[path+".A"] @ factors[path+".B"]
            node[leaf] = node[leaf] + (self.alpha / self.rank) * delta
        return list(values.values())


def parse_adapter(reader):
    from .testing import number
    location = reader.location()
    name = reader.name()
    if name in reader.adapters:
        raise Fault("E-ADAPTER","Duplicate adapter declaration.",actual=name)
    reader.take("for")
    entry = reader.name()
    reader.take(".")
    reader.take("forward")
    entry += ".forward"
    if entry not in reader.functions:
        raise Fault("E-ADAPTER","Declare the model before the adapter.",actual=entry)
    types = parameter_types(reader.functions[entry])
    reader.take("{")
    reader.take("lora")
    reader.take("[")
    shapes = {}
    while True:
        path = reader.name()
        while reader.accept("."):
            path += "."+reader.name()
        typ = types.get(path)
        if (path in shapes or not isinstance(typ,tuple) or len(typ)!=2 or
                any(not isinstance(d,int) or d<=0 for d in typ)):
            raise Fault("E-ADAPTER","Select distinct concrete f64 parameter matrices.",target=path)
        shapes[path] = tuple(map(int,typ))
        if not reader.accept(","):
            break
    reader.take("]")
    reader.take("rank")
    if not reader.token.isascii() or not reader.token.isdigit():
        raise Fault("E-ADAPTER","Expected a positive integer rank.")
    rank = int(reader.token)
    reader.i += 1
    reader.take("alpha")
    alpha = number(reader)
    reader.take("}")
    if not 1<=rank<=min(min(s) for s in shapes.values()) or alpha<=0:
        raise Fault("E-ADAPTER","Choose a rank within every matrix extent and a positive finite alpha.")
    reader.adapters[name] = Adapter(entry,rank,alpha,shapes,dict(location,definition=name))


def attach(payload, base, reader, fn, args, torch, env):
    from .dataset import model_roots, validate_saved
    from .runtime import tensor
    if payload.get("base_digest") != digest(base):
        from .weight_store import bound_base_key
        if not payload.get("base_content_sha256") or payload["base_content_sha256"]!=bound_base_key(base,dict(zip(fn.params,args)),torch):
            raise Fault("E-ADAPTER-BASE","Adapter belongs to a different base model.")
    name = payload.get("name")
    plan = reader.adapters.get(name) if isinstance(name,str) else None
    if (plan is None or payload.get("contract")!=plan.contract() or payload.get("environment")!=env
            or model_roots(reader.functions[plan.entry])!=model_roots(fn)
            or type(payload.get("step")) is not int or payload["step"]<0):
        raise Fault("E-ADAPTER","Saved adapter and declared contract are incompatible.")
    validate_saved(base,reader,reader.functions[plan.entry],env)
    raw = payload.get("factors")
    shapes = plan.factor_shapes()
    if not isinstance(raw,dict) or raw.keys()!=shapes.keys():
        raise Fault("E-ADAPTER","Saved factor paths differ from declaration.")
    factors = {}
    for path,shape in shapes.items():
        value = tensor(raw[path],torch)
        if tuple(value.shape)!=shape:
            raise Fault("E-ADAPTER","Saved factor shape differs from declaration.",target=path)
        factors[path] = value
    with torch.no_grad():
        return plan.apply(fn,args,factors)
