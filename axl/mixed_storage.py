"""Internal CPU mixed-storage prefix: explicit frozen BF16 leaves, FP32 math.

This is not a CLI training mode. The checked prefix is executed by runtime.execute;
loss, checkpoint, export and holdout integration remain separate gates.
"""
import math
from .bounded_loss import BoundedLossPlan
from .factorized_lora import projection_sites, factorized_project
from .ir import Fault
from .recipe import parameter_types
from .runtime import execution_device, float_dtype, tensor, execute
from .weight_store import PackedTensor

def frozen_projection(x, w, tile, torch, stats=None):
    """First-order only; frozen CPU BF16 matrix and FP32 input/output/gradient."""
    from torch.autograd.function import once_differentiable
    if (x.dtype != torch.float32 or w.dtype != torch.bfloat16 or w.requires_grad
            or x.device.type != "cpu" or w.device.type != "cpu"
            or x.ndim < 2 or w.ndim != 2 or x.shape[-1] != w.shape[0]
            or not x.numel() or not w.numel()
            or type(tile) is not int or not 1 <= tile <= w.shape[1]
            or not torch.isfinite(x).all().item()):
        raise ValueError("Invalid frozen BF16 projection operands or tile.")
    if stats is None:
        stats = {}

    def cast(weight, first, phase):
        piece = weight[:,first:first+tile].to(torch.float32)
        if not torch.isfinite(piece).all().item():
            raise ValueError("Nonfinite frozen projection weight.")
        stats["max_cast_elements"] = max(stats.get("max_cast_elements",0),piece.numel())
        key = "tiles_"+phase
        stats[key] = stats.get(key,0)+1
        return piece

    class Projection(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value, weight):
            ctx.save_for_backward(weight)
            out = torch.empty((*value.shape[:-1],weight.shape[1]),dtype=torch.float32)
            for first in range(0,weight.shape[1],tile):
                piece = cast(weight,first,"forward")
                out[...,first:first+tile] = value @ piece
                del piece
            if not torch.isfinite(out).all().item():
                raise ValueError("Nonfinite projection output.")
            return out

        @staticmethod
        @once_differentiable
        def backward(ctx, dy):
            weight, = ctx.saved_tensors
            if not torch.isfinite(dy).all().item():
                raise ValueError("Nonfinite projection gradient.")
            dx = torch.zeros((*dy.shape[:-1],weight.shape[0]),dtype=torch.float32)
            for first in range(0,weight.shape[1],tile):
                piece = cast(weight,first,"backward")
                dx.add_(dy[...,first:first+tile] @ piece.T)
                del piece
            if not torch.isfinite(dx).all().item():
                raise ValueError("Nonfinite input gradient.")
            return dx,None
    return Projection.apply(x,w)

def _frozen(w, t):
    if (w.ndim != 2 or not w.numel() or w.dtype != t.bfloat16
            or w.requires_grad or w.device.type != "cpu"):
        raise ValueError("Expected frozen CPU BF16 table [V,H].")


def _observe(stats, key, tensor):
    stats[key] = max(stats.get(key, 0), tensor.numel())

def gather(w, ids, rows, t, stats=None):
    _frozen(w,t)
    if (ids.ndim != 1 or not ids.numel() or ids.dtype != t.int64
            or ids.device.type != "cpu" or type(rows) is not int or rows <= 0
            or ((ids < 0) | (ids >= len(w))).any().item()):
        raise ValueError("Invalid token IDs or gather tile.")
    if stats is None:
        stats = {}
    out = t.empty((len(ids),w.shape[1]),dtype=t.float32)
    for i in range(0,len(ids),rows):
        selected = w.index_select(0,ids[i:i+rows])
        piece = selected.float()
        if not t.isfinite(piece).all().item():
            raise ValueError("Nonfinite gathered embedding.")
        _observe(stats,"max_gather_elements",piece)
        out[i:i+rows] = piece
        del selected,piece
    return out

def reject(message, **details):
    raise Fault('E-MIXED-STORAGE-GATE',message,'execute',**details)


def flatten(tree, prefix='', *, packed=False):
    if isinstance(tree,PackedTensor):
        if not packed:
            reject('Expected bound tensors, not packed descriptors.',path=prefix)
        yield prefix,tree
    elif isinstance(tree,dict):
        for key,value in tree.items():
            yield from flatten(value,f'{prefix}.{key}' if prefix else key,packed=packed)
    elif packed:
        reject('Expected packed descriptor.',path=prefix)
    else:
        yield prefix,tree


class NativeMixedPlan:
    """Internal checked prefix/projection policy; no public training entry point."""
    def __init__(self,program,loss,adapter,projections,*,projection_tile,gather_rows,trainable=()):
        self.loss_plan=BoundedLossPlan(program,loss,adapter,1)
        self.program=self.loss_plan.prefix_program
        self.fn=self.loss_plan.prefix
        self.adapter=adapter
        self.root=next(iter(self.fn.params))
        self.head=self.root+'.'+self.loss_plan.field
        self.shapes=parameter_types(self.fn)
        projections=tuple(projections)
        if (not projections or len(set(projections))!=len(projections)
                or self.head in projections or tuple(trainable)
                or not set(projections)<=set(self.shapes)):
            reject('Only explicit, unique, frozen non-head matrix leaves are eligible.')
        self.sites=projection_sites(self.program,self.fn.name,
                                    {path:self.shapes[path] for path in projections})
        if len(self.sites)!=len(projections):
            reject('Retained projection must have exactly one checked consumer.')
        self.adapter_sites=projection_sites(self.program,self.fn.name,adapter.shapes)
        # BoundedLossPlan proves sole embedding uses of the tied leaf. Require
        # the one direct lookup, excluding any unrelated embedding instruction.
        self.gather_sites={(i,):ins for i,ins in enumerate(self.fn.code,len(self.fn.params))
                           if ins.op=='embedding'}
        if len(self.gather_sites)!=1 or self.head in adapter.shapes:
            reject('Expected exactly one frozen tied embedding lookup.')
        if type(projection_tile) is not int or projection_tile<=0 or type(gather_rows) is not int or gather_rows<=0:
            reject('Storage tile sizes must be positive integers.')
        self.projection_tile,self.gather_rows=projection_tile,gather_rows
        self.roles={path:('tied-bf16' if path==self.head else
                        'projection-bf16' if path in projections else 'eager-fp32')
                    for path in sorted(self.shapes)}
        self.resident_bytes=sum(math.prod(self.shapes[k])*(4 if v=='eager-fp32' else 2)
                                for k,v in self.roles.items())
        self.signature=dict(mode='mixed-prefix-v1',projections=sorted(projections),
                            projection_tile=projection_tile,gather_rows=gather_rows)

    def _context(self,t):
        if float_dtype(t)!=t.float32 or execution_device()!='cpu':
            reject('Mixed storage requires the explicit CPU f32 execution context.')

    def load(self,base,t,*,retained):
        """Materialize verified packed leaves without first expanding BF16 sources."""
        self._context(t)
        leaves=dict(flatten(base['parameters'],packed=True))
        if leaves.keys()!=self.roles.keys():
            reject('Packed leaves differ from the storage proof.')
        for path,value in leaves.items():
            if (tuple(value['shape'])!=tuple(self.shapes[path]) or
                    (self.roles[path]!='eager-fp32' and value['dtype']!='BF16')):
                reject('Packed shape or retained source dtype differs.',path=path)
        def read(node,path):
            if isinstance(node,PackedTensor):
                dtype=t.bfloat16 if retained and self.roles[path]!='eager-fp32' else t.float32
                return tensor(node,t,dtype=dtype)
            return {k:read(v,f'{path}.{k}' if path else k) for k,v in node.items()}
        result=read(base['parameters'],'')
        self.validate(result,t,retained=retained)
        return result

    def validate(self,tree,t,*,retained):
        self._context(t)
        leaves=dict(flatten(tree))
        if leaves.keys()!=self.roles.keys():
            reject('Bound leaves differ from storage proof.')
        pointers=set()
        for path,value in leaves.items():
            dtype=t.bfloat16 if retained and self.roles[path]!='eager-fp32' else t.float32
            if (not isinstance(value,t.Tensor) or tuple(value.shape)!=tuple(self.shapes[path])
                    or value.dtype!=dtype or value.device.type!='cpu' or value.requires_grad
                    or not value.numel()):
                reject('Incompatible or trainable bound base leaf.',path=path)
            ptr=value.untyped_storage().data_ptr()
            if ptr in pointers:
                reject('Bound frozen leaves alias.',path=path)
            pointers.add(ptr)
        return leaves,pointers

    def bind(self,args,factors,t,stats):
        if len(args)!=2:
            reject('Expected a bound record and token tensor.')
        leaves,pointers=self.validate({self.root:args[0]},t,retained=True)
        tokens=args[1]
        if (not isinstance(tokens,t.Tensor) or tokens.ndim!=2 or not tokens.numel()
                or tokens.dtype!=t.int64 or tokens.device.type!='cpu'
                or tokens.untyped_storage().data_ptr() in pointers):
            reject('Incompatible or aliased token input.')
        pointers.add(tokens.untyped_storage().data_ptr())
        shapes=self.adapter.factor_shapes()
        if set(factors)!=set(shapes):
            reject('Factor paths differ from the proof.')
        for path,value in factors.items():
            if (not isinstance(value,t.Tensor) or tuple(value.shape)!=tuple(shapes[path])
                    or value.dtype!=t.float32 or value.device.type!='cpu'
                    or not t.isfinite(value).all().item()
                    or value.untyped_storage().data_ptr() in pointers):
                reject('Incompatible or aliased factor.',path=path)
            pointers.add(value.untyped_storage().data_ptr())
        return BoundMixedPrefix(self,args,leaves,dict(factors),t,stats)

    def prefix(self,tree,tokens,factors,t,*,retained,stats,reader):
        if not retained:
            reject('Use the ordinary FP32 execution path for the eager control.')
        args=[tree[self.root],tokens]
        bound=self.bind(args,factors,t,stats)
        hidden=execute(self.program,self.fn,args,t,reader,factorized=bound)
        return hidden,len(bound.visited.intersection(self.sites))


class BoundMixedPrefix:
    """Use the existing native checked call-site dispatch, not a second evaluator."""
    def __init__(self,plan,args,leaves,factors,t,stats):
        self.mixed,self.args,self.weights,self.factors,self.t,self.stats=plan,tuple(args),leaves,factors,t,stats
        # Native execute consults plan.sites then calls project. Retained,
        # ordinary LoRA, and tied lookup sites share this one dispatch map.
        self.plan=DispatchSites({**plan.adapter_sites,**plan.sites,
                                 **{k:plan.head for k in plan.gather_sites}})
        self.visited=set()

    def validate_root(self,program,fn,args):
        p=self.mixed
        if (program is not p.program or fn is not p.fn or len(args)!=len(self.args)
                or any(a is not b for a,b in zip(args,self.args))):
            reject('Mixed proof does not match this bound entry.')
        fresh=p.bind(args,self.factors,self.t,self.stats)
        if any(fresh.weights[k] is not value for k,value in self.weights.items()):
            reject('Bound leaves changed after dispatch was proven.')
        self.visited.clear()

    def finish(self):
        if self.visited!=set(self.plan.sites):
            reject('Execution did not visit every proven mixed storage site.')

    def project(self,path,ins,values):
        p,t=self.mixed,self.t
        target=self.plan.sites[path]
        if path in self.visited or len(values)!=2 or values[1] is not self.weights[target]:
            reject('Bound operand differs from proof.',path=target)
        self.visited.add(path)
        x,w=values
        try:
            if path in p.gather_sites:
                if ins.op!='embedding' or x.dtype!=t.int64:
                    reject('Expected checked tied lookup.')
                return gather(w,x.reshape(-1),p.gather_rows,t,self.stats.setdefault(target,{})).reshape(*x.shape,w.shape[1])
            if ins.op!='matmul' or x.dtype!=t.float32:
                reject('Expected checked FP32 projection.')
            if path in p.sites:
                base=frozen_projection(x,w,min(p.projection_tile,w.shape[1]),t,self.stats.setdefault(target,{}))
                if target in p.adapter.shapes:
                    base=base+(p.adapter.alpha/p.adapter.rank)*((x@self.factors[target+'.A'])@self.factors[target+'.B'])
                return base
            return factorized_project(x,w,self.factors[target+'.A'],self.factors[target+'.B'],p.adapter.alpha/p.adapter.rank)
        except ValueError as exc:
            reject(str(exc),path=target)


class DispatchSites:
    def __init__(self,sites):
        self.sites=sites
