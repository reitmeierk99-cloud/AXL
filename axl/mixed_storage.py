"""Internal CPU mixed-storage prefix: explicit frozen BF16 leaves, FP32 math.

This is not a CLI training mode. The checked prefix is executed by runtime.execute;
the checked tied loss is opt-in; checkpoint, export and holdout remain separate gates.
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

def _tied_reduce(x,w,y,mask,rows,vocab_tile,t,stats=None,*,eval_sum=False):
    """Compute an active-token mean; upcast at most one vocabulary tile.

    Only first-order hidden gradients. A finite check covers every projected
    row, including inactive ones; target bounds apply only to active labels.
    """
    if eval_sum and t.is_grad_enabled():
        raise ValueError("Evaluation sum requires no-grad execution.")
    _frozen(w,t)
    if (x.ndim != 2 or not x.numel() or x.shape[1] != w.shape[1]
            or x.dtype != t.float32 or y.shape != (len(x),) or mask.shape != y.shape
            or y.dtype != t.int64 or mask.dtype != t.int64
            or any(v.device.type != "cpu" for v in (x,y,mask))
            or type(rows) is not int or rows <= 0
            or type(vocab_tile) is not int or vocab_tile <= 0
            or x.untyped_storage().data_ptr() == w.untyped_storage().data_ptr()
            or not t.isfinite(x).all().item()):
        raise ValueError("Invalid hidden input, labels, mask or tile.")
    if ((mask!=0)&(mask!=1)).any().item():
        raise ValueError("Invalid binary mask.")
    active = mask.bool()
    count = int(active.sum().item())
    if (not count and not eval_sum) or ((y[active]<0)|(y[active]>=len(w))).any().item():
        raise ValueError("Empty loss or invalid active target.")
    if stats is None:
        stats = {}

    def project(h,weight,j,phase):
        piece = weight[j:j+vocab_tile].float()
        _observe(stats,"max_cast_elements",piece)
        _observe(stats,"max_"+phase+"_cast_elements",piece)
        if not t.isfinite(piece).all().item():
            raise ValueError("Nonfinite frozen head weight.")
        logits = h @ piece.T
        _observe(stats,"max_logits_elements",logits)
        _observe(stats,"max_"+phase+"_logits_elements",logits)
        stats[phase+"_tiles"] = stats.get(phase+"_tiles",0)+1
        if j==0:
            key=phase+"_projected_rows"
            stats[key]=stats.get(key,0)+len(h)
        if not t.isfinite(logits).all().item():
            raise ValueError("Nonfinite tied-head projection.")
        return piece,logits

    def reduce_tiles(hidden,weight,labels,selected,*,save):
        # Running maximum and denominator, combined across ALL vocab rows.
        # Save only compact normalizers and frozen table, not logits.
        maxima = hidden.new_empty(len(hidden)) if save else None
        denominators = hidden.new_empty(len(hidden)) if save else None
        total = hidden.new_zeros(())
        for i in range(0,len(hidden),rows):
            h = hidden[i:i+rows]
            a = selected[i:i+rows]
            target = labels[i:i+rows]
            m = h.new_full((len(h),),-float("inf"))
            d = h.new_zeros(len(h))
            correct = h.new_zeros(len(h))
            for j in range(0,len(weight),vocab_tile):
                piece,z = project(h,weight,j,"forward")
                next_m = t.maximum(m,z.max(dim=1).values)
                d = d*t.exp(m-next_m)+t.exp(z-next_m[:,None]).sum(dim=1)
                m = next_m
                found = a & (target>=j) & (target<j+len(piece))
                correct[found] = z[found,target[found]-j]
                del piece,z
            if save:
                maxima[i:i+len(h)] = m
                denominators[i:i+len(h)] = d
            # Subtract selected target before adding log(sum), avoiding
            # cancellation from forming max+log(sum) at large magnitudes.
            total = total+((m[a]-correct[a])+d[a].log()).sum()
        if not t.isfinite(total).item():
            raise ValueError("Nonfinite tied-head loss.")
        return total,maxima,denominators

    if eval_sum:
        total,_,_=reduce_tiles(x,w,y,active,save=False)
        return total.item(),count

    class TiedCE(t.autograd.Function):
        @staticmethod
        def forward(ctx, hidden, weight, labels, selected):
            total,maxima,denominators=reduce_tiles(hidden,weight,labels,selected,save=True)
            loss = total/count
            if not t.isfinite(total).item() or not t.isfinite(loss).item():
                raise ValueError("Nonfinite tied-head loss.")
            ctx.save_for_backward(hidden,weight,labels,selected,maxima,denominators)
            return loss

        @staticmethod
        @t.autograd.function.once_differentiable
        def backward(ctx,upstream):
            hidden,weight,labels,selected,maxima,denominators = ctx.saved_tensors
            gradient = t.zeros_like(hidden)
            for i in range(0,len(hidden),rows):
                a = selected[i:i+rows]
                if not a.any().item():
                    continue  # Forward already checked every inactive row.
                h = hidden[i:i+rows][a]
                target = labels[i:i+rows][a]
                m = maxima[i:i+rows][a]
                d = denominators[i:i+rows][a]
                dx = t.zeros_like(h)
                for j in range(0,len(weight),vocab_tile):
                    piece,z = project(h,weight,j,"backward")
                    probabilities = t.exp(z-m[:,None])/d[:,None]
                    found = (target>=j)&(target<j+len(piece))
                    probabilities[found,target[found]-j] -= 1.
                    # Apply reduction and upstream before accumulating products.
                    dx.add_((probabilities*(upstream/count)) @ piece)
                    del piece,z,probabilities
                gradient[i:i+rows][a] = dx
            if not t.isfinite(gradient).all().item():
                raise ValueError("Nonfinite tied-head gradient.")
            return gradient,None,None,None

    return TiedCE.apply(x,w,y,active)



def tied_loss(x,w,y,mask,rows,vocab_tile,t,stats=None):
    """Active-token mean over a frozen CPU BF16 head; first-order FP32 math."""
    return _tied_reduce(x,w,y,mask,rows,vocab_tile,t,stats)


def tied_eval_sum(x,w,y,mask,rows,vocab_tile,t,stats=None):
    """No-grad numerator/count, even for an entirely inactive sub-batch."""
    return _tied_reduce(x,w,y,mask,rows,vocab_tile,t,stats,eval_sum=True)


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
    def __init__(self,program,loss,adapter,projections,*,projection_tile,gather_rows,trainable=(),
                 loss_rows=None,vocab_tile=None,eval_examples=None):
        requested = loss_rows is not None or vocab_tile is not None
        if requested and (type(loss_rows) is not int or loss_rows<=0
                          or type(vocab_tile) is not int or vocab_tile<=0):
            reject('Mixed loss requires explicit positive token and vocabulary tiles.')
        if not requested and eval_examples is not None:
            reject('Mixed evaluation limit requires an explicit tied loss.')
        self.loss_plan=BoundedLossPlan(program,loss,adapter,loss_rows if requested else 1,
                                       eval_examples=eval_examples)
        self.loss_rows,self.vocab_tile,self.eval_examples=loss_rows,vocab_tile,eval_examples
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
        if requested:
            self.signature.update(mode='mixed-loss-v1',loss_rows=loss_rows,vocab_tile=vocab_tile)
            if eval_examples is not None:
                self.signature['eval_examples']=eval_examples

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


    def evaluate(self,program,entry,args,factors,t,reader,*,stats,eval_sum=False):
        """Execute the checked native prefix then its sole frozen tied CE."""
        result,_=self._evaluate(program,entry,args,factors,t,reader,stats=stats,eval_sum=eval_sum)
        return result

    def _evaluate(self,program,entry,args,factors,t,reader,*,stats,eval_sum=False):
        if (self.loss_rows is None or program is not self.loss_plan.program
                or entry is not self.loss_plan.loss or len(args)!=4):
            reject('Mixed loss proof does not match this bound entry.')
        if eval_sum and (t.is_grad_enabled() or self.eval_examples is None):
            reject('Mixed evaluation requires no-grad execution and a proven example limit.')
        weights,tokens,labels,mask=args
        bound=self.bind(args[:2],factors,t,stats)
        if (not isinstance(labels,t.Tensor) or not isinstance(mask,t.Tensor)
                or labels.shape!=tokens.shape or mask.shape!=tokens.shape
                or labels.dtype!=t.int64 or mask.dtype!=t.int64
                or labels.device.type!='cpu' or mask.device.type!='cpu'):
            reject('Labels and mask must share the checked input axes.')
        base_pointers={w.untyped_storage().data_ptr() for w in bound.weights.values()}
        base_pointers.update(f.untyped_storage().data_ptr() for f in factors.values())
        if any(v.untyped_storage().data_ptr() in base_pointers for v in (labels,mask)):
            reject('Labels or mask alias a frozen leaf or factor.')
        if eval_sum:
            if len(tokens)>self.eval_examples:
                reject('Evaluation batch exceeds the proven example limit.')
            batches=stats.setdefault('evaluation_batches',{})
            batches['calls']=batches.get('calls',0)+1
            batches['max_examples']=max(batches.get('max_examples',0),len(tokens))
        hidden=execute(self.program,self.fn,args[:2],t,reader,factorized=bound)
        if hidden.shape[:2]!=tokens.shape or hidden.ndim!=3:
            reject('Mixed prefix hidden axes differ from the proof.')
        head=bound.weights[self.head]
        reducer=tied_eval_sum if eval_sum else tied_loss
        try:
            result=reducer(hidden.reshape(-1,hidden.shape[-1]),head,labels.reshape(-1),mask.reshape(-1),
                           self.loss_rows,self.vocab_tile,t,stats.setdefault('tied_loss',{}))
            return result,hidden
        except ValueError as exc:
            reject(str(exc),path=self.head)

    def measure(self,program,entry,args,factors,t,reader,*,stats):
        """Pool token numerators/counts across proven evaluation batches."""
        if t.is_grad_enabled():
            reject('Mixed evaluation requires no-grad execution.')
        if (self.loss_rows is None or program is not self.loss_plan.program
                or entry is not self.loss_plan.loss or len(args)!=4):
            reject('Mixed loss proof does not match this bound entry.')
        if self.eval_examples is None:
            return self.evaluate(program,entry,args,factors,t,reader,stats=stats).item()
        # Validate complete input axes before slicing, including a short tail.
        tokens,labels,mask=args[1:]
        if (not all(isinstance(v,t.Tensor) for v in (tokens,labels,mask))
                or tokens.ndim!=2 or tokens.shape!=labels.shape or tokens.shape!=mask.shape):
            reject('Labels and mask must share the checked input axes.')
        totals=[]
        count=0
        for i in range(0,len(tokens),self.eval_examples):
            batch=[args[0],*(v[i:i+self.eval_examples] for v in args[1:])]
            numerator,n=self.evaluate(program,entry,batch,factors,t,reader,stats=stats,eval_sum=True)
            totals.append(numerator)
            count+=n
        if not count:
            raise Fault('E-EMPTY','Classification requires nonempty rows and classes.','execute')
        try:
            total=math.fsum(totals)
        except OverflowError:
            raise Fault('E-NUMERIC','Nonfinite floating-point result.','execute') from None
        # Arithmetic, not retained storage, determines the range.
        if not math.isfinite(total) or total>t.finfo(t.float32).max:
            raise Fault('E-NUMERIC','Nonfinite floating-point result.','execute')
        return total/count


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


class MixedRecipeLoss:
    """Opt-in bridge to the existing dataset trainer's bounded loss interface.

    Only ordinary packed-base build; no duplicated model or probe snapshots.
    """
    def __init__(self,path,program,loss,adapter):
        import json
        from .safeweights import object_json
        try:
            raw=object_json(path.read_bytes())
        except (OSError,ValueError,Fault) as exc:
            reject("Invalid mixed storage policy.",reason=str(exc))
        fields={"format","projections","projection_tile","gather_rows","loss_rows","vocab_tile","eval_examples"}
        if (not isinstance(raw,dict) or set(raw)!=fields or raw["format"]!="axl-mixed-storage-1"
                or not isinstance(raw["projections"],list) or not raw["projections"]
                or any(not isinstance(x,str) or not x for x in raw["projections"])
                or any(type(raw[k]) is not int or raw[k]<=0 for k in fields-{"format","projections"})):
            reject("Supply an explicit complete mixed storage policy with positive tile and evaluation limits.")
        self.native=NativeMixedPlan(program,loss,adapter,raw["projections"],
                    **{k:raw[k] for k in fields-{"format","projections"}})
        self.signature=self.native.signature
        self.tiles={}
        self.evidence={}
        self.leaves=None

    def load(self,base,t):
        weights=self.native.load(base,t,retained=True)
        leaves,_=self.native.validate(weights,t,retained=True)
        self.leaves=leaves
        self.versions={k:v._version for k,v in leaves.items()}
        bf16=sum(v.dtype==t.bfloat16 for v in leaves.values())
        self.evidence=dict(resident_bytes=sum(v.numel()*v.element_size() for v in leaves.values()),
                           retained_bf16_leaves=bf16,eager_fp32_leaves=len(leaves)-bf16,
                           frozen_unchanged=False,device_fit_verified=False)
        return weights,{k:v.dtype for k,v in leaves.items()}

    def check_frozen(self,arguments,t):
        current,_=self.native.validate({self.native.root:arguments[self.native.root]},t,retained=True)
        if (self.leaves is None or set(current)!=set(self.leaves)
                or any(v is not self.leaves[k] or v._version!=self.versions[k] for k,v in current.items())):
            reject("Frozen base changed during mixed training.")

    def evaluate(self,program,entry,args,factors,t,reader,*,weight_checks=None,stage):
        return self.native.evaluate(program,entry,args,factors,t,reader,stats=self.tiles.setdefault(stage,{}))

    def measure(self,program,entry,args,factors,t,reader,*,weight_checks=None,stage):
        return self.native.measure(program,entry,args,factors,t,reader,stats=self.tiles.setdefault(stage,{}))

    def report(self):
        return dict(loss_execution=self.signature,loss_tiles=self.tiles,
                    eval_batches={k:v["evaluation_batches"] for k,v in self.tiles.items() if "evaluation_batches" in v},
                    mixed_storage=self.evidence)
