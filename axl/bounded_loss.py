"""Opt-in frozen-head, row-tiled masked cross entropy. CPU first-order only."""
from dataclasses import replace

from .ir import Fault, IndexTensor, Record, valid_ids
from .runtime import load_torch


def _gate(message):
    raise Fault("E-LOSS-GATE", message, "execute")


def _prepare(hidden, head, targets, mask, chunk, *, allow_empty=False):
    torch = load_torch()
    if (type(chunk) is not int or chunk <= 0 or hidden.ndim != 3 or head.ndim != 2
            or hidden.shape[-1] != head.shape[0] or head.shape[1] == 0
            or mask.shape != hidden.shape[:2] or targets.shape != mask.shape
            or targets.dtype != torch.int64 or mask.dtype != torch.int64
            or hidden.dtype not in (torch.float32, torch.float64)
            or head.dtype != hidden.dtype or head.requires_grad
            or any(x.device.type != "cpu" for x in (hidden, head, targets, mask))):
        _gate("Expected CPU [B,T,H] hidden, frozen [H,V] head, i64 [B,T] labels/mask and positive row tile.")
    if hidden.untyped_storage().data_ptr() == head.untyped_storage().data_ptr():
        _gate("Hidden and head must not alias.")
    if ((mask != 0) & (mask != 1)).any().item():
        raise Fault("E-MASK", "Token mask entries must be 0 or 1.", "execute")
    active = mask.reshape(-1).bool()
    labels = targets.reshape(-1)
    count = int(active.sum().item())
    if count == 0 and not allow_empty:
        raise Fault("E-EMPTY", "Classification requires nonempty rows and classes.", "execute")
    valid_ids(labels[active], head.shape[1])
    return hidden.reshape(-1, hidden.shape[-1]), labels, active, count


def _project(x, head, observe):
    torch = load_torch()
    logits = x @ head
    if observe is not None:
        observe(logits)
    if not torch.isfinite(logits).all().item():
        raise Fault("E-NUMERIC", "Nonfinite floating-point result.", "execute")
    return logits


def _tile_sum(x, w, y, active, observe):
    torch = load_torch()
    # Even entirely inactive tiles need the finite-projection check.
    logits = _project(x, w, observe)
    if not active.any().item():
        return None
    return torch.nn.functional.cross_entropy(logits[active], y[active], reduction="sum")


def _tile_total(x, w, y, active, chunk, observe):
    total = x.new_zeros(())
    for i in range(0, len(x), chunk):
        result = _tile_sum(x[i:i+chunk], w, y[i:i+chunk], active[i:i+chunk], observe)
        if result is not None:
            total = total + result
    return total


def _sum_tiles(x, w, y, active, count, chunk, observe):
    torch = load_torch()
    loss = _tile_total(x,w,y,active,chunk,observe) / count
    if not torch.isfinite(loss).item():
        raise Fault("E-NUMERIC", "Nonfinite floating-point result.", "execute")
    return loss


def bounded_loss(hidden, head, targets, mask, chunk, *, observe=None):
    """Differentiate hidden only; first-order CPU experiment, frozen head view."""
    torch = load_torch()
    x, y, active, count = _prepare(hidden, head, targets, mask, chunk)
    if not torch.is_grad_enabled() or not x.requires_grad:
        return _sum_tiles(x, head, y, active, count, chunk, observe)

    class RecomputedLoss(torch.autograd.Function):
        @staticmethod
        def forward(ctx, flat, weight, labels, selected):
            ctx.save_for_backward(flat, weight, labels, selected)
            return _sum_tiles(flat, weight, labels, selected, count, chunk, observe)

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, upstream):
            flat, weight, labels, selected = ctx.saved_tensors
            gradient = torch.zeros_like(flat)
            for i in range(0, len(flat), chunk):
                a = selected[i:i+chunk]
                if not a.any().item():
                    continue
                with torch.enable_grad():
                    local = flat[i:i+chunk].detach().requires_grad_()
                    cost = _tile_sum(local, weight, labels[i:i+chunk], a, observe)
                    g, = torch.autograd.grad(cost, local, upstream / count)
                gradient[i:i+chunk] = g
            if not torch.isfinite(gradient).all().item():
                raise Fault("E-NUMERIC", "Nonfinite floating-point gradient.", "execute")
            return gradient, None, None, None

    return RecomputedLoss.apply(x, head, y, active)

def bounded_eval_sum(hidden, head, targets, mask, chunk, *, observe=None):
    """No-grad numerator and active count, including a wholly inactive batch."""
    torch = load_torch()
    if torch.is_grad_enabled():
        _gate("Evaluation sum requires no-grad execution.")
    x,y,active,count = _prepare(hidden,head,targets,mask,chunk,allow_empty=True)
    total = _tile_total(x,head,y,active,chunk,observe)
    if not torch.isfinite(total).item():
        raise Fault("E-NUMERIC","Nonfinite floating-point result.","execute")
    return total.item(),count


MODE = "bounded-frozen-head-v1"


class BoundedLossPlan:
    """Prove one sole masked CE consumer of a direct tied-head final projection.

    All other instructions execute via the checked native factorized prefix.
    This is deliberately not arbitrary graph fusion or a whole-model memory cap.
    """
    def __init__(self, program, loss, adapter, tile_rows, *, eval_examples=None):
        from .factorized_lora import FactorizedPlan
        if type(tile_rows) is not int or tile_rows <= 0:
            _gate("Bounded vocabulary loss needs a positive token-row tile.")
        if program.get(loss.name) is not loss or len(loss.params)!=4 or len(loss.code)!=2 or loss.output!=5:
            _gate("Expected a single model call consumed only by masked cross entropy.")
        call, reduction = loss.code
        forward = program.get(adapter.entry)
        if (forward is None or call.op!=forward.name or call.operands!=(0,1)
                or reduction.op!="masked_cross_entropy" or reduction.operands!=(4,2,3)
                or len(forward.params)!=2 or forward.result is None or len(forward.result)!=3
                or not isinstance(next(iter(forward.params.values())),Record)
                or not isinstance(list(forward.params.values())[1],IndexTensor)
                or list(loss.params.values())[:2]!=list(forward.params.values())):
            _gate("Expected a checked token model and its sole masked cross entropy consumer.")
        offset=len(forward.params)
        if len(forward.code)<4 or forward.output!=offset+len(forward.code)-1:
            _gate("Expected a direct final tied-head projection.")
        field,transpose,last=forward.code[-3:]
        field_slot=forward.output-2
        hslot=last.operands[0] if last.op=="matmul" and len(last.operands)==2 else -1
        if (not field.op.startswith("field:") or field.operands!=(0,)
                or not isinstance(field.result,tuple) or len(field.result)!=2
                or transpose.op!="transpose" or tuple(transpose.detail)!=(1,0)
                or transpose.operands!=(field_slot,) or last.op!="matmul"
                or last.operands!=(hslot,field_slot+1) or not offset<=hslot<field_slot):
            _gate("Expected hidden @ transpose(original direct embedding field) as final output.")
        hidden_type=forward.code[hslot-offset].result
        if (not isinstance(hidden_type,tuple) or len(hidden_type)!=3
                or hidden_type[-1]!=field.result[1] or forward.result[-1]!=field.result[0]):
            _gate("Vocabulary head and hidden dimensions differ.")
        field_name=field.op[6:]
        root_name=next(iter(forward.params))
        if root_name+"."+field_name in adapter.shapes:
            _gate("The tied output head must remain frozen.")
        # Ensure the head is also an input embedding and no other use of its
        # direct field is allowed. Reject passing the entire root to a call,
        # which would let an unexamined consumer obtain the head.
        prefix_code=forward.code[:-3]
        found=False
        for i,ins in enumerate(prefix_code,offset):
            if 0 in ins.operands and not (ins.op.startswith("field:") and ins.operands==(0,)):
                _gate("Whole-record consumers cannot be proven for bounded loss.")
            if ins.op==field.op:
                if ins.operands!=(0,):
                    _gate("Ambiguous embedding field.")
                uses=[op for op in prefix_code[i-offset+1:] if i in op.operands]
                if not uses or any(op.op!="embedding" or op.operands!=(1,i) for op in uses):
                    _gate("Head field has an unproven non-embedding consumer.")
                found=True
        if not found:
            _gate("The frozen head must be tied to the input embedding.")
        prefix=replace(forward,code=prefix_code,output=hslot,result=hidden_type)
        checked=dict(program)
        checked[forward.name]=prefix
        self.program,self.loss,self.prefix_program,self.prefix=program,loss,checked,prefix
        self.prefix_plan=FactorizedPlan(checked,prefix,adapter)
        self.field,self.head_shape,self.tile_rows=field_name,field.result,tile_rows
        self.signature=dict(mode=MODE,tile_rows=tile_rows)
        self.tiles={}
        self.eval_examples=eval_examples
        self.eval_batches={}
        if eval_examples is not None:
            from .eval_batching import prove_example_independence
            if type(eval_examples) is not int or eval_examples<=0:
                raise Fault("E-EVAL-GATE","Evaluation example limit must be positive.")
            prove_example_independence(checked,prefix)
            if any(t!=list(loss.params.values())[1] for t in list(loss.params.values())[2:]):
                raise Fault("E-EVAL-GATE","Evaluation labels and mask must share the input axes.")
            self.signature["eval_examples"]=eval_examples

    def evaluate(self,program,entry,args,factors,torch,reader,*,weight_checks=None,stage,eval_sum=False):
        from .runtime import execute, float_dtype, execution_device
        if program is not self.program or entry is not self.loss or len(args)!=4:
            _gate("Bounded loss proof does not match the bound entry.")
        if eval_sum and (torch.is_grad_enabled() or self.eval_examples is None or len(args[1])>self.eval_examples):
            raise Fault("E-EVAL-GATE","Evaluation batch requires no-grad execution within the proven limit.","execute")
        if not isinstance(args[0],dict) or self.field not in args[0]:
            _gate("Missing tied output embedding.")
        head=args[0][self.field]
        if (not isinstance(head,torch.Tensor) or tuple(head.shape)!=self.head_shape or head.requires_grad
                or head.dtype!=float_dtype(torch) or str(head.device)!=execution_device()
                or str(head.device)!="cpu"):
            _gate("Incompatible or trainable tied head.")
        pointer=head.untyped_storage().data_ptr()
        def aliases(value):
            if isinstance(value,dict):
                return sum(aliases(v) for v in value.values())
            return int(isinstance(value,torch.Tensor) and value.numel()>0 and value.untyped_storage().data_ptr()==pointer)
        if sum(aliases(value) for value in args)!=1 or aliases(factors):
            _gate("The tied head aliases another bound input or factor.")
        prefix_args=list(args[:2])
        bound=self.prefix_plan.bind(prefix_args,factors,torch)
        hidden=execute(self.prefix_program,self.prefix,prefix_args,torch,reader,
                       weight_checks=weight_checks,factorized=bound)
        def observe(logits):
            # Record actual projected token rows, not estimates or tensors.
            stats=self.tiles.setdefault(stage,dict(calls=0,max_tile_rows=0,projected_rows=0))
            rows=logits.shape[0]
            stats["calls"]+=1
            stats["max_tile_rows"]=max(stats["max_tile_rows"],rows)
            stats["projected_rows"]+=rows
        if eval_sum:
            stats=self.eval_batches.setdefault(stage,dict(calls=0,max_examples=0,examples=0))
            n=len(args[1])
            stats["calls"]+=1
            stats["max_examples"]=max(stats["max_examples"],n)
            stats["examples"]+=n
            return bounded_eval_sum(hidden,head.transpose(0,1),args[2],args[3],self.tile_rows,observe=observe)
        return bounded_loss(hidden,head.transpose(0,1),args[2],args[3],self.tile_rows,observe=observe)

    def measure(self,program,entry,args,factors,torch,reader,*,weight_checks=None,stage):
        import math
        if self.eval_examples is None:
            return self.evaluate(program,entry,args,factors,torch,reader,weight_checks=weight_checks,stage=stage).item()
        totals=[]
        count=0
        for i in range(0,len(args[1]),self.eval_examples):
            batch=[args[0],*(v[i:i+self.eval_examples] for v in args[1:])]
            total,n=self.evaluate(program,entry,batch,factors,torch,reader,
                                  weight_checks=weight_checks,stage=stage,eval_sum=True)
            totals.append(total)
            count+=n
        if not count:
            raise Fault("E-EMPTY","Classification requires nonempty rows and classes.","execute")
        try:
            total=math.fsum(totals)
        except OverflowError:
            raise Fault("E-NUMERIC","Nonfinite floating-point result.","execute") from None
        if total>torch.finfo(args[0][self.field].dtype).max:
            raise Fault("E-NUMERIC","Nonfinite floating-point result.","execute")
        loss=total/count
        if not math.isfinite(loss):
            raise Fault("E-NUMERIC","Nonfinite floating-point result.","execute")
        return loss

    def report(self):
        return dict(loss_execution=self.signature,loss_tiles=self.tiles,
                    **({"eval_batches":self.eval_batches} if self.eval_examples is not None else {}))
