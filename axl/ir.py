"""Typed SSA-like instructions. None is a scalar; () is a rank-zero tensor."""
from dataclasses import dataclass
from typing import Callable
from math import gcd, prod

@dataclass(frozen=True)
class Quotient:
    """A symbolic element count divided by the known reshape extents."""
    numerator: tuple
    denominator: tuple

    def __str__(self):
        top = "*".join(map(str, self.numerator))
        return top if not self.denominator else f"({top}/{'*'.join(map(str,self.denominator))})"

type Shape = tuple[str | int | Quotient, ...] | None


class NamedExtent(int):
    """A concrete extent retains its source label while legacy shape arithmetic stays numeric."""
    def __new__(cls,name,value):
        obj = super().__new__(cls,value)
        obj.axis = name
        return obj


def axis_name(extent):
    return getattr(extent,"axis",extent)


def compatible_extent(a,b):
    return a==b and not (isinstance(a,NamedExtent) and isinstance(b,NamedExtent) and a.axis!=b.axis)


def compatible_shape(a,b):
    if a!=b:
        return False
    if isinstance(a,(tuple,IndexTensor)):
        return all(compatible_extent(x,y) for x,y in zip(a,b))
    return True

class Fault(Exception):
    def __init__(self, code, message, phase="check", **details):
        self.data = dict(version="0.2", severity="error", code=code, phase=phase,
                         message=message, fixes=[], related=[], obligations=[], **details)
        super().__init__(message)

@dataclass(frozen=True)
class Record:
    name: str
    fields: tuple[tuple[str, "Type"], ...]

@dataclass(frozen=True)
class IndexTensor:
    """Integer token/label tensor. Its dtype participates in type equality."""
    axes: tuple

    def __iter__(self):
        return iter(self.axes)

    def __len__(self):
        return len(self.axes)

    def __getitem__(self, key):
        return self.axes[key]

type Type = Shape | Record | IndexTensor


def specialize_shape(typ, bindings):
    if typ is None:
        return None
    axes = tuple(substitute_dim(d,bindings) for d in typ)
    return IndexTensor(axes) if isinstance(typ,IndexTensor) else axes

@dataclass(frozen=True)
class Instruction:
    op: str
    operands: tuple[int, ...]
    result: Type
    offset: int
    detail: object = None

@dataclass
class Function:
    name: str
    params: dict[str, Type]
    result: Type
    code: list[Instruction]
    output: int

def same(a, b):
    if not compatible_shape(a,b):
        raise Fault("E-SHAPE", "Elementwise operands require identical declared types.",
                    expected=str([axis_name(v) for v in a] if a is not None else a),
                    actual=str([axis_name(v) for v in b] if b is not None else b))
    return a

def matrix(a, b):
    if not isinstance(a, tuple) or not isinstance(b, tuple) or len(a) not in (2,3) or len(b)!=2 or not compatible_extent(a[-1],b[0]):
        raise Fault("E-MATMUL", "Expected [...,M,K] @ [K,N].", actual=str((a,b)))
    return (*a[:-1], b[1])

def bias_shape(matrix_type, bias_type):
    if not isinstance(matrix_type, tuple) or len(matrix_type) != 2 or not compatible_shape(bias_type,(matrix_type[1],)):
        raise Fault("E-SHAPE", "add_bias expects [B,O] and [O].", actual=str((matrix_type, bias_type)))
    return matrix_type

def activation_type(value_type):
    if value_type is None:
        raise Fault("E-TYPE", "Activation expects a tensor.")
    return value_type

def reduce_sum(a):
    if a is None:
        raise Fault("E-TYPE", "sum_all requires a tensor.")
    return ()

def scalar(a):
    if a != ():
        raise Fault("E-TYPE", "tensor_to_scalar requires a rank-zero tensor.")
    return None

def mse(a,b):
    same(a,b)
    return ()

def mse_value(a,b):
    if a.numel()==0:
        raise Fault("E-EMPTY", "MSE requires nonempty inputs.", "execute")
    return (a-b).square().mean()

@dataclass(frozen=True)
class Operator:
    arity: int
    infer: Callable
    eager: Callable
    layout: bool = False
    index_operands: tuple[int,...] = ()
    score: bool = False


def reshape_type(source, target):
    if not isinstance(source, tuple):
        raise Fault("E-TYPE", "reshape expects a tensor.")
    if len(target) > 2:
        raise Fault("E-RANK", "reshape supports ranks zero through two.")
    if target.count(-1) > 1:
        raise Fault("E-SHAPE", "Only one reshape extent may be inferred.")
    if -1 in target:
        inferred = quotient(source, [n for n in target if n != -1])
        return tuple(inferred if n == -1 else n for n in target)
    if all(isinstance(n, int) for n in (*source,*target)) and prod(source) != prod(target):
        raise Fault("E-SHAPE", "reshape must preserve the element count.", expected=prod(source), actual=prod(target))
    return tuple(target)

def quotient(numerator, denominator):
    """Reduce products exactly, keeping a symbolic dimension for deferred division."""
    def factors(values):
        top, bottom = [], []
        for v in values:
            if isinstance(v, Quotient):
                top.extend(v.numerator)
                bottom.extend(v.denominator)
            else:
                top.append(v)
        return top, bottom
    a,b = factors(numerator)
    c,d = factors(denominator)
    top, bottom = a+d, c+b
    scale = prod(v for v in top if isinstance(v,int))
    divisor = prod(v for v in bottom if isinstance(v,int))
    if divisor == 0:
        raise Fault("E-SHAPE", "Cannot infer a reshape extent with a zero divisor.")
    if scale == 0:
        return 0
    common = gcd(scale,divisor)
    scale,divisor = scale//common,divisor//common
    top = sorted(v for v in top if isinstance(v,str))
    bottom = sorted(v for v in bottom if isinstance(v,str))
    for v in bottom.copy():
        if v in top:
            top.remove(v)
            bottom.remove(v)
    if not top and not bottom:
        if divisor != 1:
            raise Fault("E-SHAPE", "Element count is indivisible by the specified reshape extents.")
        return scale
    if scale != 1 or not top:
        top.insert(0,scale)
    if divisor != 1:
        bottom.insert(0,divisor)
    return top[0] if len(top)==1 and not bottom else Quotient(tuple(top),tuple(bottom))


def substitute_dim(extent, bindings):
    if isinstance(extent, Quotient):
        return quotient([bindings.get(v,v) for v in extent.numerator],
                        [bindings.get(v,v) for v in extent.denominator])
    return bindings.get(extent, extent)


def parameter_axes(types, values=None):
    """Collect formal dimension names, or bind them to actual sizes in this call frame."""
    dims = {}
    def visit(typ, value):
        if isinstance(typ, Record):
            for field, child in typ.fields:
                visit(child, None if value is None else value[field])
        else:
            for i, axis in enumerate(typ or ()):
                if isinstance(axis,str):
                    dims[axis] = axis if value is None else value.shape[i]
    for i, typ in enumerate(types):
        visit(typ, None if values is None else values[i])
    return dims


def reshape_value(value, target):
    if -1 in target:
        inferred = quotient((value.numel(),), [n for n in target if n != -1])
        target = tuple(inferred if n == -1 else n for n in target)
    if value.numel() != prod(target):
        raise Fault("E-SHAPE", "reshape must preserve the element count.", "execute",
                    expected=value.numel(), actual=prod(target))
    return value.reshape(target)


def transpose_type(source, axes):
    if not isinstance(source, tuple):
        raise Fault("E-TYPE", "transpose expects a tensor.")
    if len(source)>2:
        raise Fault("E-RANK","transpose supports ranks zero through two.")
    if sorted(axes) != list(range(len(source))):
        raise Fault("E-AXES", "Specify every axis exactly once.", expected=list(range(len(source))), actual=axes)
    return tuple(source[i] for i in axes)

import operator

def embedding_type(ids, table):
    if not isinstance(ids,IndexTensor) or len(ids)!=2 or not isinstance(table,tuple) or len(table)!=2:
        raise Fault("E-TYPE","embedding expects i64 IDs [B,T] and f64 weights [V,D].")
    return (*ids,table[1])


def valid_ids(ids, limit):
    if ids.numel() and (ids.min().item()<0 or ids.max().item()>=limit):
        raise Fault("E-INDEX",f"IDs must be in [0,{limit}).","execute")


def embedding_value(ids, table):
    valid_ids(ids, table.shape[0])
    return table[ids]


def sequence_type(x):
    if not isinstance(x,tuple) or len(x)!=3:
        raise Fault("E-SHAPE","Expected a [batch,time,features] f64 sequence.")
    return x


def time_type(x, index):
    batch,time,width = sequence_type(x)
    if isinstance(time,int) and not -time <= index < time:
        raise Fault("E-INDEX","Time index outside sequence.")
    return batch,width


def time_value(x,index):
    if not -x.shape[1] <= index < x.shape[1]:
        raise Fault("E-INDEX","Time index outside sequence.","execute")
    return x[:,index,:]


def gather_time_type(x,positions):
    batch,_,width = sequence_type(x)
    if not isinstance(positions,IndexTensor) or len(positions)!=1 or not compatible_extent(batch,positions[0]):
        raise Fault("E-SHAPE","gather_time expects one i64 position per batch row.")
    return batch,width


def gather_time(x,positions):
    import torch
    valid_ids(positions,x.shape[1])
    return x[torch.arange(x.shape[0],device=x.device),positions]


def class_index_type(logits):
    if not isinstance(logits,tuple) or len(logits)!=2 or logits[1]==0:
        raise Fault("E-SHAPE","argmax_class requires f64 logits [B,C] with positive C.")
    return IndexTensor((logits[0],))


def class_index(logits):
    if logits.shape[1]==0:
        raise Fault("E-EMPTY","Cannot choose a token from zero classes.","execute")
    return logits.argmax(dim=-1)


def classification_type(logits, labels):
    if not isinstance(logits,tuple) or len(logits)!=2 or labels!=IndexTensor((logits[0],)):
        raise Fault("E-TYPE","Expected f64 logits [B,C] and i64 labels [B].")
    return None


def classification_inputs(logits,labels):
    if not logits.numel():
        raise Fault("E-EMPTY","Classification requires nonempty rows and classes.","execute")
    valid_ids(labels, logits.shape[1])


def cross_entropy(logits, labels):
    from torch.nn.functional import cross_entropy as loss
    classification_inputs(logits,labels)
    return loss(logits,labels)


def masked_type(logits,targets,mask):
    batch,time,_ = sequence_type(logits)
    if (not isinstance(targets,IndexTensor) or not isinstance(mask,IndexTensor)
            or not compatible_shape(targets,IndexTensor((batch,time))) or not compatible_shape(mask,targets)):
        raise Fault("E-SHAPE","Expected logits [B,T,V] and i64 targets and mask [B,T].")
    return None


def active_tokens(logits,targets,mask):
    if ((mask!=0)&(mask!=1)).any().item():
        raise Fault("E-MASK","Token mask entries must be 0 or 1.","execute")
    active = mask.bool()
    return logits[active],targets[active]


def masked_cross_entropy(logits,targets,mask):
    return cross_entropy(*active_tokens(logits,targets,mask))


def masked_accuracy(logits,targets,mask,*,scores=None):
    active,labels = active_tokens(logits,targets,mask)
    classification_inputs(active,labels)
    hits = active.argmax(dim=1)==labels
    if scores is not None:
        scores.append(dict(correct=int(hits.sum().item()),total=hits.numel(),unit="tokens"))
    return hits.to(logits.dtype).mean()


def pair_type(logits,labels,groups):
    classification_type(logits,labels)
    if labels != groups:
        raise Fault("E-TYPE","Pair IDs must be i64 and have the same shape as labels.")
    return None


def accuracy(logits,labels,groups=None,*,paired=False,scores=None):
    classification_inputs(logits,labels)
    correct = logits.argmax(dim=1)==labels
    if groups is not None:
        order = groups.argsort()
        counts = groups[order].unique_consecutive(return_counts=True)[1]
        if not (counts==2).all().item():
            raise Fault("E-PAIR","Every pair ID must occur exactly twice.","execute")
        correct = correct[order]
        paired = True
    if paired:
        if len(labels)%2:
            raise Fault("E-PAIR","Paired accuracy needs consecutive pairs.","execute")
        correct = correct.reshape(-1,2).all(dim=1)
    if scores is not None:
        scores.append(dict(correct=int(correct.sum().item()),total=correct.numel(),unit="pairs" if paired else "rows"))
    return correct.to(logits.dtype).mean()


def scan_type(shape,axis):
    if not isinstance(shape,tuple) or not 0<=axis<len(shape):
        raise Fault("E-AXIS","cumsum requires a valid axis of an f64 tensor.")
    return shape


def position_type(x,table):
    _,time,width = sequence_type(x)
    if not isinstance(table,tuple) or len(table)!=2 or not compatible_extent(table[1],width):
        raise Fault("E-SHAPE","Position table must have shape [capacity,features].")
    if isinstance(time,int) and isinstance(table[0],int) and time>table[0]:
        raise Fault("E-POSITION","Sequence exceeds position table capacity.")
    return x


def add_positions(x,table):
    if x.shape[1]>table.shape[0]:
        raise Fault("E-POSITION","Sequence exceeds position table capacity.","execute")
    return x + table[:x.shape[1]]


def weight_type(q,k):
    if not isinstance(q,tuple) or len(q) not in (3,4) or not compatible_shape(q,k) or q[-1]==0:
        raise Fault("E-SHAPE","Causal queries and keys require matching [B,T,D] or [B,H,T,D] with positive D.")
    return (*q[:-1],q[-2])


def causal_weights(q,k,offset=0):
    import torch
    if not q.shape[-1]:
        raise Fault("E-SHAPE","Attention width must be positive.","execute")
    if q.shape[1] == k.shape[1]:
        scores = q @ k.transpose(-1,-2)
    else:
        grouped = q.reshape(q.shape[0],k.shape[1],-1,q.shape[-1])
        scores = (grouped @ k.transpose(-1,-2)).reshape(*q.shape[:-1],k.shape[-2])
    scores = scores / q.shape[-1]**0.5
    if offset and q.shape[-2]==1:
        return scores.softmax(dim=-1)
    future = torch.ones(scores.shape[-2:],dtype=torch.bool,device=q.device).triu(1+offset)
    return scores.masked_fill(future,-torch.inf).softmax(dim=-1)


def batch_product(a,b):
    if (not isinstance(a,tuple) or not isinstance(b,tuple) or len(a) not in (3,4)
            or not compatible_shape(a[:-2],b[:-2]) or not compatible_extent(a[-1],b[-2])):
        raise Fault("E-SHAPE","batch_matmul needs matching batch/head axes and contracted dimensions.")
    return (*a[:-1],b[-1])


def head_layout(x,heads):
    batch,time,width = sequence_type(x)
    if not isinstance(width,int) or not isinstance(heads,int) or heads<=0 or width<=0 or width%heads:
        raise Fault("E-HEADS","Declare a positive width evenly divisible by the positive head count.",
                    actual=dict(width=str(width) if isinstance(width,Quotient) else width,heads=heads))
    return batch,heads,time,width//heads


def expanded_heads(x,heads):
    if (not isinstance(x,tuple) or len(x)!=4 or not isinstance(x[1],int) or x[1]<1
            or not isinstance(heads,int) or heads<1 or heads%x[1]):
        raise Fault("E-HEADS","For [B,Hkv,T,D], the query head count must be a positive multiple of Hkv.")
    return (x[0],heads,x[2],x[3])


def split_heads(x,heads):
    batch,time,width = x.shape
    return x.reshape(batch,time,heads,width//heads).transpose(1,2)


def merged_layout(x):
    if not isinstance(x,tuple) or len(x)!=4:
        raise Fault("E-SHAPE","merge_heads expects [B,H,T,D].")
    batch,heads,time,width = x
    return batch,time,quotient((heads,width),())


def merge_heads(x):
    batch,heads,time,width = x.shape
    return x.transpose(1,2).reshape(batch,time,heads*width)


def norm_type(x,scale,settings):
    axis,_ = settings
    if not isinstance(x,tuple) or scale!=(x[axis],) or x[axis]==0:
        raise Fault("E-SHAPE","RMS normalization requires a nonempty axis and matching f64 scale vector.")
    if isinstance(x[axis],NamedExtent) and isinstance(scale[0],NamedExtent) and x[axis].axis!=scale[0].axis:
        raise Fault("E-AXIS","Scale and selected axis carry different names.",expected=x[axis].axis,actual=scale[0].axis)
    return x


def rms_norm(x,scale,settings):
    axis,epsilon = settings
    width = x.shape[axis]
    if not width:
        raise Fault("E-EMPTY","RMS normalization requires a nonempty axis.","execute")
    layout = [1]*x.ndim
    layout[axis] = width
    # The common factor cancels algebraically and keeps finite large inputs from overflowing x².
    factor = x.detach().abs().amax(dim=axis,keepdim=True).clamp_min(epsilon**0.5)
    scaled = x/factor
    mean_square = scaled.square().mean(dim=axis,keepdim=True)
    inverse_rms = (mean_square+(epsilon**0.5/factor).square()).rsqrt()
    return scaled * inverse_rms * scale.reshape(layout)

from . import hybrid

OPS = {
    "one_plus": Operator(1,activation_type,lambda x:1+x),
    "sigmoid": Operator(1,activation_type,lambda x:x.sigmoid()),
    "slice_last": Operator(1,hybrid.slice_type,lambda x,s:x[...,s[0]:s[0]+s[1]],layout=True),
    "rope": Operator(1,hybrid.rope_type,hybrid.rope,layout=True),
    "causal_conv1d": Operator(2,hybrid.conv_type,hybrid.causal_conv),
    "delta_decay": Operator(3,hybrid.decay_type,hybrid.decay),
    "gated_delta": Operator(5,hybrid.delta_type,hybrid.gated_delta),
    "split_heads": Operator(1,head_layout,split_heads,layout=True),
    "expand_kv_heads": Operator(1,expanded_heads,lambda x,h:x.repeat_interleave(h//x.shape[1],dim=1),layout=True),
    "merge_heads": Operator(1,merged_layout,merge_heads),
    "rms_norm": Operator(2,norm_type,rms_norm,layout=True),
    "add_positions": Operator(2,position_type,add_positions),
    "causal_weights": Operator(2,weight_type,causal_weights),
    "batch_matmul": Operator(2,batch_product,operator.matmul),
    "embedding": Operator(2,embedding_type,embedding_value,index_operands=(0,)),
    "cumsum_time": Operator(1,sequence_type,lambda x:x.cumsum(dim=1)),
    "cumsum": Operator(1,scan_type,lambda x,axis:x.cumsum(dim=axis),layout=True),
    "time_at": Operator(1,time_type,time_value,layout=True),
    "gather_time": Operator(2,gather_time_type,gather_time,index_operands=(1,)),
    "argmax_class": Operator(1,class_index_type,class_index),
    "cross_entropy": Operator(2,classification_type,cross_entropy,index_operands=(1,)),
    "masked_cross_entropy": Operator(3,masked_type,masked_cross_entropy,index_operands=(1,2)),
    "masked_accuracy": Operator(3,masked_type,masked_accuracy,index_operands=(1,2),score=True),
    "accuracy": Operator(2,classification_type,accuracy,index_operands=(1,),score=True),
    "paired_accuracy": Operator(2,classification_type,lambda x,y,**kw:accuracy(x,y,paired=True,**kw),index_operands=(1,),score=True),
    "paired_accuracy_by_id": Operator(3,pair_type,accuracy,index_operands=(1,2),score=True),
    "reshape": Operator(1, reshape_type, reshape_value, layout=True),
    "transpose": Operator(1, transpose_type, lambda value, axes: value.permute(axes), layout=True),
    "add": Operator(2, same, operator.add),
    "mul": Operator(2, same, operator.mul),
    "matmul": Operator(2, matrix, operator.matmul),
    "add_bias": Operator(2, bias_shape, operator.add),
    "relu": Operator(1, activation_type, lambda x: x.relu()),
    "silu": Operator(1, activation_type, lambda x: x*x.sigmoid()),
    "sum_all": Operator(1, reduce_sum, lambda x: x.sum()),
    "tensor_to_scalar": Operator(1, scalar, lambda x: x),
    "mse": Operator(2, mse, mse_value),
}
