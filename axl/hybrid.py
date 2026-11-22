"""Typed primitives for causal hybrid text decoders, CPU f64."""
import math



def slice_type(x,settings):
    from .ir import Fault
    start,width = settings
    if (not isinstance(x,tuple) or not x or not isinstance(x[-1],int) or not isinstance(start,int)
            or not isinstance(width,int) or start<0 or width<1 or start+width>x[-1]):
        raise Fault("E-SHAPE","slice_last needs a concrete in-range feature interval.")
    return (*x[:-1],width)


def rope_type(x,settings):
    from .ir import Fault
    width,base = settings
    if (not isinstance(x,tuple) or len(x)!=4 or not isinstance(x[-1],int) or not isinstance(width,int)
            or not 0<width<=x[-1] or width%2 or not math.isfinite(base) or base<=0):
        raise Fault("E-ROPE","Use [B,H,T,D], a positive even rotary width <= D, and positive theta.")
    return x


def rope_factors(x,settings,offset):
    import torch
    width,base = settings
    positions = torch.arange(offset,offset+x.shape[2],dtype=x.dtype,device=x.device)
    inv = base**(-torch.arange(0,width,2,dtype=x.dtype,device=x.device)/width)
    phase = positions[:,None]*inv
    return phase.cos(),phase.sin()


def rope(x,settings,offset=0,*,factors=None):
    import torch
    width,_ = settings
    a,b = x[...,:width].chunk(2,dim=-1)
    c,s = rope_factors(x,settings,offset) if factors is None else factors
    return torch.cat((a*c-b*s,b*c+a*s,x[...,width:]),dim=-1)


def conv_type(x,w):
    from .ir import Fault,compatible_shape
    if (not isinstance(x,tuple) or len(x)!=3 or not isinstance(w,tuple) or len(w)!=3
            or not compatible_shape(w[:1],x[-1:]) or w[1]!=1 or not isinstance(w[2],int) or w[2]<1):
        raise Fault("E-SHAPE","Causal depthwise convolution expects [B,T,C] and [C,1,K].")
    return x


def causal_conv(x,w):
    import torch.nn.functional as F
    if x.shape[1]==0:
        return x
    padded = F.pad(x.transpose(1,2),(w.shape[-1]-1,0))
    return F.conv1d(padded,w,groups=x.shape[-1]).transpose(1,2)


def decay_type(x,a,b):
    from .ir import Fault,compatible_shape
    if not isinstance(x,tuple) or len(x)!=3 or not compatible_shape(x[-1:],a) or not compatible_shape(a,b):
        raise Fault("E-SHAPE","Decay expects [B,T,H] and two [H] vectors.")
    return x


def decay(x,a,b):
    import torch.nn.functional as F
    return (-a.exp()*F.softplus(x+b)).exp()


def delta_type(q,k,v,g,beta):
    from .ir import Fault,compatible_shape
    if (not isinstance(q,tuple) or len(q)!=4 or not isinstance(v,tuple) or len(v)!=4 or
            not compatible_shape(q,k) or not compatible_shape(q[:3],v[:3]) or
            not compatible_shape((q[0],q[2],q[1]),g) or not compatible_shape(g,beta) or q[-1]==0):
        raise Fault("E-SHAPE","Delta rule requires aligned [B,H,T,D] heads and [B,T,H] gates.")
    return v


def gated_delta(q,k,v,decay,beta):
    return delta_chunk(q,k,v,decay,beta)[0]


def delta_chunk(q,k,v,decay,beta,state=None,*,block_size=32,single_step=True):
    """Carry a [batch, head, key, value] state. block_size=1 selects the serial oracle."""
    import torch
    def normalized(x):
        return x*(x.square().sum(-1,keepdim=True)+1e-6).rsqrt()
    q,k = normalized(q)/math.sqrt(q.shape[-1]),normalized(k)
    if q.shape[2]==0:
        return v,state
    if state is None:
        state = q.new_zeros((*q.shape[:2],q.shape[-1],v.shape[-1]))
    if single_step and block_size>1 and q.shape[2]==1 and not torch.is_grad_enabled():
        state = state * decay[:,0,:,None,None]
        key = k.squeeze(2).unsqueeze(-1)
        write = beta[:,0,:,None] * (v.squeeze(2) - (state*key).sum(-2))
        state.add_(key*write.unsqueeze(-2))
        out = (state*q.squeeze(2).unsqueeze(-1)).sum(-2)
        return out.unsqueeze(2),state
    if (block_size > 1 and q.shape[2] >= 8 and not torch.is_grad_enabled()
            and q.device.type == "cpu" and q.dtype in (torch.float32, torch.float64)
            and ((decay >= 0) & (decay <= 1) & (beta >= 0) & (beta <= 1)).all().item()):
        return _delta_blocks(q,k,v,decay.transpose(1,2),beta.transpose(1,2),state,block_size)
    rows = []
    for t in range(q.shape[2]):
        state = state*decay[:,t,:,None,None]
        key = k[:,:,t,:,None]
        update = beta[:,t,:,None]*(v[:,:,t]-(state*key).sum(-2))
        state = state+key*update.unsqueeze(-2)
        rows.append((state*q[:,:,t,:,None]).sum(-2))
    return torch.stack(rows,dim=2),state


def _delta_blocks(q,k,v,decay,beta,state,block_size):
    """Solve for all writes in a block, then carry only its final recurrent state."""
    import torch
    rows = []
    for start in range(0,q.shape[2],block_size):
        span = slice(start,start+block_size)
        queries, keys, values = q[:,:,span], k[:,:,span], v[:,:,span]
        a, b = decay[:,:,span], beta[:,:,span,None]
        index = torch.arange(keys.shape[2],device=keys.device)
        # retain[i,j] is the decay AFTER write j through read i. Zero gates
        # reset the incoming state exactly, including in the middle of a block.
        retain = torch.where(index[:,None] > index[None,:],a.unsqueeze(-1),1.).cumprod(-2).tril()
        prefix = a.cumprod(-1).unsqueeze(-1)
        kt = keys.transpose(-1,-2)
        lower = (b * retain * (keys @ kt)).tril(-1)
        rhs = b * (values - prefix * (keys @ state))
        writes = torch.linalg.solve_triangular(lower,rhs,upper=False,unitriangular=True)
        rows.append(prefix * (queries @ state) + (retain * (queries @ kt)) @ writes)
        state = prefix[:,:,-1:] * state + kt @ (retain[:,:,-1,:,None] * writes)
    output = torch.cat(rows,dim=2) if len(rows)>1 else rows[0]
    return output,state
