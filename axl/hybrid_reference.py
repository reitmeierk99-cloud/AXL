"""Row-major forward-mode oracle for the hybrid text primitives."""
import math

from .reference import Array,Dual


def sigmoid(v):
    z = math.exp(-abs(v.value))
    s = 1/(1+z) if v.value>=0 else z/(1+z)
    return Dual(s,s*(1-s)*v.tangent)


def normalize(row):
    square = sum((x*x for x in row),Dual(1e-6))
    scale = square.value**-0.5
    factor = Dual(scale,-0.5*scale**3*square.tangent)
    return [x*factor for x in row]


def recurrence(q,k,v,decay,beta):
    batch,heads,time,depth = q.shape
    value_depth = v.shape[-1]
    result = []
    for b in range(batch):
        for h in range(heads):
            state = [[Dual(0.) for _ in range(value_depth)] for _ in range(depth)]
            for t in range(time):
                row = (b*heads+h)*time+t
                gate = (b*time+t)*heads+h
                query = normalize(q.data[row*depth:(row+1)*depth])
                key = normalize(k.data[row*depth:(row+1)*depth])
                for j in range(value_depth):
                    column = [state[i][j]*decay.data[gate] for i in range(depth)]
                    prediction = sum((x*y for x,y in zip(key,column)),Dual(0.))
                    error = v.data[row*value_depth+j]+Dual(-1.)*prediction
                    for i in range(depth):
                        state[i][j] = column[i]+key[i]*beta.data[gate]*error
                    result.append(sum((query[i]*state[i][j] for i in range(depth)),Dual(0.))*Dual(depth**-0.5))
    return Array(v.shape,tuple(result))


def compute_hybrid(ins,args):
    a = args[0]
    if ins.op=="one_plus":
        return Array(a.shape,tuple(x+Dual(1.) for x in a.data))
    if ins.op=="sigmoid":
        return Array(a.shape,tuple(map(sigmoid,a.data)))
    if ins.op=="slice_last":
        start,count = ins.detail
        return Array((*a.shape[:-1],count),tuple(v for i,v in enumerate(a.data) if start<=i%a.shape[-1]<start+count))
    if ins.op=="rope":
        width,base = ins.detail
        depth = a.shape[-1]
        half = width//2
        result = list(a.data)
        for i in range(0,len(result),depth):
            position = (i//depth)%a.shape[2]
            for j in range(half):
                phase = position*base**(-2*j/width)
                c,s = Dual(math.cos(phase)),Dual(math.sin(phase))
                x,y = a.data[i+j],a.data[i+half+j]
                result[i+j],result[i+half+j] = c*x+Dual(-1.)*s*y,s*x+c*y
        return Array(a.shape,tuple(result))
    if ins.op=="causal_conv1d":
        weight = args[1]
        batch,time,channels = a.shape
        kernel = weight.shape[-1]
        result = []
        for b in range(batch):
            for t in range(time):
                for c in range(channels):
                    result.append(sum((a.data[((b*time+t-d)*channels)+c]*weight.data[(c+1)*kernel-d-1]
                                       for d in range(min(t+1,kernel))),Dual(0.)))
        return Array(a.shape,tuple(result))
    if ins.op=="delta_decay":
        log_a,bias = args[1:]
        values = []
        for i,x in enumerate(a.data):
            h = i%a.shape[-1]
            x = x+bias.data[h]
            log = log_a.data[h]
            exp = math.exp(log.value)
            soft = max(x.value,0.)+math.log1p(math.exp(-abs(x.value)))
            decay = math.exp(-exp*soft)
            values.append(Dual(decay,-decay*exp*(log.tangent*soft+sigmoid(x).value*x.tangent)))
        return Array(a.shape,tuple(values))
    return recurrence(*args)
