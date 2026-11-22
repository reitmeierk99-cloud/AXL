"""Independent row-major f64 interpreter with forward-mode directional derivatives."""
from dataclasses import dataclass
import math

from .ir import Fault, parameter_axes


@dataclass(frozen=True)
class Dual:
    value: float
    tangent: float = 0.0

    def __add__(self, other):
        return Dual(self.value + other.value, self.tangent + other.tangent)

    def __mul__(self, other):
        return Dual(self.value * other.value, self.tangent * other.value + self.value * other.tangent)


@dataclass(frozen=True)
class Array:
    shape: tuple
    data: tuple

    @classmethod
    def scalar(cls, value):
        return cls((), (value,))


def coordinates(flat, shape):
    index = []
    for size in reversed(shape):
        flat, component = divmod(flat, size)
        index.append(component)
    return list(reversed(index))


def compute(ins, args, branches, dimensions):
    op = ins.op
    if op.startswith("constant:"):
        return Array.scalar(Dual(float(op[9:])))
    if op == "literal:tensor":
        items = ins.detail
        if len(ins.result) == 2:
            items = [v for row in items for v in row]
        return Array(ins.result, tuple(Dual(float(v)) for v in items))
    a = args[0]
    if op.startswith("field:"):
        return a[op[6:]]
    if op == "check:assert":
        # Eager execution enforces the assertion on the same compared operands.
        return a
    if op in ("tensor_to_scalar", "reshape"):
        shape = () if op == "tensor_to_scalar" else tuple(dimensions.get(n,n) for n in ins.detail)
        if -1 in shape:
            divisor = math.prod(n for n in shape if n != -1)
            if divisor == 0 or len(a.data) % divisor:
                raise Fault("E-SHAPE", "Reference reshape requires a unique whole-number extent.", "verify")
            shape = tuple(len(a.data)//divisor if n == -1 else n for n in shape)
        if math.prod(shape) != len(a.data):
            raise Fault("E-SHAPE", "Reference reshape requires the same element count.", "verify",
                        expected=len(a.data), actual=math.prod(shape))
        return Array(shape, a.data)
    if op == "transpose":
        axes = tuple(ins.detail)
        if axes != (1, 0):
            return a  # Every other valid rank-0/1/2 permutation is the identity.
        rows, cols = a.shape
        return Array((cols, rows), tuple(a.data[i*cols+j] for j in range(cols) for i in range(rows)))
    if op in ("one_plus","sigmoid","slice_last","rope","causal_conv1d","delta_decay","gated_delta"):
        from .hybrid_reference import compute_hybrid
        return compute_hybrid(ins,args)
    if op=="silu":
        def activate(v):
            exp = math.exp(-abs(v.value))
            sigmoid = 1/(1+exp) if v.value>=0 else exp/(1+exp)
            return Dual(v.value*sigmoid,v.tangent*sigmoid*(1+v.value*(1-sigmoid)))
        return Array(a.shape,tuple(activate(v) for v in a.data))
    if op == "relu":
        branches.append(tuple((v.value > 0) - (v.value < 0) for v in a.data))
        return Array(a.shape, tuple(v if v.value > 0 else Dual(0.) for v in a.data))
    if op == "sum_all":
        return Array.scalar(sum(a.data, Dual(0.)))
    if op=="add_positions":
        batch,time,width = a.shape
        table = args[1]
        if time>table.shape[0]:
            raise Fault("E-POSITION","Sequence exceeds position table capacity.","verify")
        return Array(a.shape,tuple(value+table.data[i%(time*width)] for i,value in enumerate(a.data)))
    if op=="expand_kv_heads":
        batch,kv,time,depth = a.shape
        heads = ins.detail
        ratio = heads//kv
        indices = (((b*kv+h//ratio)*time+t)*depth+d for b in range(batch) for h in range(heads)
                   for t in range(time) for d in range(depth))
        return Array((batch,heads,time,depth),tuple(a.data[i] for i in indices))
    if op in ("split_heads","merge_heads"):
        if op=="split_heads":
            batch,time,width = a.shape
            heads = ins.detail
            depth = width//heads
            shape = (batch,heads,time,depth)
            indices = (((b*time+t)*heads+h)*depth+d for b in range(batch) for h in range(heads)
                       for t in range(time) for d in range(depth))
        else:
            batch,heads,time,depth = a.shape
            shape = (batch,time,heads*depth)
            indices = (((b*heads+h)*time+t)*depth+d for b in range(batch) for t in range(time)
                       for h in range(heads) for d in range(depth))
        return Array(shape,tuple(a.data[i] for i in indices))
    if op=="rms_norm":
        axis,eps = ins.detail
        width = a.shape[axis]
        if not width:
            raise Fault("E-EMPTY","RMS normalization requires a nonempty axis.","verify")
        stride = math.prod(a.shape[axis+1:])
        out = list(a.data)
        for outer in range(math.prod(a.shape[:axis])):
            for inner in range(stride):
                indices = [outer*width*stride+j*stride+inner for j in range(width)]
                row = [a.data[i] for i in indices]
                factor = max(math.sqrt(eps),max(abs(v.value) for v in row))
                scaled = [v.value/factor for v in row]
                rms = math.sqrt(sum(v*v for v in scaled)/width+(math.sqrt(eps)/factor)**2)
                normalized = [v/rms for v in scaled]
                tangents = [(v.tangent/factor)/rms for v in row]
                correction = sum(v*d for v,d in zip(normalized,tangents))/width
                for j,i in enumerate(indices):
                    out[i] = Dual(normalized[j],tangents[j]-normalized[j]*correction)*args[1].data[j]
        return Array(a.shape,tuple(out))
    if op=="causal_weights":
        keys = args[1]
        time,width = a.shape[-2:]
        batch = math.prod(a.shape[:-2])
        if not width:
            raise Fault("E-SHAPE","Attention width must be positive.","verify")
        scale = 1/math.sqrt(width)
        output = []
        for b in range(batch):
            for t in range(time):
                q_start = (b*time+t)*width
                eligible = []
                for s in range(t+1):
                    k_start = (b*time+s)*width
                    dot = sum((a.data[q_start+j]*keys.data[k_start+j] for j in range(width)),Dual(0.))
                    eligible.append(dot*Dual(scale))
                maximum = max(v.value for v in eligible)
                exp = [math.exp(v.value-maximum) for v in eligible]
                denom = sum(exp)
                probs = [v/denom for v in exp]
                mean_derivative = sum(p*v.tangent for p,v in zip(probs,eligible))
                output.extend(Dual(p,p*(v.tangent-mean_derivative)) for p,v in zip(probs,eligible))
                output.extend([Dual(0.)]*(time-t-1))
        return Array((*a.shape[:-1],time),tuple(output))
    if op=="batch_matmul":
        b = args[1]
        rows,inner = a.shape[-2:]
        batch = math.prod(a.shape[:-2])
        cols = b.shape[-1]
        return Array((*a.shape[:-1],cols),tuple(
            sum((a.data[(n*rows+i)*inner+k]*b.data[(n*inner+k)*cols+j] for k in range(inner)),Dual(0.))
            for n in range(batch) for i in range(rows) for j in range(cols)))
    if op in ("cumsum","cumsum_time"):
        axis = 1 if op=="cumsum_time" else ins.detail
        stride = math.prod(a.shape[axis+1:])
        out = list(a.data)
        for i in range(len(out)):
            if (i//stride)%a.shape[axis]:
                out[i] = out[i-stride]+out[i]
        return Array(a.shape,tuple(out))
    if op == "argmax_class":
        batch,classes = a.shape
        if not classes:
            raise Fault("E-EMPTY","Cannot choose a token from zero classes.","verify")
        indices,decisions = [],[]
        for row in range(batch):
            values = [v.value for v in a.data[row*classes:(row+1)*classes]]
            best = max(values)
            index = values.index(best)
            indices.append(index)
            decisions.append(index+1 if values.count(best)==1 else 0)
        branches.append(tuple(decisions))
        return Array((batch,),tuple(Dual(i) for i in indices))
    if op == "gather_time":
        batch,time,width = a.shape
        rows = []
        for i,index in enumerate(args[1].data):
            pos = int(index.value)
            if not 0<=pos<time:
                raise Fault("E-INDEX","Time index outside sequence.","verify")
            start = (i*time+pos)*width
            rows.extend(a.data[start:start+width])
        return Array((batch,width),tuple(rows))
    if op == "time_at":
        batch,time,width = a.shape
        pos = ins.detail
        if not -time <= pos < time:
            raise Fault("E-INDEX","Time index outside sequence.","verify")
        return Array((batch,width),tuple(a.data[(i*time+pos%time)*width+j] for i in range(batch) for j in range(width)))
    if op == "embedding":
        table = args[1]
        rows,width = table.shape
        out = []
        for token in a.data:
            i = token.value
            if not 0 <= i < rows:
                raise Fault("E-INDEX","Token outside embedding table.","verify")
            out.extend(table.data[i*width:(i+1)*width])
        return Array((*a.shape,width),tuple(out))
    if op in ("masked_cross_entropy","masked_accuracy"):
        width = a.shape[-1]
        if any(v.value not in (0,1) for v in args[2].data):
            raise Fault("E-MASK","Token mask entries must be 0 or 1.","verify")
        active = [i for i,v in enumerate(args[2].data) if v.value]
        a = Array((len(active),width),tuple(x for i in active for x in a.data[i*width:(i+1)*width]))
        args = [a,Array((len(active),),tuple(args[1].data[i] for i in active))]
        op = op.removeprefix("masked_")
    if op in ("cross_entropy","accuracy","paired_accuracy","paired_accuracy_by_id"):
        batch,classes = a.shape
        if not batch or not classes:
            raise Fault("E-EMPTY","Classification needs nonempty rows and classes.","verify")
        total = Dual(0.)
        correct = []
        for i,label in enumerate(args[1].data):
            if not 0 <= label.value < classes:
                raise Fault("E-INDEX","Label outside class range.","verify")
            row = a.data[i*classes:(i+1)*classes]
            best = max(range(classes),key=lambda j:row[j].value)
            correct.append(best==label.value)
            if op == "cross_entropy":
                shift = row[best].value
                weights = [math.exp(v.value-shift) for v in row]
                denom = sum(weights)
                chosen = row[label.value]
                total += Dual((shift-chosen.value)+math.log(denom),
                              sum(w*v.tangent for w,v in zip(weights,row))/denom-chosen.tangent)
        if op == "cross_entropy":
            return Array.scalar(Dual(total.value/batch,total.tangent/batch))
        if op == "paired_accuracy":
            if batch%2:
                raise Fault("E-PAIR","Paired accuracy needs consecutive pairs.","verify")
            correct = [a and b for a,b in zip(correct[::2],correct[1::2])]
        if op == "paired_accuracy_by_id":
            members = {}
            for group,hit in zip(args[2].data,correct):
                members.setdefault(group.value,[]).append(hit)
            if any(len(pair)!=2 for pair in members.values()):
                raise Fault("E-PAIR","Expected exactly two members per pair ID.","verify")
            correct = [all(pair) for pair in members.values()]
        return Array.scalar(Dual(sum(correct)/len(correct)))
    if op not in ("add_bias", "matmul", "add", "mul", "mse"):
        raise Fault("E-VERIFY-OP", f"No reference implementation for {op}.", "verify")
    b = args[1]
    if op == "add_bias":
        return Array(a.shape, tuple(v + b.data[i % a.shape[1]] for i, v in enumerate(a.data)))
    if op == "matmul":
        rows, inner = math.prod(a.shape[:-1]), a.shape[-1]
        cols = b.shape[1]
        return Array((*a.shape[:-1],cols), tuple(
            sum((a.data[i*inner+k] * b.data[k*cols+j] for k in range(inner)), Dual(0.))
            for i in range(rows) for j in range(cols)))
    pairs = zip(a.data, b.data, strict=True)
    if op == "add":
        return Array(a.shape, tuple(x+y for x,y in pairs))
    if op == "mul":
        return Array(a.shape, tuple(x*y for x,y in pairs))
    if op == "mse":
        if not a.data:
            raise Fault("E-EMPTY", "MSE requires nonempty inputs.", "verify")
        total = Dual(0.)
        for x,y in pairs:
            delta = Dual(x.value-y.value, x.tangent-y.tangent)
            total += delta*delta
        return Array.scalar(Dual(total.value/len(a.data), total.tangent/len(a.data)))


def evaluate(program, fn, arguments, reader, *, trace, branches):
    slots = list(arguments)
    dimensions = parameter_axes(fn.params.values(), arguments)
    for ins in fn.code:
        args = [slots[i] for i in ins.operands]
        if ins.op in program:
            result = evaluate(program, program[ins.op], args, reader, trace=trace, branches=branches)
        else:
            try:
                result = compute(ins, args, branches, dimensions)
            except Fault as exc:
                exc.data.setdefault("location", dict(reader.location(ins.offset,function=fn.name), definition=fn.name))
                raise
        if trace is not None and isinstance(result, Array):
            trace.append((fn.name, len(slots), ins, result))
        slots.append(result)
    return slots[fn.output]
