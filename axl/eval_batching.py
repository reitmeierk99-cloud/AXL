"""Narrow IR proof that evaluation prefixes preserve independent examples."""
from .ir import Fault, IndexTensor, Record


def _fail(fn, op):
    raise Fault("E-EVAL-GATE",
                f"Cannot prove sample-independent evaluation in {fn.name}: {op}.",
                "check")


def prove_example_independence(program, root):
    """Only admit reviewed operators with an explicit leading symbolic B.

    Parameter records and fixed tensors never vary with the example slice.
    Calls are re-proved using the actual argument dependency pattern. Layout
    that could move/collapse B and any unreviewed operator fail closed.
    """
    def fixed(typ):
        if isinstance(typ, Record):
            return all(fixed(t) for _, t in typ.fields)
        if typ is None:
            return True
        return isinstance(typ, (tuple, IndexTensor)) and all(isinstance(x,int) for x in typ)

    def rows(typ):
        return (isinstance(typ, (tuple, IndexTensor)) and len(typ)>=2
                and typ[0]=="B" and all(x=="T" or isinstance(x,int) for x in typ[1:]))

    patterns = {
        "embedding": (True,False),
        "matmul": (True,False),
        "causal_conv1d": (True,False),
        "delta_decay": (True,False,False),
        "gated_delta": (True,True,True,True,True),
        "causal_weights": (True,True),
        "batch_matmul": (True,True),
        "add_positions": (True,False),
        "split_heads": (True,),
        "expand_kv_heads": (True,),
        "merge_heads": (True,),
        "slice_last": (True,),
        "rope": (True,),
        "cumsum_time": (True,),
    }

    def visit(fn, dependencies, active):
        if fn.name in active or len(dependencies)!=len(fn.params):
            _fail(fn,"recursive or unmatched call")
        types=list(fn.params.values())
        trace=list(dependencies)
        for typ,dep in zip(types,trace,strict=True):
            if not (rows(typ) if dep else fixed(typ)):
                _fail(fn,"parameter axis")
        for ins in fn.code:
            bits=tuple(trace[i] for i in ins.operands)
            ts=tuple(types[i] for i in ins.operands)
            op=ins.op
            if op.startswith("field:") and bits==(False,) and isinstance(ts[0],Record):
                dep=False
            elif op.startswith("constant:") and not bits:
                dep=False
            elif op in ("one_plus","sigmoid","silu","relu") and len(bits)==1:
                dep=bits[0]
            elif op in ("add","mul") and bits in ((True,True),(False,False)):
                dep=bits[0]
            elif op=="rms_norm" and bits==(True,False) and 0<ins.detail[0]<len(ts[0]):
                dep=True
            elif op in patterns and bits==patterns[op]:
                # A dependent rank-two slice would be fine; a dependent
                # rank-one slice or RHS contraction across B would not.
                dep=True
            elif op in program:
                dep=visit(program[op],bits,active|{fn.name})
            else:
                _fail(fn,op)
            if not (rows(ins.result) if dep else fixed(ins.result)):
                _fail(fn,op+" output axes")
            types.append(ins.result)
            trace.append(dep)
        return trace[fn.output]

    if not visit(root,(False,True),set()):
        _fail(root,"constant prefix")
