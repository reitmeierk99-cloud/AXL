"""Recognize a gated feed-forward subgraph using typed SSA edges."""
from dataclasses import dataclass


@dataclass(frozen=True)
class GatePlan:
    source_slot: int
    gate_slot: int
    up_slot: int
    down_slot: int

    @classmethod
    def match(cls, fn):
        # Match the SSA edges, including both projection inputs and the final output.
        # The record and field names do not participate in the match.
        if len(fn.code)!=8:
            return None
        g,first,act,u,second,mix,d,last = fn.code
        if not all(ins.op.startswith("field:") for ins in (g,u,d)):
            return None
        if (first.op,act.op,second.op,mix.op,last.op)!=("matmul","silu","matmul","mul","matmul"):
            return None
        i = len(fn.params)
        x = first.operands[0]
        if (x>=i or not all(ins.operands[0]<i for ins in (g,u,d))
                or first.operands!=(x,i) or act.operands!=(i+1,) or second.operands!=(x,i+3)
                or mix.operands!=(i+2,i+4) or last.operands!=(i+5,i+6) or fn.output!=i+7):
            return None
        if any(not isinstance(ins.result,tuple) or len(ins.result)!=2 for ins in (g,u,d)):
            return None
        return cls(x,i,i+3,i+6)
