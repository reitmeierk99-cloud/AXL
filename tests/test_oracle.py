"""Independent numerical oracle for the two compiled fixtures (standard library only)."""
import copy
import json
import operator
from pathlib import Path
import unittest

from axl.compiler import Reader

EX = Path(__file__).resolve().parents[1]/"examples"

def elements(a,b,op):
    if isinstance(a,list):
        return [elements(u,v,op) for u,v in zip(a,b,strict=True)]
    return op(a,b)

def flat(a):
    if isinstance(a,list):
        for row in a:
            yield from flat(row)
    else:
        yield a

def evaluate(module, entry, inputs):
    fn = module[entry]
    slots = [inputs[name] for name in fn.params]
    for ins in fn.code:
        args = [slots[i] for i in ins.operands]
        a = args[0] if args else None
        if ins.op in ("mul","add"):
            result = elements(a,args[1],getattr(operator,ins.op))
        elif ins.op=="sum_all":
            result = sum(flat(a))
        elif ins.op=="tensor_to_scalar":
            result = a
        elif ins.op.startswith("field:"):
            result = a[ins.op[6:]]
        elif ins.op=="matmul":
            result = [[sum(x*y for x,y in zip(row,col,strict=True)) for col in zip(*args[1])] for row in a]
        elif ins.op=="mse":
            squares = list(flat(elements(a,args[1],lambda x,y:(x-y)**2)))
            result = sum(squares)/len(squares)
        elif ins.op in module:
            result = evaluate(module,ins.op,dict(zip(module[ins.op].params,args,strict=True)))
        else:
            raise AssertionError(ins.op)
        slots.append(result)
    return slots[fn.output]

def leaf(tree,path):
    for k in path:
        tree=tree[k]
    return tree

def delta(tree,path,change):
    leaf(tree,path[:-1])[path[-1]]+=change

def fixture(name):
    return Reader((EX/(name+".axl")).read_text(),name).compile(),json.loads((EX/(name+".json")).read_text())

def derivative(module, inputs, path):
    plus,minus=copy.deepcopy(inputs),copy.deepcopy(inputs)
    delta(plus,path,.125)
    delta(minus,path,-.125)
    return (evaluate(module,"loss",plus)-evaluate(module,"loss",minus))/.25

class ReferenceFixtures(unittest.TestCase):
    def test_vector(self):
        mod,i=fixture("vector")
        self.assertEqual(evaluate(mod,"step",i),[4,10])
        self.assertEqual(evaluate(mod,"loss",i),14)
        for name,expected in [("x",[4,5]),("w",[1,2])]:
            grads=[derivative(mod,i,(name,j)) for j in range(2)]
            self.assertEqual(grads,expected)
        i["w"]=[v-.25*g for v,g in zip(i["w"],grads)]
        self.assertEqual(i["w"],[2.75,3.5])
        self.assertEqual(evaluate(mod,"loss",i),12.75)

    def test_linear(self):
        mod,i=fixture("linear")
        self.assertEqual(evaluate(mod,"Linear.forward",i),[[1],[2]])
        self.assertEqual(evaluate(mod,"loss",i),2.5)
        paths=[("p","w",j,0) for j in range(2)]
        grads=[derivative(mod,i,p) for p in paths]
        self.assertEqual(grads,[1,2])
        for p,g in zip(paths,grads):
            delta(i,p,-.25*g)
        self.assertEqual(i["p"]["w"],[[.75],[1.5]])
        self.assertEqual(evaluate(mod,"loss",i),1.40625)
