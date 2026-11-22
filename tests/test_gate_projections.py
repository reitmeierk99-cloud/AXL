from pathlib import Path
import unittest

from axl.compiler import Reader
from axl.ir import Fault
from benchmarks.projection_backend import GatePlan,experiment,projection_session
from axl.runtime import load_torch


SOURCE = """module paired @v0_2
model DoubleMap {
    params { left:Tensor[2,3;f64], right:Tensor[2,3;f64], output:Tensor[3,2;f64] }
    forward[B:dim,T:dim](p:Self.params,x:Tensor[B,T,2;f64]) {
        return (silu(x @ p.left) * (x @ p.right)) @ p.output
    }
}
model Sample {
    params { embed:Tensor[2,2;f64], block:DoubleMap.params }
    forward[B:dim,T:dim](p:Self.params,tokens:Tensor[B,T;i64]) {
        return DoubleMap.forward(p.block,embedding(tokens,p.embed))
    }
}
"""


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(experiment())

    def setup_model(self,source=SOURCE):
        t = load_torch()
        reader = Reader(source,Path("paired.axl"))
        prog = reader.compile()
        weights = dict(embed=t.tensor([[0.,0.],[1e20,1e20]]),block=dict(
            left=t.ones(2,3),right=t.ones(2,3),output=t.ones(3,2)))
        def session(mode):
            return projection_session(prog,prog["Sample.forward"],[weights,t.tensor([[0]])],t,reader,mode)
        return t,prog,weights,session

    def test_fused_outputs_keep_each_projection_location(self):
        for field in ("left","right"):
            t,_,weights,session = self.setup_model()
            weights["block"][field].fill_(1e20)
            diagnostics = []
            for mode in ("ordinary","separate","packed"):
                model = session(mode)
                model.push(t.tensor([[0]]))
                with self.assertRaises(Fault) as fault:
                    model.push(t.tensor([[1]]))
                self.assertTrue(model.failed)
                diagnostics.append(fault.exception.data)
            self.assertEqual(diagnostics[0]["code"],"E-NUMERIC")
            self.assertEqual(diagnostics[0]["location"]["definition"],"DoubleMap.forward")
            self.assertEqual(diagnostics,[diagnostics[0]]*3)
            original = SOURCE.splitlines()[diagnostics[0]["location"]["line"]-1]
            self.assertEqual(original[diagnostics[0]["location"]["column"]-1],"@")
            self.assertIn("p."+field,original[diagnostics[0]["location"]["column"]:].split(")")[0])

    def test_scope_trace_and_source_edits(self):
        t,prog,weights,session = self.setup_model()
        self.assertIsNotNone(GatePlan.match(prog["DoubleMap.forward"]))
        model = session("packed")
        weights["embed"][1].fill_(1.)
        model.push(t.tensor([[0,1]]))
        trace = []
        model.push(t.tensor([[1]]),trace=lambda *args:trace.append(args))
        self.assertTrue(any(fn.name=="DoubleMap.forward" for fn,*_ in trace))
        self.assertFalse(model.cache.packed_gates)
        model.push(t.tensor([[1]]))
        self.assertEqual(len(model.cache.packed_gates),1)
        _,prog,_,_ = self.setup_model(SOURCE.replace("silu(","relu("))
        self.assertIsNone(GatePlan.match(prog["DoubleMap.forward"]))
