import math
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from axl.compiler import Reader
from axl.decode import DecodeSession, SequenceCache
from axl.ir import Fault, rms_norm
from axl.hybrid import rope, rope_factors
from axl.runtime import FiniteChecks


SOURCE = """module diagnostic @v0_2
fn mask[B:dim,T:dim](x:Tensor[B,T,2;f64]) {
    let overflow = x * x
    return sigmoid(overflow)
}
model Probe {
    params { first:Tensor[2,2;f64], second:Tensor[1,2;f64] }
    forward[B:dim,T:dim](p:Self.params,tokens:Tensor[B,T;i64]) {
        let x = mask(embedding(tokens,p.first))
        return x + embedding(tokens,p.second)
    }
}
"""


class DecodeCheckTests(unittest.TestCase):
    def test_nested_source_location_survives_masking_and_later_fault(self):
        reader = Reader(SOURCE,Path("diagnostic.axl"))
        program = reader.compile()
        fn = program["Probe.forward"]
        p = dict(first=torch.full((2,2),1e30),second=torch.zeros(1,2))
        for token in (0,1):  # The second embedding raises E-INDEX for ID 1.
            ids = torch.tensor([[token]])
            diagnostics = []
            for grouped in (False,True):
                session = DecodeSession(program,fn,[p,ids],torch,reader,"incremental")
                session.cache.grouped_checks = grouped
                with self.assertRaises(Fault) as exc:
                    session.push(ids)
                diagnostics.append(exc.exception.data)
                self.assertEqual(session.cache.position,0)
                with self.assertRaisesRegex(Fault,"fresh session"):
                    session.push(ids)
            self.assertEqual(*diagnostics)
            self.assertEqual(diagnostics[0]["code"],"E-NUMERIC")
            self.assertEqual(diagnostics[0]["location"]["definition"],"mask")

    def test_nonfinite_order_at_limits(self):
        reader = Reader(SOURCE,Path("diagnostic.axl"))
        ins = SimpleNamespace(offset=SOURCE.index("overflow"))
        for size in (1,8191,8192,8193):
            for bad in (math.nan,math.inf,-math.inf):
                with self.subTest(size=size,bad=bad):
                    checks = FiniteChecks(torch,reader)
                    checks.add(torch.empty(0),"empty",ins)
                    valid = torch.full((2,45),torch.finfo(torch.float32).max).T
                    for _ in range(65):
                        checks.add(valid,"valid",ins)
                    value = torch.zeros(size)
                    value[-1] = bad
                    with self.assertRaises(Fault) as exc:
                        checks.add(value,"first",ins)
                        checks.add(torch.full((8192,),math.inf),"second",ins)
                        checks.flush()
                    self.assertEqual(exc.exception.data["location"]["definition"],"first")

    def test_single_token_convolution_with_short_history(self):
        weights = torch.arange(12,dtype=torch.float64).reshape(3,1,4)/7
        for kernel in (weights,weights[:,:,:1]):
            fast,strict = SequenceCache(({},{})),SequenceCache(({},{}))
            strict.single_token_conv = False
            ins = SimpleNamespace(op="causal_conv1d")
            for n in (1,1,1,3,1,5,1):
                x = torch.arange(2*n*3,dtype=torch.float64).reshape(2,n,3)
                torch.testing.assert_close(fast.apply(0,ins,[x,kernel]),strict.apply(0,ins,[x,kernel]))
                if kernel.shape[-1]>1:
                    torch.testing.assert_close(fast.states[0],strict.states[0])

    def test_single_token_norm_extreme_finite_inputs(self):
        cache = SequenceCache(({},{}))
        ins = SimpleNamespace(op="rms_norm",detail=(2,1e-6))
        x = torch.tensor([[[torch.finfo(torch.float32).max,1e-38,-1e20,0.]],[[0.,0.,0.,0.]]])
        scale = torch.tensor([1.5,-1.,2.,1.])
        actual = cache.apply(0,ins,[x,scale])
        self.assertTrue(actual.isfinite().all())
        torch.testing.assert_close(actual,rms_norm(x,scale,ins.detail),rtol=2e-6,atol=1e-7)

    def test_rotations_share_only_matching_span_and_layout(self):
        cache = SequenceCache(({},{}))
        with patch("axl.decode.rope_factors",wraps=rope_factors) as built:
            for i,(pos,length,width,base) in enumerate(((0,3,4,100.),(0,3,4,100.),(0,3,4,200.),
                                                        (0,3,2,100.),(3,1,4,100.),(3,2,4,100.))):
                cache.position = pos
                x = torch.randn(2,i+1,length,8)
                ins = SimpleNamespace(op="rope",detail=(width,base))
                actual = cache.apply(i,ins,[x])
                torch.testing.assert_close(actual,rope(x,ins.detail,pos),rtol=0,atol=0)
            self.assertEqual(built.call_count,5)
            self.assertEqual(len(cache.rotations),1)
