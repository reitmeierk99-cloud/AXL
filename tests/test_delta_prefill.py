import unittest
from unittest.mock import patch

import torch

from axl.hybrid import delta_chunk
from axl import hybrid


class DeltaPrefillTests(unittest.TestCase):
    def inputs(self, count, dtype):
        gen = torch.Generator().manual_seed(321)
        def normal(*shape):
            return torch.randn(*shape, generator=gen, dtype=dtype)
        # Strided head layouts, two different batches, unequal key and value widths.
        q, k, v = [normal(2,count,3,width).transpose(1,2) for width in (5,5,7)]
        decay = normal(2,count,3).sigmoid()
        beta = normal(2,count,3).sigmoid()
        decay[:,::17] = 0
        decay[:,1::5] = 1
        beta[:,::7] = 0
        beta[:,1::11] = 1
        return q,k,v,decay,beta,normal(2,3,5,7)

    @torch.inference_mode()
    def test_all_positions_and_final_state(self):
        for dtype in (torch.float32,torch.float64):
            tol = 2e-6 if dtype==torch.float32 else 2e-12
            for n in (0,1,7,8,31,32,33,64,97):
                with self.subTest(dtype=dtype,n=n):
                    inputs = self.inputs(n,dtype)
                    actual = delta_chunk(*inputs)
                    expected = delta_chunk(*inputs,block_size=1)
                    torch.testing.assert_close(actual,expected,rtol=tol,atol=tol)

    @torch.inference_mode()
    def test_slow_decay_carries_state_across_many_blocks(self):
        q,k,v,a,b,s = self.inputs(257,torch.float32)
        a.fill_(0.99999)
        with patch("axl.hybrid._delta_blocks",wraps=hybrid._delta_blocks) as blocks:
            actual = delta_chunk(q,k,v,a,b,s)
            blocks.assert_called_once()
        torch.testing.assert_close(actual,delta_chunk(q,k,v,a,b,s,block_size=1),rtol=2e-5,atol=2e-6)

    @torch.inference_mode()
    def test_continuation_across_irregular_chunks(self):
        q,k,v,a,b,_ = self.inputs(111,torch.float32)
        gold = delta_chunk(q,k,v,a,b,block_size=1)
        state,outputs = None,[]
        for start,end in ((0,55),(55,63),(63,64),(64,111)):
            out,state = delta_chunk(q[:,:,start:end],k[:,:,start:end],v[:,:,start:end],
                                    a[:,start:end],b[:,start:end],state)
            outputs.append(out)
        torch.testing.assert_close((torch.cat(outputs,2),state),gold,rtol=2e-6,atol=2e-6)

    def test_training_and_unbounded_gates_use_serial_path(self):
        q,k,v,a,b,s = self.inputs(41,torch.float64)
        with patch("axl.hybrid._delta_blocks",side_effect=AssertionError("unexpected block solve")):
            out,state = delta_chunk(q.requires_grad_(),k,v,a,b,s)
            (out.sum()+state.sum()).backward()
            self.assertTrue(torch.isfinite(q.grad).all())
            with torch.inference_mode():
                for gates in ((a-1,b),(a,b+1)):
                    args = (q,k,v,*gates,s)
                    torch.testing.assert_close(delta_chunk(*args),delta_chunk(*args,block_size=1))
